"""Round-3 preflight (2026-10-14), one GPU. Exit code 0 only if every check passes.

1. History parity (CPU): EpisodeHistory fed with a validation demonstration's recorded commands in 16-step
   chunks (as the server would see them) gives exactly episode_features at every request step.
2. Restore parity: the 3-step preflight T run's saved parameters, through V3Predictor with the counters
   computed from recorded commands, reproduce the validation numbers computed inside training (< 1e-6).
3. Candidate parity: model A final served through V3Candidate (no counters, no rejection) returns bit-identical
   actions to the frozen adapter's Candidate path for a sequence of requests of one synthetic episode.
4. Smoke: V3Candidate with the T preflight parameters (counters) and with A final + rejection (8 samples) run a
   synthetic episode; the counters passed to the model equal the history's own features.
"""
import sys
import json
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
sys.path.insert(0, str(B))
sys.path.insert(0, str(H))
import numpy as np
import tower_current_adapter as A
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_phase import EpisodeHistory, episode_features
from pi05_v3_candidate import V3Candidate
from comparison_metrics import metrics
from tower_protocol import sample_seed

PRE = sys.argv[1] if len(sys.argv) > 1 else 'pi05v3_preflight_G_20261014'
results = {}
track_path = H / 'task3-2_track_10hz.json'
track = json.loads(track_path.read_text())
protocol = json.loads((R / 'data_protocol.json').read_text())
val = protocol['split']['validation']

# 1. history parity, both counter definitions
q = dict(np.load(R / 'runs/pi05v2_A_long_s42_20261013/pi_normalization.npz'))
bad = 0
for mode in ('counters', 'events'):
    for e in val:
        a = np.load(R / 'prepared' / e / 'actions.npy')[:, :16].astype('<f4')
        ref = episode_features(a, q['action_scale'], mode)
        h = EpisodeHistory(q['action_scale'], mode)
        for t in range(0, len(a) - 16, 16):
            h.sync(t)
            bad += not np.array_equal(h.features(), ref[t])
            h.returned(a[t:t + 16])
        h.sync(0)
        bad += not np.array_equal(h.features(), ref[0])
results['history_parity_mismatches'] = bad

# 2. restore parity for the preflight run (trained with phase input)
p = V3Predictor(PRE, 'best')
assert p.phase_input != 'none'
results['preflight_phase_input'] = p.phase_input
recorded = json.loads((p.run / 'best_metrics.json').read_text())
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions']} for e in val}
feats = {e: episode_features(np.asarray(items[e]['actions']), p.q['action_scale'], p.phase_input) for e in val}
ids = [(e, int(i)) for e in val for i in np.linspace(0, len(items[e]['state']) - 16, 16, dtype=int)]
pred, target, states = [], [], []
for offset in range(0, len(ids), 8):
    sub = ids[offset:offset + 8]
    st = np.stack([items[e]['state'][i] for e, i in sub])
    pred.append(p.predict(np.stack([items[e]['images'][i] for e, i in sub]), st, jax.random.key(100 + offset), None,
                          np.stack([feats[e][i] for e, i in sub])))
    target += [items[e]['actions'][i:i + 16] for e, i in sub]
    states += list(st)
res = metrics(np.concatenate(pred), np.asarray(target), np.asarray(states), p.norm)
keys = ['active_joint_rmse_rad', 'gripper_mae', 'normalized_active_mse']
results['restore_abs_diff'] = {k: abs(res[k] - recorded[k]) for k in keys}


def episode_obs(n, rng):
    """Synthetic but valid observations of one episode (random images, recorded-like joints)."""
    s = np.load(R / 'prepared' / val[0] / 'state.npy')
    out = []
    for i in range(n):
        st = s[min(i * 16, len(s) - 1)]
        out.append(dict(schema=track['observation_schema'], step_index=i * 16, sim_time_s=i * 1.6, task_variant=track['variants'][0]['id'],
                        instruction=track['variants'][0]['instruction'],
                        joint_positions=np.stack([st[:7], st[8:15]]).astype('<f4'), gripper_widths_m=np.array([st[7], st[15]], dtype='<f4'),
                        images={k: rng.integers(0, 256, (*hw, 3), dtype=np.uint8) for k, hw in track['cameras'].items()}))
    return out


# 3. candidate parity: A final, frozen adapter path vs V3Candidate
pa = V3Predictor('pi05v2_A_long_s42_20261013', 'final')
manifest = dict(policy_id='preflight', artifact_identity='local-evaluation-only', track_sha256=A.sha(track_path))
old = A.Candidate.__new__(A.Candidate)
old.kind, old.track, old.manifest = 'pi05', track, manifest
old.lo, old.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
old.predictor, old.jax, old.norm = pa, jax, pa.norm
new = V3Candidate(track, manifest, pa, jax).connection()
obs = episode_obs(6, np.random.default_rng(0))
same = 0
for i, o in enumerate(obs):
    a_old, m_old = old.infer(o, sample_seed(0, i))
    a_new, m_new = new.infer(o, sample_seed(0, i))
    same += bool(np.array_equal(a_old, a_new) and m_old == m_new)
results['candidate_parity_equal_requests'] = f'{same}/{len(obs)}'

# 4. smoke: counters and rejection through the candidate
seen = []
orig = p.predict


def spy(images, state, key, prompts=None, phase=None):
    seen.append(np.asarray(phase).copy())
    return orig(images, state, key, prompts, phase)


p.predict = spy
ct = V3Candidate(track, manifest, p, jax).connection()
returned = [ct.infer(o, sample_seed(0, i))[0] for i, o in enumerate(obs)]
p.predict = orig
check, expect = EpisodeHistory(p.q['action_scale'], p.phase_input), []
for o, a in zip(obs, returned):
    check.sync(o['step_index'])
    expect.append(check.features()[None])
    check.returned(a)
results['counters_match_history'] = bool(len(seen) == len(expect) and all(np.array_equal(x, y) for x, y in zip(seen, expect)))
results['counters_seen_by_model'] = [np.asarray(x).ravel().round(4).tolist() for x in seen]
thr = json.loads((B / 'evaluation/pi05_v3_20261014/phase_audit.json').read_text())['release_motion_rad_per_step']['threshold']
for selection in ('reject', 'medoid', 'mean'):
    cr = V3Candidate(track, manifest, pa, jax, 8, selection, thr if selection == 'reject' else None).connection()
    first_equal = 0
    for i, o in enumerate(obs):
        a, _ = cr.infer(o, sample_seed(0, i))
        assert a.shape == (16, 16) and np.isfinite(a).all()
        first_equal += bool(np.array_equal(a, old.infer(o, sample_seed(0, i))[0]))
    results[f'{selection}_smoke_stats'] = dict(cr.stats, requests_identical_to_plain=first_equal)
passed = (results['history_parity_mismatches'] == 0 and max(results['restore_abs_diff'].values()) < 1e-6
          and results['candidate_parity_equal_requests'] == f'{len(obs)}/{len(obs)}'
          and results['counters_seen_by_model'][0] == [-1.0, -1.0] and results['counters_match_history'])
results['passed'] = bool(passed)
(B / 'evaluation/pi05_v3_20261014/preflight.json').write_text(json.dumps(results, indent=2))
print('PREFLIGHT', json.dumps(results), flush=True)
sys.exit(0 if passed else 1)
