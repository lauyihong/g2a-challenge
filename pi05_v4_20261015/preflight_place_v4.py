"""E2 preflight (2026-10-15), GPU7 only. Exit code 0 only if every check passes.

Run after a 3-step comparison_pi05_v4_place.py run (--steps 3 --eval-every 3, E1 settings, --place-weight != 1):
1. The run finished, saved its parameters, and logged the placement-weighting summary (log line and config.json).
2. Restore parity: the saved parameters, served through the existing V3Predictor (round-3 policy class, unchanged),
   with the event counters computed from the recorded commands, reproduce the validation numbers computed inside
   training, including the v4 placement-window diagnostics (< 1e-6).
Writes evaluation/pi05_v4_20261015/preflight_place.json. The caller deletes the preflight run afterwards.
"""
import hashlib
import json
import pathlib
import sys
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
import numpy as np
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_phase import episode_features
from comparison_metrics import metrics
import comparison_pi05_v4_place as v4

PRE = sys.argv[1]
OUT = B / 'evaluation/pi05_v4_20261015'
run = R / 'runs' / PRE
cfg = json.loads((run / 'config.json').read_text())
complete = json.loads((run / 'complete.json').read_text())
log = (OUT / 'logs' / f'{PRE}.log').read_text()
results = {
    'run': PRE,
    'complete': {k: complete[k] for k in ('steps', 'planned_steps', 'stopped_early', 'final_checkpoint_saved', 'best_step')},
    'code_sha256_matches_file': cfg['code_sha256']['comparison_pi05_v4_place.py']
                                == hashlib.sha256((B / 'comparison_pi05_v4_place.py').read_bytes()).hexdigest(),
    'log_has_place_weighting': 'PLACE_WEIGHTING ' in log,
    'config_place': {k: cfg[k] for k in ('place_weight', 'place_phases', 'place_phase_codes', 'place_windows',
                                         'place_window_fraction', 'place_sampling_probability', 'sampling',
                                         'transition_sampling_probability', 'train_windows')},
    'gpu_visible': [str(d) for d in jax.devices()],
}

p = V3Predictor(PRE, 'best')
assert p.phase_input == 'events'
recorded = json.loads((p.run / 'best_metrics.json').read_text())
protocol = json.loads((R / 'data_protocol.json').read_text())
val = protocol['split']['validation']
items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']} for e in val}
names, codes = v4.verified_phases({e: items[e]['phase'] for e in val}, val)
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
pred, target, states = np.concatenate(pred), np.asarray(target), np.asarray(states)
res = metrics(pred, target, states, p.norm)
pv = v4.phase_membership(ids, codes, len(names))[0][:, list(cfg['place_phase_codes'].values())].any(1)
place = metrics(pred[pv], target[pv], states[pv], p.norm)
res.update({f'place_{k}': place[k] for k in ('normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae')})
keys = ['active_joint_rmse_rad', 'gripper_mae', 'normalized_active_mse',
        'place_normalized_active_mse', 'place_active_joint_rmse_rad', 'place_gripper_mae']
results['restore_abs_diff'] = {k: abs(res[k] - recorded[k]) for k in keys}
results['place_eval_windows'] = [int(pv.sum()), recorded['place_eval_windows']]
results['recorded_validation'] = {k: recorded[k] for k in keys + ['transition_gripper_mae', 'place_eval_windows']}
passed = (results['complete']['steps'] == 3 and results['complete']['final_checkpoint_saved']
          and results['code_sha256_matches_file'] and results['log_has_place_weighting']
          and cfg['sampling'].startswith('numpy Generator.choice')
          and max(results['restore_abs_diff'].values()) < 1e-6
          and results['place_eval_windows'][0] == results['place_eval_windows'][1])
results['passed'] = bool(passed)
(OUT / 'preflight_place.json').write_text(json.dumps(results, indent=2))
print('PREFLIGHT_PLACE', json.dumps(results), flush=True)
sys.exit(0 if passed else 1)
