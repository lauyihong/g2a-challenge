"""Step-2 analyses that need no model (CPU, read-only). 2026-10-14.

1. Label ambiguity: with which inputs does "same input -> same next 1.6 s of commands" hold in the training demos?
2. How the demonstration generator decides success (events, outcome, success flags).
3. Gripper width when holding a block versus closed on nothing (closed-loop logs of run A).
4. Run A's local results in official-style counts (grasp / place / progress) at several placement thresholds.
5. Seed-to-seed versus scene-to-scene spread of release time and placement in run A's closed-loop runs.
Local proxy data only; nothing here is an official result.
"""
import json
import pathlib
import collections
import numpy as np
import h5py

B = pathlib.Path('/nvme4/tower-challenge-training')
C, P, OUT = B / 'comparison', B / 'evaluation/pi05_v2_20261013', B / 'evaluation/analysis_20261014'
split = json.loads((C / 'data_protocol.json').read_text())['split']
q = dict(np.load(C / 'runs/pi05_full_s42_20261012/pi_normalization.npz'))
f = lambda x, n=3: np.round(np.asarray(x, dtype=float), n).tolist()
result = {}

# ---------- 1. label ambiguity ----------
TOK = 128.0  # one state token = 1/128 of a normalized unit


def features(s, t):
    z = (s[:, 8:16] - q['state_center'][8:16]) / q['state_scale'][8:16] * TOK
    vel = np.vstack([np.zeros((1, 8)), np.diff(z, axis=0)])
    moving = np.abs(vel).max(1) >= 0.5
    still = np.zeros(len(s))
    for i in range(1, len(s)):
        still[i] = 0 if moving[i] else min(still[i - 1] + 1, 40)
    hist = np.concatenate([np.vstack([np.repeat(z[:1], k, 0), z[:len(z) - k]]) for k in range(0, 9, 2)], 1)
    clock = ((s[:, 0] - q['state_center'][0]) / q['state_scale'][0] * TOK)[:, None]
    time = (np.arange(len(s)) * 0.1 * 5)[:, None]  # 1 s = 5 units
    return dict(S=z, **{'S+velocity': np.hstack([z, vel * 4]), 'S+still_count': np.hstack([z, still[:, None]]),
                        'S+history(5 snapshots over 0.8 s)': hist, 'S+time': np.hstack([z, time]), 'S+left_clock': np.hstack([z, clock]),
                        'S+velocity+still_count': np.hstack([z, vel * 4, still[:, None]])}), still


data = []
for ep in split['train']:
    s, a = np.load(C / 'prepared' / ep / 'state.npy'), np.load(C / 'prepared' / ep / 'actions.npy')
    n = min(len(s), len(a)) - 16
    feats, still = features(s[:n + 16], None)
    an = (a[:, 8:16] - q['action_center'][8:16]) / q['action_scale'][8:16]
    target = np.stack([a[t:t + 16, 8:15].ravel() for t in range(n)])
    data.append(dict(feats={k: v[:n] for k, v in feats.items()}, still=still[:n], target=target, gopen=np.stack([a[t:t + 16, 15] for t in range(n)])))
ep_id = np.concatenate([np.full(len(d['target']), i) for i, d in enumerate(data)])
T = np.concatenate([d['target'] for d in data])
still_all = np.concatenate([d['still'] for d in data])
qidx = np.arange(0, len(T), 3)
amb = {}
for name in data[0]['feats']:
    X = np.concatenate([d['feats'][name] for d in data]).astype(np.float32)
    sq = (X ** 2).sum(1)
    disp = np.empty(len(qidx))
    for b in range(0, len(qidx), 512):
        qi = qidx[b:b + 512]
        d2 = sq[qi, None] + sq[None, :] - 2 * X[qi] @ X.T
        d2[ep_id[qi, None] == ep_id[None, :]] = np.inf  # neighbours only from other demonstrations
        nn = np.argpartition(d2, 8, axis=1)[:, :8]
        disp[b:b + 512] = np.sqrt(((T[nn] - T[qi, None]) ** 2).reshape(len(qi), 8, 16, 7).mean((2, 3))).mean(1)
    dwell = still_all[qidx] >= 5
    amb[name] = dict(all_rad=float(disp.mean()), dwell_rad=float(disp[dwell].mean()), moving_rad=float(disp[~dwell].mean()),
                     ambiguous_fraction=float((disp > 0.02).mean()), ambiguous_fraction_in_dwell=float((disp[dwell] > 0.02).mean()))
# where do fixed replanning points land if the policy followed the demonstration timeline exactly?
dwell_frac = {}
for E in (8, 16, 32, 48):
    starts = np.concatenate([np.flatnonzero(ep_id == i)[::E] for i in range(len(data))])
    dwell_frac[str(E)] = float((still_all[starts] >= 5).mean())
result['label_ambiguity'] = dict(
    scope='40 training demonstrations; for every 3rd frame, the 8 nearest frames of other demonstrations in the given input space; '
          'value = RMS difference (rad) of their next 16 back-arm commands; dwell = back-arm state unchanged by half a token for >=5 steps',
    by_input=amb, replanning_points_inside_dwell_by_execution_length=dwell_frac, dwell_frame_fraction=float((still_all >= 5).mean()))
print('AMBIGUITY', json.dumps(result['label_ambiguity'], indent=1), flush=True)

# ---------- 2. success semantics in the demonstration generator ----------
sem = []
for ep in split['train'][:3]:
    with h5py.File(next((B / 'data/data/task3-2_vertical_stacking_2').glob(ep + '.hdf5'))) as h:
        g = h['sim']
        t = g['time'][:]
        succ = g['success'][:] if 'success' in g else None
        rel = g['block_released'][:] if 'block_released' in g else None
        prog = g['task_progress'][:] if 'task_progress' in g else None
        ev = json.loads(g.attrs['events_json'])
        outcome = json.loads(g.attrs['outcome_json'])
        bp = g['block_poses'][:]
        first_success = float(t[np.argmax(succ.astype(bool).reshape(len(t), -1).any(1))]) if succ is not None and succ.any() else None
        names = collections.Counter(e.get('event', e.get('name', '?')) for e in ev)
        place_events = [e for e in ev if any(w in json.dumps(e) for w in ('placement', 'success', 'verified', 'settle'))][:12]
        sem.append(dict(episode=ep, duration_s=float(t[-1]), success_shape=list(succ.shape) if succ is not None else None,
                        first_success_time_s=first_success, released_shape=list(rel.shape) if rel is not None else None,
                        task_progress_final=f(prog[-1]) if prog is not None else None, event_names=dict(names),
                        placement_related_events=place_events, outcome=outcome))
result['demo_success_semantics'] = sem
print('SEMANTICS', json.dumps(sem[0], indent=1)[:6000], flush=True)

# ---------- 3-5. closed-loop logs of run A (calibrated environment) ----------
def folders(tag):
    out = [(42, x) for x in sorted((P / 'closed_loop' / tag / 'calibrated').glob('*')) if (x / 'summary.json').exists()]
    out += [(int(x.parts[-2][1:]), x) for x in sorted((P / 'closed_loop_seeds' / tag / 'c16').glob('s*/*')) if (x / 'summary.json').exists()]
    if not out:
        out = [(int(x.parts[-2][1:]), x) for x in sorted((P / 'closed_loop_round2' / tag / 'calibrated').glob('s*/*')) if (x / 'summary.json').exists()]
    return out


widths = collections.defaultdict(list)
official = {}
spread = {}
for tag in ['pi05v2_A_long_s42_20261013__final', 'pi05v2_A_long_s42_20261013__best', 'pi05v2_Y_cont_b32_s42_20261013__final', 'pi05v2_Z_cont_b16_ema_s42_20261013__best']:
    rows = []
    for seed, x in folders(tag):
        tr = np.load(x / 'trajectory.npz')
        ev = json.loads((x / 'events.json').read_text())
        st, acts, b = tr['state'], tr['actions'], tr['block_poses']
        lift = (b[1:, 6:, 2] - b[0, 6:, 2])
        held = np.array([e['held_streak_steps'] for e in ev])
        grasped = (held.max(0) >= 5) if len(held) else np.zeros(2, bool)
        final = ev[-1]
        xy = np.array(final['block_xy_error_m']) * 1000
        heights_ok = bool((np.array(final['block_z_error_m']) < .010).all())
        upright = bool((np.array(final['upright_z']) > .94).all())
        rows.append(dict(seed=seed, scene=x.name, grasped=grasped.tolist(), xy=xy.tolist(), heights_ok=heights_ok, upright=upright))
        if tag.endswith('A_long_s42_20261013__final'):
            for i, e in enumerate(ev):
                w = st[i + 1, 15] * 1000
                bil = [{'back_gripper_link1', 'back_gripper_link2'} <= set(c) for c in e['finger_contacts']]
                if any(bil[k] and lift[i, k] > .02 for k in range(2)):
                    widths['holding_lifted'].append(w)
                elif any(bil):
                    widths['both_fingers_touching_not_lifted'].append(w)
                elif st[i + 1, 15] < .06 and not any(e['finger_contacts']):
                    widths['closed_touching_nothing'].append(w)
            closed = acts[:, 15] < .06
            if closed.any():
                tc = int(np.argmax(closed))
                after = np.flatnonzero(~closed[tc:])
                rel = (tc + int(after[0])) / 10 if len(after) else None
                inside = [p for p in xy if p < 30]
                spread.setdefault(x.name, []).append(dict(seed=seed, release_s=rel, place_xy=list((b[-1, 7, :2] - b[0, 3:6, :2].mean(0)) * 1000)))
    n = len(rows)
    counts = {}
    for thr in (5, 10, 15, 20, 25):
        placed = sum(sum(1 for p in r['xy'] if p < thr) if r['heights_ok'] and r['upright'] else 0 for r in rows)
        tsr = sum(1 for r in rows if r['heights_ok'] and r['upright'] and all(p < thr for p in r['xy']))
        grasps = sum(sum(r['grasped']) for r in rows)
        counts[f'{thr}mm'] = dict(task_success=f'{tsr}/{n}', grasp_rate=round(grasps / (2 * n), 3), place_rate=round(placed / (2 * n), 3),
                                  progress_rate=round((grasps + placed) / (4 * n), 3))
    official[tag] = dict(rollouts=n, by_threshold=counts)
result['official_style_counts'] = dict(
    scope='calibrated environment, 7 validation scenes x seeds (A: 42-46); grasp = both back fingers on a block lifted >2 cm for >=0.5 s; '
          'place = final XY within threshold, both blocks at a correct layer height and upright; progress = (grasps + places) / 4 operations. '
          'Approximation of the official definitions, which are not published numerically; disturbance rate not computed.', models=official)
result['gripper_width_mm_run_A_final'] = {k: dict(steps=len(v), p5=float(np.percentile(v, 5)), median=float(np.median(v)), p95=float(np.percentile(v, 95))) for k, v in widths.items() if v}
rel_std = [np.std([r['release_s'] for r in v if r['release_s'] is not None]) for v in spread.values()]
xy_std = [np.std([r['place_xy'] for r in v], axis=0) for v in spread.values()]
scene_means = np.array([np.mean([r['place_xy'] for r in v], axis=0) for v in spread.values()])
rel_means = [np.mean([r['release_s'] for r in v if r['release_s'] is not None]) for v in spread.values()]
result['seed_vs_scene_spread_run_A_final'] = dict(
    scope='first-block release time and final XY of the first-moved block; spread across 5 sampling seeds within a scene vs across the 7 scenes',
    release_time_std_within_scene_s=f(np.mean(rel_std), 2), release_time_std_across_scene_means_s=f(np.std(rel_means), 2),
    place_xy_std_within_scene_mm=f(np.mean(xy_std, axis=0), 1), place_xy_std_across_scene_means_mm=f(scene_means.std(0), 1),
    place_xy_mean_mm=f(scene_means.mean(0), 1))
for k in ('official_style_counts', 'gripper_width_mm_run_A_final', 'seed_vs_scene_spread_run_A_final'):
    print(k.upper(), json.dumps(result[k], indent=1), flush=True)
OUT.mkdir(exist_ok=True)
(OUT / 'step2_cpu.json').write_text(json.dumps(result, indent=2))
print('STEP2_CPU_DONE', flush=True)
