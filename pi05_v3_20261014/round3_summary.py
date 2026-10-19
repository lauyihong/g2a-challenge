"""Round-3 summary (2026-10-14). CPU, read-only; scores saved local rollouts only (local proxy, not official).

Per configuration (model run + checkpoint + inference selection), calibrated environment, 7 validation scenes,
seed 0 (the official reset seed) and seeds 42-46 reported separately and together:
  official-style counts at 5/10/15 mm: task success, grasp rate, place rate, progress rate (as step2_cpu.py);
  per release (first/second block moved): final XY offset of that block from the stack centre, back-arm command
  motion in the 1 s before the opening command (pi05_v3_phase.release_motion, threshold from phase_audit.json);
  gripper closes commanded after the second release (blind replay), and blocks other than the two moved ones whose
  centre moved more than 10 mm (a proxy for the disturbance rate);
  for A final at seed 42: whether the round-3 serving path reproduced the 2026-10-13 rollouts chunk for chunk.
"""
import sys
import json
import pathlib
import collections
import numpy as np
B = pathlib.Path('/nvme4/tower-challenge-training')
V2 = B / 'evaluation/pi05_v2_20261013'
P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(B))
from pi05_v3_phase import release_motion, OPEN


def wilson(k, n, z=1.96):  # same as pi05_v2_20261013/seed_summary.py (not imported: that module writes files on import)
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


THR = json.loads((P / 'phase_audit.json').read_text())['release_motion_rad_per_step']['threshold']
A = 'pi05v2_A_long_s42_20261013'


def folders_for(tag):
    """(seed, folder) of calibrated rollouts; A final also from the 2026-10-13 runs (seeds 42-46)."""
    out = [(int(f.parts[-2][1:]), f) for f in sorted((P / 'closed_loop' / tag / 'calibrated').glob('s*/*')) if (f / 'summary.json').exists()]
    if tag in (f'{A}__final', f'{A}__best'):
        ck = tag.split('__')[1]
        have = {s for s, _ in out}
        old = [(42, f) for f in sorted((V2 / 'closed_loop' / tag / 'calibrated').glob('*')) if (f / 'summary.json').exists()]
        old += [(int(f.parts[-2][1:]), f) for f in sorted((V2 / 'closed_loop_seeds' / tag / 'c16').glob('s*/*')) if (f / 'summary.json').exists()]
        out += [(s, f) for s, f in old if s not in have]
    return out


def rollout(folder):
    s = json.loads((folder / 'summary.json').read_text())
    ev = json.loads((folder / 'events.json').read_text())
    tr = np.load(folder / 'trajectory.npz')
    b, acts = tr['block_poses'], tr['actions']
    held = np.array([e['held_streak_steps'] for e in ev]) if ev else np.zeros((1, 2))
    grasped = held.max(0) >= 5
    final = ev[-1]
    xy = np.array(final['block_xy_error_m']) * 1000
    heights_ok = bool((np.array(final['block_z_error_m']) < .010).all())
    upright = bool((np.array(final['upright_z']) > .94).all())
    lift = b[:, 6:, 2] - b[0, 6:, 2]
    first_lift = [int(np.argmax(lift[:, k] > .02)) if (lift[:, k] > .02).any() else 10 ** 9 for k in range(2)]
    order = np.argsort(first_lift)  # moved-block index in order of first lift
    opens = [i for i in range(1, len(acts)) if acts[i - 1, 15] < OPEN <= acts[i, 15]]
    releases = []
    for n, i in enumerate(opens[:2]):
        _, motion = release_motion(acts[max(0, i - 10):i, :16], acts[i:i + 16, :16])
        releases.append(dict(t_s=i / 10, motion=motion, moving=motion > THR))
    closes = [i for i in range(1, len(acts)) if acts[i - 1, 15] >= OPEN > acts[i, 15]]
    after2 = sum(c > opens[1] for c in closes) if len(opens) >= 2 else 0
    others = np.linalg.norm(b[:, :6, :2] - b[0, :6, :2], axis=2).max(0) * 1000
    return dict(seed=None, scene=s['scene'], success_local=s['task_success'], seconds=s['seconds'], grasped=grasped.tolist(), xy=xy.tolist(),
                heights_ok=heights_ok, upright=upright, xy_by_order=[float(xy[k]) for k in order], releases=releases,
                closes_after_second_release=int(after2), other_blocks_moved_over_10mm=int((others > 10).sum()))


def counts(rows):
    n = len(rows)
    if not n:
        return None
    res = dict(rollouts=n)
    for thr in (5, 10, 15):
        tsr = sum(1 for r in rows if r['heights_ok'] and r['upright'] and all(p < thr for p in r['xy']))
        placed = sum(sum(1 for p in r['xy'] if p < thr) if r['heights_ok'] and r['upright'] else 0 for r in rows)
        grasps = sum(sum(r['grasped']) for r in rows)
        res[f'{thr}mm'] = dict(task_success=tsr, task_success_95ci=wilson(tsr, n), place_rate=round(placed / (2 * n), 3),
                               progress_rate=round((grasps + placed) / (4 * n), 3))
    res['grasp_rate'] = round(sum(sum(r['grasped']) for r in rows) / (2 * n), 3)
    res['local_success'] = sum(r['success_local'] for r in rows)
    for k, name in ((0, 'first_block'), (1, 'second_block')):
        v = np.array([r['xy_by_order'][k] for r in rows])
        rel = [r['releases'][k] for r in rows if len(r['releases']) > k]
        res[name] = dict(xy_error_median_mm=round(float(np.median(v)), 1), within_10mm=int((v < 10).sum()),
                         release_motion_median=round(float(np.median([x['motion'] for x in rel])), 4) if rel else None,
                         moving_releases=sum(x['moving'] for x in rel), releases=len(rel))
    res['closes_after_second_release_mean'] = round(float(np.mean([r['closes_after_second_release'] for r in rows])), 2)
    res['rollouts_with_other_blocks_moved'] = sum(r['other_blocks_moved_over_10mm'] > 0 for r in rows)
    return res


def determinism():
    """Round-3 A final seed 42 versus the 2026-10-13 rollouts: identical action chunks per scene?"""
    out = {}
    for f in sorted((P / 'closed_loop' / f'{A}__final' / 'calibrated' / 's42').glob('*')):
        old = V2 / 'closed_loop' / f'{A}__final' / 'calibrated' / f.name / 'requests.json'
        if not (f / 'requests.json').exists() or not old.exists():
            continue
        a = [np.array(r['action_chunk']) for r in json.loads((f / 'requests.json').read_text())]
        o = [np.array(r['action_chunk']) for r in json.loads(old.read_text())]
        same = sum(1 for x, y in zip(a, o) if np.array_equal(x, y))
        out[f.name] = f'{same}/{max(len(a), len(o))} identical chunks'
    return out


tags = sorted({p.name for p in (P / 'closed_loop').glob('*') if p.is_dir()} | {f'{A}__final'})
models = {}
for tag in tags:
    rows = []
    for seed, folder in folders_for(tag):
        r = rollout(folder)
        r['seed'] = seed
        rows.append(r)
    frozen = [json.loads((f / 'summary.json').read_text()) for f in sorted((P / 'closed_loop' / tag / 'frozen').glob('s*/*')) if (f / 'summary.json').exists()]
    models[tag] = dict(seed0=counts([r for r in rows if r['seed'] == 0]), seeds42_46=counts([r for r in rows if 42 <= r['seed'] <= 46]),
                       all=counts(rows), seeds_present=sorted({r['seed'] for r in rows}),
                       success15_by_seed={str(s): sum(1 for r in rows if r['seed'] == s and r['heights_ok'] and r['upright'] and all(p < 15 for p in r['xy']))
                                          for s in sorted({r['seed'] for r in rows})},
                       frozen=dict(scenes=len(frozen), grasp=sum(x['grasp_pass'] for x in frozen)) if frozen else None)
    off = P / 'offline' / f'{tag}.json'
    if off.exists():
        o = json.loads(off.read_text())
        models[tag]['offline'] = dict(step=o['step'], val_mse_448=o['dense448']['normalized_active_mse'], joint_rmse_deg=o['dense448']['active_joint_rmse_deg'],
                                      transition_gripper_mae_mm=o['dense448']['transition_gripper_mae_mm'], image_reliance=o['image_reliance']['projection_coefficient'])
summary = dict(scope='calibrated environment, 7 validation scenes; seed 0 = official reset seed; seeds 42-46 comparable with 2026-10-13; local proxy, not official',
               moving_release_threshold=THR, determinism_A_final_seed42=determinism(), models=models)
(P / 'round3_summary.json').write_text(json.dumps(summary, indent=2))
for tag, m in models.items():
    a = m['all']
    if not a:
        continue
    print(f"{tag}: seeds {m['seeds_present']} n={a['rollouts']} | TSR 5/10/15mm {a['5mm']['task_success']}/{a['10mm']['task_success']}/{a['15mm']['task_success']} "
          f"| place15 {a['15mm']['place_rate']} grasp {a['grasp_rate']} | 2nd block xy med {a['second_block']['xy_error_median_mm']} mm, "
          f"moving releases {a['second_block']['moving_releases']}/{a['second_block']['releases']} | replay closes {a['closes_after_second_release_mean']} "
          f"| other blocks moved {a['rollouts_with_other_blocks_moved']} | by seed {m['success15_by_seed']}")
print('DETERMINISM', summary['determinism_A_final_seed42'])
print('ROUND3_SUMMARY_DONE')
