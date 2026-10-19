"""Summary of the whole-210-s local reruns (closed_loop_v3.py --full), round 3, 2026-10-14. CPU, read-only.

Per model (final parameters, calibrated environment, 7 scenes x seeds 0 and 42-46): success at the END of 210 s
(both blocks within 10/12/15 mm, correct heights, upright), the local early-stop success (first time the rule held
for 1 s) for comparison, rollouts that succeeded at some point but not at the end (built, then disturbed), gripper
closes commanded after the second release, and other blocks moved more than 10 mm.
"""
import sys
import json
import glob
import pathlib
import numpy as np
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import OPEN

P = pathlib.Path(__file__).resolve().parent
out = {}
for tag in sorted(p.name for p in (P / 'closed_loop_full').glob('*')):
    rows = []
    for f in sorted(glob.glob(str(P / 'closed_loop_full' / tag / 'calibrated' / 's*' / '*' / 'summary.json'))):
        f = pathlib.Path(f)
        s = json.loads(f.read_text())
        ev = json.loads((f.parent / 'events.json').read_text())
        tr = np.load(f.parent / 'trajectory.npz')
        acts, b = tr['actions'], tr['block_poses']
        fin = ev[-1]
        xy = np.array(fin['block_xy_error_m']) * 1000
        ok = bool((np.array(fin['block_z_error_m']) < .010).all() and (np.array(fin['upright_z']) > .94).all())
        opens = [i for i in range(1, len(acts)) if acts[i - 1, 15] < OPEN <= acts[i, 15]]
        closes = [i for i in range(1, len(acts)) if acts[i - 1, 15] >= OPEN > acts[i, 15]]
        others = np.linalg.norm(b[:, :6, :2] - b[0, :6, :2], axis=2).max(0) * 1000
        rows.append(dict(seed=s['base_seed'], scene=s['scene'], seconds=s['seconds'], first_success_s=s['first_success_s'],
                         end={t: ok and bool((xy < t).all()) for t in (10, 12, 15)}, end_local=s['success_at_end'],
                         closes_after_second_release=sum(c > opens[1] for c in closes) if len(opens) >= 2 else None,
                         other_blocks_moved=int((others > 10).sum()), xy=xy.round(1).tolist()))
    n = len(rows)
    ever = [r for r in rows if r['first_success_s'] is not None]
    car = [r['closes_after_second_release'] for r in rows if r['closes_after_second_release'] is not None]
    out[tag] = dict(rollouts=n, all_ran_210s=all(r['seconds'] >= 209.9 for r in rows),
                    success_at_some_point_local=len(ever), success_at_end_local=sum(r['end_local'] for r in rows),
                    success_at_end_by_threshold={str(t): sum(r['end'][t] for r in rows) for t in (10, 12, 15)},
                    succeeded_then_lost=sum(1 for r in ever if not r['end_local']),
                    seed0_success_at_end_15mm=sum(r['end'][15] for r in rows if r['seed'] == 0),
                    closes_after_second_release_mean=round(float(np.mean(car)), 2) if car else None,
                    rollouts_with_other_blocks_moved=sum(r['other_blocks_moved'] > 0 for r in rows), rows=rows)
    print(tag, json.dumps({k: v for k, v in out[tag].items() if k != 'rows'}), flush=True)
(P / 'full_summary.json').write_text(json.dumps(out, indent=2))
print('FULL_SUMMARY_DONE', flush=True)
