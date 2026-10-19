"""Step 1 summary: success of run A across sampling seeds, execution horizons and scenes, with failure categories.

Calibrated environment only; local proxy, validation scenes, not official. CPU, read-only.
"""
import json
import pathlib
import collections
import numpy as np

P = pathlib.Path(__file__).resolve().parent
RUN = 'pi05v2_A_long_s42_20261013'


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def category(summary, folder):
    """Why a rollout did not count as success. 'On the stack' = within 30 mm of the target centre at a correct layer height."""
    if summary['task_success']:
        return 'success'
    final = json.loads((folder / 'events.json').read_text())[-1]
    xy = np.array(final['block_xy_error_m']) * 1000
    on_stack = int((xy < 30).sum())
    heights_ok = bool((np.array(final['block_z_error_m']) < .010).all())
    if on_stack == 2 and heights_ok:
        return 'both stacked, one off-centre (>15 mm)'
    if on_stack == 2:
        return 'both near target, heights wrong'
    if on_stack == 1:
        return 'one block on the stack only'
    return 'no block on the stack' if summary['grasp_pass'] else 'no grasp'


groups = collections.defaultdict(list)
for ck in ('final', 'best'):
    # seed 42, chunk 16 was produced by the overnight evaluation
    for folder in sorted((P / 'closed_loop' / f'{RUN}__{ck}' / 'calibrated').glob('*')):
        if (folder / 'summary.json').exists():
            groups[(ck, 16)].append((42, folder))
    for folder in sorted((P / 'closed_loop_seeds' / f'{RUN}__{ck}').glob('c*/s*/*')):
        if (folder / 'summary.json').exists():
            groups[(ck, int(folder.parts[-3][1:]))].append((int(folder.parts[-2][1:]), folder))
out = {}
for (ck, chunk), items in sorted(groups.items()):
    rows = []
    for seed, folder in items:
        s = json.loads((folder / 'summary.json').read_text())
        final = json.loads((folder / 'events.json').read_text())[-1]
        rows.append(dict(seed=seed, scene=s['scene'], success=s['task_success'], grasp=s['grasp_pass'], placed_final=s['placed_near_target_final'],
                         placed_max=s['placed_near_target_max'], seconds=s['seconds'], category=category(s, folder),
                         final_xy_error_mm=[round(x * 1000, 1) for x in final['block_xy_error_m']], undone=s['median_progress_undone_after20']))
    n, k = len(rows), sum(r['success'] for r in rows)
    xy_placed = [x for r in rows for x in r['final_xy_error_mm'] if x < 30]
    out[f'{ck}_chunk{chunk}'] = dict(
        checkpoint=ck, chunk=chunk, rollouts=n, seeds=sorted({r['seed'] for r in rows}), success=k, success_rate=round(k / n, 3), success_rate_95ci_wilson=wilson(k, n),
        grasp=sum(r['grasp'] for r in rows), blocks_placed_final=sum(r['placed_final'] for r in rows), blocks_total=2 * n,
        success_by_seed={str(sd): sum(r['success'] for r in rows if r['seed'] == sd) for sd in sorted({r['seed'] for r in rows})},
        success_by_scene={sc: sum(r['success'] for r in rows if r['scene'] == sc) for sc in sorted({r['scene'] for r in rows})},
        categories=dict(collections.Counter(r['category'] for r in rows).most_common()),
        placed_block_xy_error_mm=dict(n=len(xy_placed), median=float(np.median(xy_placed)) if xy_placed else None,
                                      p90=float(np.percentile(xy_placed, 90)) if xy_placed else None, within_15mm_fraction=float(np.mean(np.array(xy_placed) < 15)) if xy_placed else None),
        median_seconds_when_successful=float(np.median([r['seconds'] for r in rows if r['success']])) if k else None, rows=rows)
(P / 'seed_study.json').write_text(json.dumps(dict(
    scope='run A (pi05v2_A_long), calibrated environment, 7 validation scenes x sampling seeds; local proxy, not official; success rule = local 15 mm criterion',
    groups=out), indent=2))
for name, g in out.items():
    print(name, {k: v for k, v in g.items() if k != 'rows'})
