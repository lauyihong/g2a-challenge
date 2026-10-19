"""Round-2 summary: continuation runs Y and Z against run A, five sampling seeds in the calibrated environment.

Local proxy, validation scenes, not official. CPU, read-only. Reference pose/target definitions as in
aggregate.py and placement_analysis.py; they score saved trajectories only.
"""
import json
import pathlib
import collections
import numpy as np
from seed_summary import wilson, category
from aggregate import rot, REF

P = pathlib.Path(__file__).resolve().parent
RUNS = {'pi05v2_Y_cont_b32_s42_20261013': 'Y continue, batch 32', 'pi05v2_Z_cont_b16_ema_s42_20261013': 'Z continue, batch 16 + EMA'}


def geometry(folder):
    tr = np.load(folder / 'trajectory.npz')
    s, b, g = tr['state'], tr['block_poses'], tr['gripper_reference']
    grasp = None
    if (s[:, 15] < .06).any():
        t = int(np.argmax(s[:, 15] < .06))
        grasp = rot(b[t, 7, 3:]).T @ (g[t] - b[t, 7, :3]) * 1000 - REF
    place = (b[-1, 6:, :2] - b[0, 3:6, :2].mean(0)) * 1000
    return grasp, place


def summarize(folders):
    rows, grasp_off, placed = [], [], []
    for seed, folder in folders:
        s = json.loads((folder / 'summary.json').read_text())
        go, pl = geometry(folder)
        if go is not None:
            grasp_off.append(go)
        placed += [p for p in pl if np.linalg.norm(p) < 30]
        rows.append(dict(seed=seed, scene=s['scene'], success=s['task_success'], grasp=s['grasp_pass'], placed_final=s['placed_near_target_final'],
                         seconds=s['seconds'], category=category(s, folder)))
    n, k = len(rows), sum(r['success'] for r in rows)
    placed, grasp_off = np.array(placed).reshape(-1, 2), np.array(grasp_off).reshape(-1, 3)
    norms = np.linalg.norm(placed, axis=1)
    return dict(rollouts=n, success=k, success_rate=round(k / n, 3), success_rate_95ci_wilson=wilson(k, n), grasp=sum(r['grasp'] for r in rows),
                blocks_placed_final=sum(r['placed_final'] for r in rows), blocks_total=2 * n,
                success_by_seed={str(sd): sum(r['success'] for r in rows if r['seed'] == sd) for sd in sorted({r['seed'] for r in rows})},
                success_by_scene={sc: sum(r['success'] for r in rows if r['scene'] == sc) for sc in sorted({r['scene'] for r in rows})},
                categories=dict(collections.Counter(r['category'] for r in rows).most_common()),
                placement=dict(blocks_on_stack=len(placed), mean_signed_xy_mm=np.round(placed.mean(0), 1).tolist() if len(placed) else None,
                               std_xy_mm=np.round(placed.std(0), 1).tolist() if len(placed) else None, bias_norm_mm=float(np.linalg.norm(placed.mean(0))) if len(placed) else None,
                               norm_median_mm=float(np.median(norms)) if len(placed) else None, within_15mm_fraction=float((norms < 15).mean()) if len(placed) else None),
                grasp_offset_block_frame_mm=dict(mean=np.round(grasp_off.mean(0), 1).tolist(), std=np.round(grasp_off.std(0), 1).tolist(), norm_median=float(np.median(np.linalg.norm(grasp_off, axis=1)))) if len(grasp_off) else None,
                median_seconds_when_successful=float(np.median([r['seconds'] for r in rows if r['success']])) if k else None)


out = {}
for ck in ('final', 'best'):  # run A, from step 1
    folders = [(42, f) for f in sorted((P / 'closed_loop' / f'pi05v2_A_long_s42_20261013__{ck}' / 'calibrated').glob('*')) if (f / 'summary.json').exists()]
    folders += [(int(f.parts[-2][1:]), f) for f in sorted((P / 'closed_loop_seeds' / f'pi05v2_A_long_s42_20261013__{ck}' / 'c16').glob('s*/*')) if (f / 'summary.json').exists()]
    off = json.loads((P / 'offline' / f'pi05v2_A_long_s42_20261013__{ck}.json').read_text())
    out[f'A long ({ck})'] = dict(step=off['step'], val_mse_448=off['dense448']['normalized_active_mse'], joint_rmse_deg=off['dense448']['active_joint_rmse_deg'],
                                 transition_gripper_mae_mm=off['dense448']['transition_gripper_mae_mm'], calibrated=summarize(folders))
for run, label in RUNS.items():
    for ck in ('best', 'final'):
        base = P / 'closed_loop_round2' / f'{run}__{ck}'
        if not base.exists():
            continue
        off = json.loads((P / 'offline' / f'{run}__{ck}.json').read_text())
        folders = [(int(f.parts[-2][1:]), f) for f in sorted((base / 'calibrated').glob('s*/*')) if (f / 'summary.json').exists()]
        frozen = [json.loads((f / 'summary.json').read_text()) for f in sorted((base / 'frozen').glob('s*/*')) if (f / 'summary.json').exists()]
        closes = [r['first_close_s'] for r in frozen if r['first_close_s'] is not None]
        out[f'{label} ({ck})'] = dict(step=off['step'], val_mse_448=off['dense448']['normalized_active_mse'], joint_rmse_deg=off['dense448']['active_joint_rmse_deg'],
                                      transition_gripper_mae_mm=off['dense448']['transition_gripper_mae_mm'], image_reliance=off['image_reliance']['projection_coefficient'],
                                      calibrated=summarize(folders),
                                      frozen=dict(scenes=len(frozen), grasp=sum(r['grasp_pass'] for r in frozen), closes=len(closes), median_first_close_s=float(np.median(closes)) if closes else None))
(P / 'round2_summary.json').write_text(json.dumps(dict(
    scope='calibrated environment, 7 validation scenes x seeds 42-46, 16-step execution; local proxy, not official; local 15 mm success rule', models=out), indent=2))
for name, m in out.items():
    c = m['calibrated']
    print(f"{name:34s} step {m['step']:6d} valMSE {m['val_mse_448']:.5f} rmse {m['joint_rmse_deg']:.3f} | success {c['success']}/{c['rollouts']} CI {c['success_rate_95ci_wilson']} grasp {c['grasp']} placed {c['blocks_placed_final']}/{c['blocks_total']}")
    print('     by seed', c['success_by_seed'], 'by scene', c['success_by_scene'])
    print('     categories', c['categories'])
    print('     placement', c['placement'], '| grasp offset', c['grasp_offset_block_frame_mm'], '| t_success', c['median_seconds_when_successful'], '| frozen', m.get('frozen'))
