"""Collect offline and closed-loop results of every evaluated checkpoint into one table. CPU, read-only.

The gripper-to-block reference pose is the train-split demonstration mean at first close (2026-10-13
grasp_geometry.json). It is used here only to score saved trajectories, never as a policy input.
"""
import json
import pathlib
import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
P = pathlib.Path(__file__).resolve().parent
REF = np.array(json.loads((B / 'evaluation/chunk_inputs_20261013/grasp_geometry.json').read_text())['train_demonstrations']['block_frame_mean'])
LABELS = {'pi05_full_s42_20261012': 'frozen (2000 steps)', 'pi05v2_A_long_s42_20261013': 'A long', 'pi05v2_B_robust_s42_20261013': 'B state-robust',
          'pi05v2_C_nostate_s42_20261013': 'C no state', 'pi05v2_D_grasp_s42_20261013': 'D grasp-weighted', 'pi05v2_E_optim_s42_20261013': 'E optimizer'}


def rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_error_at_close(folder):
    """mm between the gripper reference point and the demonstrated grasp pose, in the upper block's frame, at first close."""
    tr = np.load(folder / 'trajectory.npz')
    s, b, g = tr['state'], tr['block_poses'], tr['gripper_reference']
    if not (s[:, 15] < .06).any():
        return None
    t, upper = int(np.argmax(s[:, 15] < .06)), 6 + int(np.argmax(b[0, 6:, 2]))
    return float(np.linalg.norm(rot(b[t, upper, 3:]).T @ (g[t] - b[t, upper, :3]) * 1000 - REF))


def median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


rows = []
for path in sorted((P / 'offline').glob('*.json')):
    off = json.loads(path.read_text())
    tag = f"{off['run']}__{off['checkpoint']}"
    if not (P / 'closed_loop' / tag).exists():  # round-2 models are evaluated separately (round2_summary.py)
        continue
    row = dict(tag=tag, label=LABELS.get(off['run'], off['run']), checkpoint=off['checkpoint'], step=off['step'], state_mode=off['state_mode'],
               offline=dict(normalized_active_mse=off['dense448']['normalized_active_mse'], joint_rmse_deg=off['dense448']['active_joint_rmse_deg'],
                            gripper_mae_mm=off['dense448']['gripper_mae_mm'], transition_gripper_mae_mm=off['dense448']['transition_gripper_mae_mm'],
                            recorded_opposing_fraction=off['deployment_style']['recorded']['opposing_fraction'],
                            state_shift_first_target_rms_rad=off['state_sensitivity']['first_target_change_rms_rad'],
                            state_shift_j4_rad=off['state_sensitivity']['back_j4_first_target_shift_mean_rad'],
                            image_reliance=off['image_reliance']['projection_coefficient']))
    for env in ('frozen', 'calibrated'):
        runs = []
        for folder in sorted((P / 'closed_loop' / tag / env).glob('*')):
            if (folder / 'summary.json').exists():
                runs.append(dict(json.loads((folder / 'summary.json').read_text()), pose_error_at_close_mm=pose_error_at_close(folder)))
        row[env] = dict(scenes=len(runs), grasp_pass=sum(r['grasp_pass'] for r in runs), task_success=sum(r['task_success'] for r in runs),
                        blocks_placed_max=sum(r['placed_near_target_max'] for r in runs), bilateral_contact=sum(r['first_bilateral_s'] is not None for r in runs),
                        closed_gripper=sum(r['first_close_s'] is not None for r in runs), median_first_close_s=median([r['first_close_s'] for r in runs]),
                        median_pose_error_at_close_mm=median([r['pose_error_at_close_mm'] for r in runs]),
                        median_progress_undone_after20=median([r['median_progress_undone_after20'] for r in runs]),
                        max_lift_mm=max([max(r['max_lift_mm']) for r in runs], default=None), fallen=sum(r['fallen'] for r in runs),
                        per_scene={r['scene']: dict(grasp=r['grasp_pass'], success=r['task_success'], close_s=r['first_close_s'], pose_mm=r['pose_error_at_close_mm'],
                                                    lift_mm=round(max(r['max_lift_mm']), 1)) for r in runs})
    rows.append(row)
expert = json.loads((P / 'expert_recheck.json').read_text())['summary'] if (P / 'expert_recheck.json').exists() else None
# Pipeline check: the frozen model in the frozen environment on scene 46 must repeat the 2026-10-12 rollout exactly.
check = None
ref_run = P / 'closed_loop/pi05_full_s42_20261012__best/frozen/000046/requests.json'
if ref_run.exists():
    mine = np.array([r['action_chunk'] for r in json.loads(ref_run.read_text())], dtype=np.float32)
    old = np.load(B / 'evaluation/chunk_inputs_20261013/inputs/official_prompt.npz')['chunks']
    check = bool(mine.shape == old.shape and (mine == old).all())
(P / 'summary.json').write_text(json.dumps(dict(scope='local evaluation of pi0.5 Task3-2 checkpoints; validation scenes; not official results',
    expert_replay=expert, frozen_scene46_identical_to_pi05_osmesa_v1=check, models=rows), indent=2))
fmt = lambda v, n=3: '—' if v is None else (f'{v:.{n}f}' if isinstance(v, float) else str(v))
lines = ['| model | ckpt step | val MSE | joint RMSE (deg) | grip MAE (mm) | transition grip MAE (mm) | image reliance | j4 shift (rad) | frozen: closes | frozen: close time (s) | frozen: pose err (mm) | cal: grasp | cal: stack | cal: blocks placed | cal: pose err (mm) |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for r in rows:
    o, fz, ca = r['offline'], r['frozen'], r['calibrated']
    lines.append(f"| {r['label']} ({r['checkpoint']}) | {r['step']} | {o['normalized_active_mse']:.5f} | {o['joint_rmse_deg']:.3f} | {o['gripper_mae_mm']:.3f} | {o['transition_gripper_mae_mm']:.2f} | {o['image_reliance']:.3f} | {o['state_shift_j4_rad']:+.3f} | "
                 f"{fz['closed_gripper']}/{fz['scenes']} | {fmt(fz['median_first_close_s'], 1)} | {fmt(fz['median_pose_error_at_close_mm'], 1)} | {ca['grasp_pass']}/{ca['scenes']} | {ca['task_success']}/{ca['scenes']} | {ca['blocks_placed_max']}/{2 * ca['scenes']} | {fmt(ca['median_pose_error_at_close_mm'], 1)} |")
(P / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('expert', json.dumps(expert), 'scene46_identical', check)
