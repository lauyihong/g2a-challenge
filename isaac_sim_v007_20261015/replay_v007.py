"""Open-loop replay of official demos in v007 (expert diagnostics; no policy).

Each environment replays one demo: frozen frame-0 scene, then leader/qpos at 30 Hz. The recorded official
trajectory is only read afterwards, for comparison against the official replay tolerances
(replay_comparison_json). Optional image comparison against demo JPEG frames at chosen times.

usage: python replay_v007.py --episodes 000001,000002 --tag NAME [--envs 4] [--delay-mode zoh_step_start]
       [--image-seconds 0,20,40] [--seconds S] [--gpu 0]
"""
import argparse
import hashlib
import io
import json
import pathlib
import time

ap = argparse.ArgumentParser()
ap.add_argument('--episodes', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--envs', type=int, default=4)
ap.add_argument('--delay-mode', default='zoh_step_start')
ap.add_argument('--image-seconds', default='')
ap.add_argument('--seconds', type=float, default=1e9)
ap.add_argument('--gpu', type=int, default=0)
ap.add_argument('--no-render', action='store_true')
ap.add_argument('--scene-defaults', default='isaacsim', choices=['isaacsim', 'physx_scaled'])
ap.add_argument('--physics-device', default='cuda:0', help='cuda:0 = GPU dynamics (default), cpu = CPU dynamics (diagnostic)')
args = ap.parse_args()

from boot import SimulationApp
import v007_env as V
cfg0 = V.load_config()
app_kw, _ = V.app_settings(cfg0)
app_kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(app_kw)

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

VALIDATION = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
ids = VALIDATION if args.episodes == 'validation' else args.episodes.split(',')
scenes = {e: json.loads((V.V / 'scenes' / f'{e}.json').read_text()) for e in ids}
assert all(s['split'] != 'test' for s in scenes.values())
out = V.V / 'results' / args.tag
out.mkdir(parents=True, exist_ok=False)
image_s = [float(x) for x in args.image_seconds.split(',') if x != '']

env = V.V007(app, num_envs=args.envs, delay_mode=args.delay_mode, device=args.physics_device, scene_defaults=args.scene_defaults)
tol = env.cfg['official']['replay_comparison_tolerances']
code = {n: hashlib.sha256((V.V / n).read_bytes()).hexdigest() for n in ['v007_env.py', 'replay_v007.py', 'boot.py', 'official_config_v007.json']}
(out / 'config.json').write_text(json.dumps({'args': vars(args), 'code_sha256': code, 'unknowns': V.UNKNOWNS,
                                             'readback': env.readback_report, 'physics_scene': env.scene_report,
                                             'tolerances': tol, 'isaacsim': __import__('isaacsim').__version__ if hasattr(__import__('isaacsim'), '__version__') else None},
                                            indent=1, default=str))
print('READBACK', json.dumps({a: r['max_relative_error_vs_official'] for a, r in env.readback_report.items()}), flush=True)

ARM = np.r_[0:7, 8:15]
GRIP = np.array([7, 15])


def angle_deg(qa, qb):
    return (Rotation.from_quat(qa).inv() * Rotation.from_quat(qb)).magnitude() * 180 / np.pi


def first_violation(err, limit, times):
    bad = np.nonzero(err > limit)[0]
    return None if len(bad) == 0 else float(times[bad[0]])


summary = []
for b0 in range(0, len(ids), args.envs):
    batch = ids[b0:b0 + args.envs]
    pad = batch + [batch[0]] * (args.envs - len(batch))  # padded slots are simulated but not reported
    refs = []
    for e in batch:
        f = h5py.File(V.W / 'data/task3-2_vertical_stacking_2' / scenes[e]['source_file'], 'r')
        refs.append({k: f[k][:] for k in ['observations/qpos', 'leader/qpos', 'sim/block_poses', 'sim/block_velocities',
                                         'sim/joint_velocities', 'sim/joint_efforts', 'sim/time', 'sim/success']} | {'h5': f})
    lens = [min(len(r['sim/time']), int(args.seconds * 30) + 1) for r in refs] + [1] * (args.envs - len(batch))
    n = max(lens)
    cmd_all = np.zeros((n, args.envs, 16))
    for i in range(args.envs):
        src = refs[i]['leader/qpos'] if i < len(batch) else refs[0]['leader/qpos']
        L = len(src)
        cmd_all[:, i] = src[np.minimum(np.arange(n), L - 1)]
    wall = time.time()
    env.reset([scenes[e] for e in pad])
    Q, QD, B, BV, F = [env.qpos()], [env.qvel()], [env.blocks()], [env.block_velocities()], [env.efforts()]
    image_frames = {int(round(s * 30)) for s in image_s}
    imgs = {}
    if 0 in image_frames and not args.no_render:
        imgs[0] = env.images(range(len(batch)))
    for i in range(n - 1):
        env.step(cmd_all[i])
        Q.append(env.qpos()); QD.append(env.qvel()); B.append(env.blocks()); BV.append(env.block_velocities()); F.append(env.efforts())
        if (i + 1) in image_frames and not args.no_render:
            imgs[i + 1] = env.images(range(len(batch)))
        if (i + 1) % 300 == 0:
            print(f'progress batch{b0 // args.envs} frame {i + 1}/{n} wall {time.time() - wall:.1f}s', flush=True)
    wall = time.time() - wall
    Q, QD, B, BV, F = map(np.asarray, (Q, QD, B, BV, F))
    for i, e in enumerate(batch):
        r, L, s = refs[i], lens[i], scenes[e]
        t = r['sim/time'][:L]
        q, rq = Q[:L, i], r['observations/qpos'][:L]
        b, rb = B[:L, i], r['sim/block_poses'][:L]
        mov = np.nonzero(~env.fixed)[0]
        arm_err = np.abs(q[:, ARM] - rq[:, ARM]).max(1)
        vel_err = np.abs(QD[:L, i][:, ARM] - r['sim/joint_velocities'][:L][:, ARM]).max(1)
        finger_err = (np.abs(q[:, GRIP] - rq[:, GRIP]) / 2).max(1)
        bpos_err = np.linalg.norm(b[:, :, :3] - rb[:, :, :3], axis=2).max(1)
        bori_err = np.array([angle_deg(b[k, mov, 3:], rb[k, mov, 3:]).max() for k in range(L)])
        blin_err = np.linalg.norm(BV[:L, i][:, mov, :3] - r['sim/block_velocities'][:L][:, mov, :3], axis=2).max(1)
        placement = []
        for tm in s['target_mapping']:
            k = tm['block_index']
            goal = np.asarray(tm['goal'])
            pe = float(np.linalg.norm(b[-1, k, :3] - goal[:3]))
            ae = float(angle_deg(b[-1, k, 3:], goal[3:]))
            placement.append({'block_id': tm['block_id'], 'pos_err_mm': pe * 1000, 'xy_err_mm': float(np.linalg.norm(b[-1, k, :2] - goal[:2]) * 1000),
                              'angle_err_deg': ae, 'pass_5mm_5deg': bool(pe <= 0.005 and ae <= 5.0),
                              'final_vs_recorded_mm': float(np.linalg.norm(b[-1, k, :3] - rb[-1, k, :3]) * 1000)})
        lift = (b[:, mov, 2] - b[0, mov, 2]).max(0)
        eff = F[:L, i] - r['sim/joint_efforts'][:L]
        res = {'episode': e, 'split': s['split'], 'frames': int(L), 'complete': L == len(r['sim/time']), 'sim_seconds': float(t[-1]),
               'batch_wall_s': wall, 'delay_mode': args.delay_mode,
               'arm_joint_rmse_rad': float(np.sqrt(np.mean((q[:, ARM] - rq[:, ARM]) ** 2))),
               'arm_joint_rmse_each': np.sqrt(np.mean((q[:, ARM] - rq[:, ARM]) ** 2, 0)).tolist(),
               'max_errors': {'arm_position_rad': float(arm_err.max()), 'arm_velocity_rad_s': float(vel_err.max()),
                              'finger_position_m': float(finger_err.max()), 'block_position_m': float(bpos_err.max()),
                              'orientation_degrees': float(bori_err.max()), 'block_linear_velocity_m_s': float(blin_err.max())},
               'first_violation_s': {'arm_position_rad': first_violation(arm_err, tol['arm_position_rad'], t),
                                     'arm_velocity_rad_s': first_violation(vel_err, tol['arm_velocity_rad_s'], t),
                                     'finger_position_m': first_violation(finger_err, tol['finger_position_m'], t),
                                     'block_position_m': first_violation(bpos_err, tol['block_position_m'], t),
                                     'orientation_degrees': first_violation(bori_err, tol['orientation_degrees'], t),
                                     'block_linear_velocity_m_s': first_violation(blin_err, tol['block_linear_velocity_m_s'], t)},
               'frames_within_official_tolerance': {
                   'arm_position': float(np.mean(arm_err <= tol['arm_position_rad'])),
                   'finger_position': float(np.mean(finger_err <= tol['finger_position_m'])),
                   'block_position': float(np.mean(bpos_err <= tol['block_position_m'])),
                   'orientation': float(np.mean(bori_err <= tol['orientation_degrees']))},
               'placement': placement, 'task_success_5mm_5deg': all(p['pass_5mm_5deg'] for p in placement),
               'official_success_last_frame': bool(r['sim/success'][L - 1]),
               'movable_max_lift_mm': (lift * 1000).tolist(),
               'effort_rmse_si_each': np.sqrt(np.mean(eff ** 2, 0)).tolist()}
        if imgs:
            from PIL import Image
            from skimage.metrics import structural_similarity
            res['images'] = {}
            for fr, ims in sorted(imgs.items()):
                if fr >= L:
                    continue
                row = {}
                tiles = []
                for name, (_, dname, _) in V.CAMERAS.items():
                    sim_im = V.V007.dataset_view(name, ims[(i, name)])
                    ref = np.asarray(Image.open(io.BytesIO(r['h5'][f'observations/images/{dname}'][fr].tobytes())).convert('RGB'))
                    row[dname] = {'ssim': float(structural_similarity(ref, sim_im, channel_axis=-1, data_range=255)),
                                  'mae': float(np.abs(ref.astype(float) - sim_im).mean())}
                    tiles.append(np.concatenate([ref, sim_im], 1))
                res['images'][f'{fr / 30:.2f}s'] = row
                Image.fromarray(np.concatenate(tiles, 0)).save(out / f'{e}_t{fr / 30:05.1f}.jpg', quality=90)
        np.savez_compressed(out / f'{e}.npz', q=q, qd=QD[:L, i], blocks=b, block_vel=BV[:L, i], efforts=F[:L, i], cmd=cmd_all[:L, i],
                            ref_q=rq, ref_blocks=rb, t=t)
        summary.append(res)
        (out / 'summary.json').write_text(json.dumps(summary, indent=1))
        print('REPLAY_RESULT', json.dumps({k: res[k] for k in ['episode', 'arm_joint_rmse_rad', 'max_errors', 'task_success_5mm_5deg']}), flush=True)
    for r in refs:
        r['h5'].close()
app.close()
