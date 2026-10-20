"""Isaac settle check for dev-set candidate scenes in v007 physics (no policy, no rendering, no demonstration data).

Each scene is reset exactly as closed_loop_v007.py resets it (V007.reset: joints at qpos0, blocks at block_poses0), then
the robot is held idle with the joint command = qpos0 for --seconds of simulated time (30 Hz commands, 120 Hz physics,
official delays). Pass criterion (pre-registered): every movable block's centre moves < --threshold-mm from its scene
pose at every 30 Hz sample of the window. Fixed blocks, rotation and robot drift are reported as diagnostics.
The 7 nominal v007 validation scenes are run alongside as a control (they are NOT changed or re-frozen).

usage: python settle_check.py --candidates candidates/round1 --out settle/round1.json --gpu N
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True
V007_DIR = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
sys.path.insert(0, str(V007_DIR))

ap = argparse.ArgumentParser()
ap.add_argument('--candidates', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--seconds', type=float, default=2.0)
ap.add_argument('--threshold-mm', type=float, default=1.0)
ap.add_argument('--envs', type=int, default=4)
ap.add_argument('--no-nominal', action='store_true')
ap.add_argument('--gpu', type=int, default=0)
args = ap.parse_args()

NOMINAL = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
CODE = {n: hashlib.sha256((V007_DIR / n).read_bytes()).hexdigest()
        for n in ['v007_env.py', 'closed_loop_v007.py', 'v007_metrics.py', 'configs/v007_frozen.json', 'boot.py', 'official_config_v007.json']}

from boot import SimulationApp  # noqa: E402
import v007_env as V  # noqa: E402
kw, _ = V.app_settings(V.load_config())
kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def deny_demo(event, params):
    if event == 'open' and params and isinstance(params[0], (str, bytes)):
        p = str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p:
            raise PermissionError('demonstration_access_forbidden')


sys.addaudithook(deny_demo)

cand = pathlib.Path(args.candidates)
scenes = {}
for f in sorted(cand.glob('dev_*.json')):
    raw = f.read_bytes()
    s = json.loads(raw)
    assert s['split'] == 'dev' and s['episode'] == f.stem
    scenes[f.stem] = (s, hashlib.sha256(raw).hexdigest())
if not args.no_nominal:
    man = json.loads((V007_DIR / 'scenes' / 'MANIFEST.json').read_text())
    for e in NOMINAL:
        raw = (V007_DIR / 'scenes' / f'{e}.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == man[e]['sha256'] and man[e]['split'] == 'validation'
        s = json.loads(raw)
        assert s['split'] == 'validation'
        scenes[f'nominal_{e}'] = (s, man[e]['sha256'])
ids = list(scenes)
cfg = V.load_config()
fixed = np.array(cfg['official']['block']['block_fixed_on_table'], bool)
movable = np.nonzero(~fixed)[0]

env = V.V007(app, num_envs=args.envs)
steps = int(round(args.seconds * env.action_hz))
report = {'what': 'v007 idle settle check (robot command held at qpos0), not a policy evaluation',
          'args': vars(args), 'v007_code_sha256': CODE, 'unknowns': V.UNKNOWNS, 'movable_blocks': movable.tolist(),
          'steps_30hz': steps, 'scenes': {}}
t0 = time.time()
for b0 in range(0, len(ids), args.envs):
    batch = ids[b0:b0 + args.envs]
    pad = batch + [batch[0]] * (args.envs - len(batch))
    sc = [scenes[e][0] for e in pad]
    env.reset(sc)
    P0 = np.array([s['block_poses0'] for s in sc], float)
    q0 = np.array([s['qpos0'] for s in sc], float)
    B = [env.blocks()]
    Q = [env.qpos()]
    for _ in range(steps):
        env.step(q0)
        B.append(env.blocks())
        Q.append(env.qpos())
    B, Q = np.asarray(B), np.asarray(Q)  # [T+1, n, 8, 7], [T+1, n, 16]
    for i, e in enumerate(batch):
        disp = np.linalg.norm(B[:, i, :, :3] - P0[i][None, :, :3], axis=-1) * 1000  # mm, [T+1, 8]
        rot_deg = [[float((Rotation.from_quat(P0[i, k, 3:]).inv() * Rotation.from_quat(B[t, i, k, 3:])).magnitude() * 180 / np.pi)
                    for k in range(8)] for t in (0, len(B) - 1)]
        reset_err = float(np.max(np.abs(B[0, i, :, :3] - P0[i, :, :3])) * 1000)
        mov_max = {int(k): float(disp[:, k].max()) for k in movable}
        ok = all(v < args.threshold_mm for v in mov_max.values())
        report['scenes'][e] = {'scene_sha256': scenes[e][1], 'pass': bool(ok),
                               'movable_max_disp_mm': mov_max,
                               'movable_final_disp_mm': {int(k): float(disp[-1, k]) for k in movable},
                               'movable_final_rot_deg': {int(k): rot_deg[1][k] for k in movable},
                               'fixed_max_disp_mm': float(disp[:, fixed].max()),
                               'reset_readback_err_mm': reset_err,
                               'robot_max_joint_dev_rad': float(np.max(np.abs(Q[:, i, :] - q0[i][None]))),
                               'movable_disp_trace_mm_10hz': {int(k): [round(float(v), 4) for v in disp[::3, k]] for k in movable}}
        print('SETTLE', e, 'pass' if ok else 'FAIL', json.dumps({k: round(v, 4) for k, v in mov_max.items()}), flush=True)
report['wall_s'] = time.time() - t0
dev = [e for e in ids if e.startswith('dev_')]
report['summary'] = {'dev_scenes': len(dev), 'dev_pass': sum(report['scenes'][e]['pass'] for e in dev),
                     'dev_failed': [e for e in dev if not report['scenes'][e]['pass']],
                     'nominal_pass': sum(report['scenes'][e]['pass'] for e in ids if e.startswith('nominal_')),
                     'max_dev_disp_mm': max([max(report['scenes'][e]['movable_max_disp_mm'].values()) for e in dev] or [0.0]),
                     'max_nominal_disp_mm': max([max(report['scenes'][e]['movable_max_disp_mm'].values()) for e in ids if e.startswith('nominal_')] or [0.0])}
out = pathlib.Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
assert not out.exists()
out.write_text(json.dumps(report, indent=1))
print('SUMMARY', json.dumps(report['summary']), flush=True)
app.close()
