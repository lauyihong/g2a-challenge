"""Supplementary (post-freeze, diagnostic only) idle settle check: same as settle_check.py but the robot command is held
at cmd0 (the official reset drive target, under which the arm rests at qpos0) instead of qpos0, and per-joint robot
deviation is reported. Reads the FROZEN dev scenes (verified against the pinned manifest) plus the 7 nominal controls.
It does not change the frozen set or its manifest.

usage: python settle_supplement_cmd0.py --out settle/supplement_cmd0.json --gpu N
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True
HERE = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/devset')
V007_DIR = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V007_DIR))
import run_dev_v007 as R  # noqa: E402  (hash checks only)

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--seconds', type=float, default=2.0)
ap.add_argument('--threshold-mm', type=float, default=1.0)
ap.add_argument('--envs', type=int, default=4)
ap.add_argument('--gpu', type=int, default=0)
args = ap.parse_args()
v007_sha = R.check_v007()
man, msha = R.check_manifest()

from boot import SimulationApp  # noqa: E402
import v007_env as V  # noqa: E402
kw, _ = V.app_settings(V.load_config())
kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)
import numpy as np  # noqa: E402

NOMINAL = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
scenes = {sid: json.loads((R.SCENES / f'{sid}.json').read_text()) for sid in sorted(man['scenes'])}
vman = json.loads((V007_DIR / 'scenes' / 'MANIFEST.json').read_text())
for e in NOMINAL:
    raw = (V007_DIR / 'scenes' / f'{e}.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == vman[e]['sha256']
    scenes[f'nominal_{e}'] = json.loads(raw)
ids = list(scenes)
fixed = np.array(V.load_config()['official']['block']['block_fixed_on_table'], bool)
movable = np.nonzero(~fixed)[0]
env = V.V007(app, num_envs=args.envs)
steps = int(round(args.seconds * env.action_hz))
rep = {'what': 'supplementary idle settle check, command held at cmd0 (diagnostic; not part of the frozen manifest)',
       'args': vars(args), 'dev_manifest_sha256': msha, 'v007_sha256': v007_sha, 'scenes': {}}
t0 = time.time()
for b0 in range(0, len(ids), args.envs):
    batch = ids[b0:b0 + args.envs]
    pad = batch + [batch[0]] * (args.envs - len(batch))
    sc = [scenes[e] for e in pad]
    env.reset(sc)
    P0 = np.array([s['block_poses0'] for s in sc], float)
    q0 = np.array([s['qpos0'] for s in sc], float)
    c0 = np.array([s['cmd0'] for s in sc], float)
    B, Q = [env.blocks()], [env.qpos()]
    for _ in range(steps):
        env.step(c0)
        B.append(env.blocks())
        Q.append(env.qpos())
    B, Q = np.asarray(B), np.asarray(Q)
    for i, e in enumerate(batch):
        disp = np.linalg.norm(B[:, i, :, :3] - P0[i][None, :, :3], axis=-1) * 1000
        mx = {int(k): float(disp[:, k].max()) for k in movable}
        jd = np.abs(Q[:, i, :] - q0[i][None]).max(0)
        rep['scenes'][e] = {'pass': all(v < args.threshold_mm for v in mx.values()), 'movable_max_disp_mm': mx,
                            'robot_joint_max_dev_rad': [round(float(v), 5) for v in jd]}
        print('SUPP', e, json.dumps({k: round(v, 4) for k, v in mx.items()}), 'robot max', round(float(jd.max()), 4), flush=True)
dev = [e for e in ids if e.startswith('dev_')]
rep['summary'] = {'dev_pass': sum(rep['scenes'][e]['pass'] for e in dev), 'dev_scenes': len(dev),
                  'nominal_pass': sum(rep['scenes'][e]['pass'] for e in ids if e.startswith('nominal_')),
                  'max_dev_disp_mm': max(max(rep['scenes'][e]['movable_max_disp_mm'].values()) for e in dev),
                  'max_robot_dev_rad': max(max(r['robot_joint_max_dev_rad']) for r in rep['scenes'].values())}
rep['wall_s'] = time.time() - t0
out = pathlib.Path(args.out)
assert not out.exists()
out.write_text(json.dumps(rep, indent=1))
print('SUMMARY', json.dumps(rep['summary']), flush=True)
app.close()
