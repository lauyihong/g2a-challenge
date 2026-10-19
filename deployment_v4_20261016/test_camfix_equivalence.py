"""Equivalence test of serve_v4 (camera orientation fix) against serve_v3, same checkpoint (2026-10-16). Localhost only.

D = images as stored in a Task3-2 validation HDF5 (training orientation); O = D with the static cameras rotated 180 deg,
which is what the official evaluation delivers (see serve_v4.py). Same seed, same steps, one connection per case:
  main:     v4(O) must equal v3(D)        -> under official inputs the fixed server behaves as the replica-evaluated one
  control:  v4(D) vs v3(D), v3(O) vs v3(D) -> size of the change when the orientation is wrong (what G42h/A/ACT saw)
Also checks that every Task3-2 HDF5 records the same camera_transforms. Synthetic use of demonstration observations as
static test inputs only; nothing is fed back to any policy run.
"""
import sys, io, json, asyncio, argparse, pathlib
import numpy as np, h5py
from PIL import Image
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import pack, unpack, MAX_BYTES
from websockets.asyncio.client import connect

TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']
ROT = {'left_back_camera', 'right_front_camera'}
DATA = B / 'data/data/task3-2_vertical_stacking_2'


def load(episode, steps):
    with h5py.File(DATA / f'{episode}.hdf5', 'r') as f:
        qpos = f['observations/qpos'][:]
        obs = []
        for s in steps:
            i = min(int(round(s * 3)), len(qpos) - 1)   # 30 Hz recording, 10 Hz steps
            imgs = {}
            for c in CAMS:
                blob = f['observations/images/' + c][i]
                raw = blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob)
                with Image.open(io.BytesIO(raw)) as im:
                    imgs[c] = np.asarray(im.convert('RGB'))
            q = qpos[i].astype('<f4')
            assert q.shape == (16,), q.shape
            obs.append(dict(step=s, joints=np.stack([q[0:7], q[8:15]]).astype('<f4'), grip=np.array([q[7], q[15]], '<f4'), images=imgs))
    return obs


def official(images):
    return {c: (np.ascontiguousarray(v[::-1, ::-1]) if c in ROT else v) for c, v in images.items()}


async def session(port, obs, orient, tag):
    acts = []
    async with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:
        md = unpack(await asyncio.wait_for(ws.recv(), 30))
        base = dict(protocol='tower-infer-v1', session_id=f'camfix-{tag}', policy_id=md['policy_id'], trial_id=f'camfix-{tag}')
        await ws.send(pack(dict(base, request_id=f'{tag}-r', type='reset', seed=7)))
        assert unpack(await asyncio.wait_for(ws.recv(), 30))['type'] == 'reset_ack'
        for k, o in enumerate(obs):
            imgs = official(o['images']) if orient == 'O' else o['images']
            ob = dict(schema=TRACK['observation_schema'], step_index=o['step'], sim_time_s=o['step'] / 10, task_variant=TRACK['variants'][0]['id'],
                      instruction=TRACK['variants'][0]['instruction'], joint_positions=o['joints'], gripper_widths_m=o['grip'], images=imgs)
            await ws.send(pack(dict(base, request_id=f'{tag}-{k}', type='infer', observation=ob)))
            r = unpack(await asyncio.wait_for(ws.recv(), 600))
            assert r['type'] == 'infer_result', r
            acts.append(np.asarray(r['actions'], np.float64))
    return md, np.stack(acts)


async def main(a):
    files = sorted(DATA.glob('*.hdf5'))
    transforms = set()
    for p in files:
        with h5py.File(p, 'r') as f:
            transforms.add(f.attrs['camera_transforms'] if isinstance(f.attrs['camera_transforms'], str) else f.attrs['camera_transforms'].decode())
    episode = json.loads((B / 'comparison/data_protocol.json').read_text())['split']['validation'][0]
    obs = load(episode, [0, 16, 32, 48, 64, 80, 96, 112])
    md3, v3D = await session(a.v3, obs, 'D', 'v3D')
    md4, v4O = await session(a.v4, obs, 'O', 'v4O')
    _, v4D = await session(a.v4, obs, 'D', 'v4D')
    _, v3O = await session(a.v3, obs, 'O', 'v3O')
    main_diff = float(np.abs(v4O - v3D).max())
    joints = list(range(7)) + list(range(8, 15))
    ctrl = lambda x: dict(max_abs=float(np.abs(x - v3D).max()), mean_abs_joint_rad=float(np.abs(x - v3D)[..., joints].mean()),
                          per_step_max_joint_rad=np.abs(x - v3D)[..., joints].max(axis=(1, 2)).round(5).tolist())
    res = dict(scope='localhost equivalence test with demonstration images as static inputs; not a closed-loop result',
               hdf5_files=len(files), camera_transforms_recorded=sorted(transforms), episode=episode, steps=[o['step'] for o in obs],
               v3=dict(policy_id=md3['policy_id'], plugin=md3.get('plugin'), plugin_version=md3.get('plugin_version'), identity=md3.get('artifact_identity')),
               v4=dict(policy_id=md4['policy_id'], plugin=md4.get('plugin'), plugin_version=md4.get('plugin_version'), identity=md4.get('artifact_identity')),
               main_v4O_vs_v3D_max_abs=main_diff, control_v4D_vs_v3D=ctrl(v4D), control_v3O_vs_v3D=ctrl(v3O))
    res['passed'] = bool(len(transforms) == 1 and main_diff <= a.tol and res['control_v4D_vs_v3D']['max_abs'] > 100 * max(main_diff, 1e-7))
    pathlib.Path(a.output).write_text(json.dumps(res, indent=2))
    print('CAMFIX_EQUIVALENCE', json.dumps(res), flush=True)
    sys.exit(0 if res['passed'] else 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--v3', type=int, default=9210)
    ap.add_argument('--v4', type=int, default=9211)
    ap.add_argument('--tol', type=float, default=1e-5)
    ap.add_argument('--output', required=True)
    asyncio.run(main(ap.parse_args()))
