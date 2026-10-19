"""v007 closed loop against a live tower-infer-v1 policy (local replica; NOT an official score).

N environments run in lockstep, each with its own WebSocket session. 10 Hz actions (chunks up to 16) are applied as
three 30 Hz ticks each; 210 s, no early stop. Observations follow the official worker: raw camera bytes (static
cameras NOT rotated to the dataset orientation; official raw videos carry display_rotation 180/180/0/0), joint
positions [2,7], gripper widths [2], instruction from the track. --image-orientation dataset is a diagnostic only.
Scenes are the frozen frame-0 files; demonstration HDF5 files are blocked by an audit hook.

usage: python closed_loop_v007.py --port 18788 --expected-policy-id ID --episodes validation --tag NAME [--seed 0]
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time
import uuid

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, required=True)
ap.add_argument('--expected-policy-id', required=True)
ap.add_argument('--episodes', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--envs', type=int, default=4)
ap.add_argument('--seconds', type=float, default=210.0)
ap.add_argument('--image-orientation', choices=['official', 'dataset'], default='official')
ap.add_argument('--gpu', type=int, default=0)
ap.add_argument('--video', action='store_true', help='per-episode mp4: observer view + four cameras, one frame per policy request')
ap.add_argument('--observer-eye', type=float, nargs=3, default=[900.0, -60.0, 850.0], help='mm, env frame (right-front high, chosen from observer_views2)')
ap.add_argument('--observer-target', type=float, nargs=3, default=[300.0, -400.0, 40.0], help='mm, env frame')
args = ap.parse_args()

from boot import SimulationApp
import v007_env as V
kw, _ = V.app_settings(V.load_config())
kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)

import numpy as np
sys.path.insert(0, str(V.W / 'reference/protocol'))
from tower_protocol import MAX_BYTES, pack, sample_seed, unpack
from websockets.sync.client import connect
import v007_metrics as M

VALIDATION = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
ids = VALIDATION if args.episodes == 'validation' else args.episodes.split(',')
scenes = {e: json.loads((V.V / 'scenes' / f'{e}.json').read_text()) for e in ids}
assert all(s['split'] != 'test' for s in scenes.values())
track = json.loads((V.W / 'reference/protocol/task3-2_track_10hz.json').read_text())
lower, upper = np.array(track['action_lower']), np.array(track['action_upper'])
out = V.V / 'results' / args.tag
out.mkdir(parents=True, exist_ok=False)


def deny_demo(event, params):
    if event == 'open' and params and isinstance(params[0], (str, bytes)):
        p = str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p:
            raise PermissionError('demonstration_access_forbidden_in_closed_loop')


sys.addaudithook(deny_demo)
env = V.V007(app, num_envs=args.envs)
if args.video:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    env.add_observer(args.observer_eye, args.observer_target)


def video_frame(ims, i, episode, step, pid):
    """1600x720: observer (960x720) left; four cameras upright (display only) 2x2 at 320x240 right."""
    canvas = Image.new('RGB', (1600, 720), (20, 20, 20))
    canvas.paste(Image.fromarray(ims[(i, 'observer')]).resize((960, 720)), (0, 0))
    for c, name in enumerate(V.CAMERAS):
        tile = Image.fromarray(V.V007.dataset_view(name, ims[(i, name)])).resize((320, 240))
        canvas.paste(tile, (960 + (c % 2) * 320, (c // 2) * 240))
    d = ImageDraw.Draw(canvas)
    lines = [f'v007 local replica - not an official score', f'{pid}', f'episode {episode}  seed {args.seed}',
             f'model input orientation: {args.image_orientation}', f't = {step / 10:6.1f} s   step {step}',
             'tiles: left_back | right_front / left_wrist | back_wrist (shown upright)']
    for k, line in enumerate(lines):
        d.text((975, 495 + 34 * k), line, fill=(230, 230, 230))
    return np.asarray(canvas)
CAM_NAMES = {name: d for name, (_, d, _) in V.CAMERAS.items()}
code = {n: hashlib.sha256((V.V / n).read_bytes()).hexdigest() for n in ['v007_env.py', 'closed_loop_v007.py', 'v007_metrics.py', 'configs/v007_frozen.json']}
steps_total = int(round(args.seconds * 10))
summary = []

for b0 in range(0, len(ids), args.envs):
    batch = ids[b0:b0 + args.envs]
    pad = batch + [batch[0]] * (args.envs - len(batch))  # padded slots run (lockstep) but are not connected/reported
    live = len(batch)
    env.reset([scenes[e] for e in pad])
    wss, pids, sessions, rid = [], [], [], [0] * live
    for i in range(live):
        ws = connect(f'ws://127.0.0.1:{args.port}', compression='deflate', max_size=MAX_BYTES, open_timeout=60)
        md = unpack(ws.recv(timeout=180))
        assert md['policy_id'] == args.expected_policy_id, md['policy_id']
        wss.append(ws); pids.append(md['policy_id']); sessions.append(str(uuid.uuid4()))
    def req(i, kind, **kw):
        rid[i] += 1
        return dict(protocol='tower-infer-v1', session_id=sessions[i], trial_id=f'v007-{args.tag}-{batch[i]}',
                    request_id=str(rid[i]), policy_id=pids[i], type=kind, **kw)
    for i in range(live):
        wss[i].send(pack(req(i, 'reset', seed=args.seed)))
        ack = unpack(wss[i].recv(timeout=180)); assert ack['type'] == 'reset_ack', ack
    queues = [[] for _ in range(live)]
    writers = [imageio.get_writer(str(out / f'{e}.mp4'), fps=5, codec='libx264', quality=7, macro_block_size=16,
                                  ffmpeg_log_level='error') for e in batch] if args.video else []
    hold = env.qpos().copy()  # padded slots hold their pose
    rec = {'q': [env.qpos()[:live]], 'blocks': [env.blocks()[:live]], 'actions': [], 'requests': [[] for _ in range(live)]}
    timing = {'render_s': 0.0, 'policy_s': 0.0, 'physics_s': 0.0}
    wall0 = time.time()
    for step in range(steps_total):
        need = [i for i in range(live) if not queues[i]]
        if need:
            t0 = time.time(); ims = env.images(envs=need); timing['render_s'] += time.time() - t0
            q = env.qpos()
            for i in need:
                images = {}
                for name, d in CAM_NAMES.items():
                    im = ims[(i, name)]
                    images[d] = V.V007.dataset_view(name, im) if args.image_orientation == 'dataset' else im
                obs = dict(schema=track['observation_schema'], step_index=step, sim_time_s=step / 10,
                           task_variant=track['variants'][0]['id'], instruction=track['variants'][0]['instruction'],
                           joint_positions=np.stack([q[i, :7], q[i, 8:15]]).astype(np.float32),
                           gripper_widths_m=q[i, [7, 15]].astype(np.float32), images=images)
                if writers:
                    writers[i].append_data(video_frame(ims, i, batch[i], step, pids[i]))
                r = req(i, 'infer', observation=obs)
                t0 = time.time(); wss[i].send(pack(r)); reply = unpack(wss[i].recv(timeout=track['inference_timeout_s'])); dt = time.time() - t0
                timing['policy_s'] += dt
                assert reply['type'] == 'infer_result' and reply['request_id'] == r['request_id'], reply.get('type')
                idx = len(rec['requests'][i])
                assert reply['sample_index'] == idx and reply['sample_seed'] == sample_seed(args.seed, idx) and reply['dt_s'] == 0.1
                chunk = np.asarray(reply['actions'], np.float64)
                assert chunk.ndim == 2 and chunk.shape[1] == 16 and 1 <= len(chunk) <= 16 and np.isfinite(chunk).all()
                assert (chunk >= lower - 1e-6).all() and (chunk <= upper + 1e-6).all(), 'action outside track bounds'
                queues[i] = list(chunk)
                rec['requests'][i].append({'step': step, 'latency_s': dt, 'len': len(chunk)})
        a = hold.copy()
        for i in range(live):
            a[i] = queues[i].pop(0)
        t0 = time.time()
        for _ in range(3):  # 10 Hz action = three 30 Hz ticks (official docs: actions)
            env.step(a)
        timing['physics_s'] += time.time() - t0
        rec['q'].append(env.qpos()[:live]); rec['blocks'].append(env.blocks()[:live]); rec['actions'].append(a[:live].copy())
        if (step + 1) % 100 == 0:
            print(f'PROGRESS batch{b0 // args.envs} t={(step + 1) / 10:.0f}s wall={time.time() - wall0:.0f}s {json.dumps({k: round(v) for k, v in timing.items()})}', flush=True)
    for ws in wss:
        ws.close()
    if writers:
        ims = env.images(envs=range(live))  # final state frame
        for i, w in enumerate(writers):
            w.append_data(video_frame(ims, i, batch[i], steps_total, pids[i]))
            w.close()
    Q, B, A = np.asarray(rec['q']), np.asarray(rec['blocks']), np.asarray(rec['actions'])
    for i, e in enumerate(batch):
        m = M.episode_metrics(scenes[e], Q[:, i], B[:, i], A[:, i])
        res = {'episode': e, 'policy_id': pids[i], 'seed': args.seed, 'image_orientation': args.image_orientation,
               'sim_seconds': steps_total / 10, 'requests': len(rec['requests'][i]),
               'mean_latency_s': float(np.mean([r['latency_s'] for r in rec['requests'][i]])),
               'batch_wall_s': time.time() - wall0, 'timing': timing, 'official_score': False, **m}
        np.savez_compressed(out / f'{e}.npz', q=Q[:, i], blocks=B[:, i], actions=A[:, i], t=np.arange(len(Q)) / 10)
        summary.append(res)
        (out / 'summary.json').write_text(json.dumps(summary, indent=1))
        print('EPISODE', json.dumps({k: res[k] for k in ['episode', 'grasp_successes', 'place_successes', 'progress', 'last_motion_s']}), flush=True)

agg = M.aggregate(summary)
(out / 'aggregate.json').write_text(json.dumps({'args': vars(args), 'code_sha256': code, 'unknowns': V.UNKNOWNS,
                                               'scorer': M.__doc__, 'aggregate': agg}, indent=1))
print('AGGREGATE', json.dumps(agg), flush=True)
app.close()
