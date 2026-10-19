"""Closed-loop rollout of one locally served pi0.5 checkpoint: one fixed scene, one local environment.

Round 3 (2026-10-14): pi05_v2_20261013/closed_loop_v2.py plus --full, which does not stop at the first local
success and always runs the whole 210 s, as the official episodes do; the summary then reports the first success
time and whether the success rule still holds at the end. Without --full it behaves exactly as v2.
Official track prompt, 10 Hz, 16-step chunks. The policy receives only the standard current observation;
demonstration files cannot be opened during the rollout. Local proxy only: not an official result.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')
os.environ.setdefault('LP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
import json
import hashlib
import time
import asyncio
import uuid
import argparse
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, '/nvme4/tower-challenge-training/evaluation/pi05_v2_20261013')
import envs
from envs import B, E, CAMS
sys.path.insert(0, str(E / 'policy_only_20261012'))
from rollout import fingerprint
sys.path.insert(0, str(B / 'closed_loop_20261012/official'))
from tower_protocol import pack, unpack, sample_seed, MAX_BYTES
from websockets.asyncio.client import connect

TRACK = B / 'closed_loop_20261012/task3-2_track_10hz.json'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def grip_center(e):
    return (e.d.body('back_gripper_link1').xpos + e.d.body('back_gripper_link2').xpos) / 2


async def run(args):
    steps_total = round(args.seconds * 10)
    initial, track = json.loads(Path(args.scene).read_text()), json.loads(TRACK.read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    e = envs.make(args.env)
    sys.addaudithook(envs.deny_demonstrations)
    e.reset(initial['qpos'], initial['block_poses'])
    frozen = fingerprint(e.m)
    states, blocks, centers, actions, events, requests = [e.state()], [e.blocks()], [grip_center(e).copy()], [], [], []
    held_streak, held_max = np.zeros(2, int), np.zeros(2, int)
    first_bilateral = first_grasp = first_close = None
    stable, success, step, idx, placed_max, wall, b0 = 0, False, 0, 0, 0, time.monotonic(), e.blocks().copy()
    first_success = None
    writer = subprocess.Popen(['/usr/local/bin/ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', '1280x544', '-r', '5', '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '23', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out / 'rollout.mp4')], stdin=subprocess.PIPE)
    try:
        async with connect(f'ws://127.0.0.1:{args.port}', compression=None, max_size=MAX_BYTES, ping_timeout=None) as ws:
            md = unpack(await ws.recv())
            write(out / 'config.json', dict(scope='local proxy closed loop; NOT official; development scene', environment=args.env,
                scene=initial['episode'], scene_sha256=sha(args.scene), instruction=track['variants'][0]['instruction'], base_seed=args.seed,
                seconds=args.seconds, action_hz=10, chunk=args.chunk, physics_hz=round(1 / e.m.opt.timestep), model_fingerprint=frozen,
                policy_id=md['policy_id'], environment_files=envs.FROZEN_FILES + (envs.CALIBRATED_FILES if args.env == 'calibrated' else []),
                demonstration_access='blocked by audit hook during the rollout'))
            sid, rid = str(uuid.uuid4()), 0

            def req(typ, **kw):
                nonlocal rid
                rid += 1
                return dict(protocol='tower-infer-v1', session_id=sid, trial_id='v2-' + initial['episode'][8:14], request_id=f'{sid}-{rid}',
                            policy_id=md['policy_id'], type=typ, **kw)
            await ws.send(pack(req('reset', seed=args.seed)))
            assert unpack(await ws.recv())['type'] == 'reset_ack'
            while step < steps_total and (args.full or not success):
                obs = e.observation(step, track)
                tic = time.monotonic()
                await ws.send(pack(req('infer', observation=obs)))
                reply = unpack(await asyncio.wait_for(ws.recv(), 900))
                assert reply['type'] == 'infer_result', reply
                assert reply['sample_index'] == idx and reply['sample_seed'] == sample_seed(args.seed, idx) and reply['dt_s'] == .1
                chunk = reply['actions']
                assert chunk.shape == (16, 16) and np.isfinite(chunk).all()
                requests.append(dict(step=step, input_state=e.state().tolist(), action_chunk=chunk.tolist(), sample_index=idx,
                    sample_seed=reply['sample_seed'], latency_s=time.monotonic() - tic,
                    image_sha256={c: hashlib.sha256(obs['images'][c].tobytes()).hexdigest() for c in CAMS}))
                idx += 1
                for a in chunk[:args.chunk]:
                    if step >= steps_total:
                        break
                    e.step(a)
                    step += 1
                    q, b, st = e.state(), e.blocks(), e.status()
                    lift = b[6:, 2] - b0[6:, 2]
                    bilateral = np.array([{'back_gripper_link1', 'back_gripper_link2'} <= set(c) for c in st['finger_contacts']])
                    held = bilateral & (lift > .02)
                    held_streak = np.where(held, held_streak + 1, 0)
                    held_max = np.maximum(held_max, held_streak)
                    if bilateral.any() and first_bilateral is None:
                        first_bilateral = step / 10
                    if (held_streak >= 5).any() and first_grasp is None:
                        first_grasp = step / 10
                    if q[15] < .06 and first_close is None:
                        first_close = step / 10
                    placed_max = max(placed_max, st['placed_near_target'])
                    stable = stable + 1 if st['success_candidate'] and not any(st['finger_contacts']) else 0
                    success = stable >= 10
                    if success and first_success is None:
                        first_success = step / 10
                    states.append(q); blocks.append(b); actions.append(a.copy()); centers.append(grip_center(e).copy())
                    events.append(dict(step=step, **st, held_streak_steps=held_streak.tolist()))
                    if step % 2 == 0:
                        canvas = Image.new('RGB', (1280, 544))
                        canvas.paste(Image.fromarray(e.image('left_back_camera')), (0, 64))
                        canvas.paste(Image.fromarray(e.image('back_wrist_camera')), (640, 64))
                        d = ImageDraw.Draw(canvas)
                        d.text((12, 10), f'{md["policy_id"]} / env={args.env} / scene {initial["episode"][8:14]} / t={step / 10:.1f}s', fill='white')
                        d.text((12, 31), f'held_lift={held_max.max() / 10:.1f}s grasp_pass={bool((held_max >= 5).any())} placed={st["placed_near_target"]}/2 | local proxy NOT official', fill='white')
                        writer.stdin.write(np.asarray(canvas).tobytes())
                    if success and not args.full:
                        break
    finally:
        writer.stdin.close()
        assert writer.wait() == 0
        assert fingerprint(e.m) == frozen, 'Environment parameters changed during the rollout'
        e.close()
    b, centers = np.array(blocks), np.array(centers)
    np.savez_compressed(out / 'trajectory.npz', state=np.array(states), block_poses=b, actions=np.array(actions), gripper_reference=centers, time=np.arange(len(states)) * .1)
    write(out / 'events.json', events)
    write(out / 'requests.json', requests)
    distance = np.linalg.norm(centers[:, None, :] - b[:, 6:, :3], axis=2).min(axis=1)
    reversals, cancel = [], []
    for prev, new in zip(requests, requests[1:]):
        if new['step'] < 200:
            continue
        p, n = np.array(prev['action_chunk'])[:args.chunk, 8:15], np.array(new['action_chunk'])[:, 8:15]  # executed part only
        v, jump = p[-1] - p[0], n[0] - p[-1]
        if float(v @ v) > 1e-12:
            reversals.append(float(v @ jump) < 0)
            cancel.append(-float(v @ jump) / float(v @ v))
    envs.check_sources(args.env)
    result = dict(policy_id=md['policy_id'], environment=args.env, scene=initial['episode'][8:14], base_seed=args.seed, chunk=args.chunk, seconds=step / 10,
        task_success=bool(success), grasp_pass=bool((held_max >= 5).any()), first_bilateral_s=first_bilateral, first_valid_grasp_s=first_grasp,
        first_close_s=first_close, max_contiguous_held_lift_s=(held_max / 10).tolist(), max_lift_mm=(np.max(b[:, 6:, 2] - b0[6:, 2], axis=0) * 1000).tolist(),
        placed_near_target_final=events[-1]['placed_near_target'], placed_near_target_max=placed_max,
        closest_gripper_reference_to_block_cm=float(distance.min() * 100),
        reverse_boundary_fraction_after20=float(np.mean(reversals)) if reversals else None,
        median_progress_undone_after20=float(np.median(cancel)) if cancel else None,
        fallen=any(s['fallen'] for s in events), requests=len(requests), wall_seconds=time.monotonic() - wall,
        environment_files_unchanged=True, valid_for_official_score=False,
        full_run=bool(args.full), first_success_s=first_success, success_at_end=bool(success))
    write(out / 'summary.json', result)
    print('COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--env', choices=['frozen', 'calibrated'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=210)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--chunk', type=int, default=16, help='how many of the 16 predicted actions are executed before the next request')
    ap.add_argument('--full', action='store_true', help='always run the whole time limit instead of stopping at the first local success')
    args = ap.parse_args()
    assert 1 <= args.chunk <= 16
    asyncio.run(run(args))
