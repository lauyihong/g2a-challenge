"""Task5 closed loop on scene manifests (rax-t5-20261026; AutoDL, Isaac Lab; local replica with the NON-OFFICIAL
reconstructed gripper layer; never an official score).

Derived from eval_latest_20261025/t5/closed_loop_t5.py (frozen, unchanged; same env, cameras, gripper layer, worker
emulation and scorer) with these additions:
  * scenes: (demo initial state, tower_lab robustness case, seed) from a manifest; env._rng is re-seeded per scene so
    the case parameters are identical for every policy; the realised case record is saved;
  * the env step counter is cleared per scene and every step asserts that the env did not auto-reset (a time-out
    reset of DirectRLEnv corrupts every scene after the first in one process: the frozen closed_loop_t5.py has that
    defect; PREREG_T5_COMPARE_AMEND1);
  * --policy: 'ws:PORT:POLICY_ID' (any tower-infer-v1 endpoint: the BC model or the program shim) or
    'inproc:BUNDLE_DIR' (the compiled program through program/runtime.ProgramRunner in this process; the official
    observation is rendered only when the program looks, and per-step rendering is switched off: rendering does not
    step physics).
Privileged block poses / joints are recorded for development analysis and scoring only; the policy never sees them.
usage: closed_loop_t5_scenes.py --variant V --scenes FILE --select NAMES|all --policy P --tag TAG --track T [--gpu 1]
"""
import argparse
import datetime
import json
import sys
import time
import traceback
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
T5 = Path('/root/autodl-tmp/tower_sim/eval_latest_20261025/t5')
ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument('--variant', required=True)
ap.add_argument('--scenes', required=True)
ap.add_argument('--select', default='all')
ap.add_argument('--policy', required=True)
ap.add_argument('--tag', required=True)
ap.add_argument('--gpu', type=int, default=1)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--seconds', type=float, default=210.0)
ap.add_argument('--updates', type=int, default=16)
ap.add_argument('--track', required=True)
ap.add_argument('--layer-mode', choices=['v1', 'direct'], default='v1')
ap.add_argument('--out-root', default=str(HERE.parent / 'results'))
args = ap.parse_args()
OUT = Path(args.out_root) / args.tag / args.variant
OUT.mkdir(parents=True, exist_ok=False)
rec = {'status': 'running', 'tool': 'closed_loop_t5_scenes', 'args': vars(args), 'official_score': False,
       'gripper_layer': 'reconstructed (non-official)', 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}


def write_rec():
    (OUT / 'run.json').write_text(json.dumps(rec, indent=1, default=str))


write_rec()
INPROC = args.policy.startswith('inproc:')
from isaaclab.app import AppLauncher  # noqa: E402
app = AppLauncher(headless=True, enable_cameras=True, device=f'cuda:{args.gpu}').app
try:
    import numpy as np
    import torch
    sys.path.insert(0, '/root/autodl-tmp/isaaclab_tower/src')
    sys.path.insert(0, '/root/autodl-tmp/isaaclab_tower/src/scripts')
    sys.path.insert(0, '/root/autodl-tmp/tower_sim/full_replica_20261025')
    sys.path.insert(0, '/root/autodl-tmp/tower_sim/reference/protocol')
    sys.path.insert(0, str(T5))
    sys.path.insert(0, str(T5 / 'pylib'))
    import tower_lab
    from tower_lab import assets as A
    from tower_lab.env import TowerEnv
    import cams45
    import gripper_layer as G
    from analyze_replay import half_of, run_scorer_batch
    from tower_protocol import MAX_BYTES, pack, sample_seed, unpack
    from websockets.sync.client import connect

    G.load_table(T5 / 'contact_table.json')
    G.P['mode'] = args.layer_mode
    track = json.loads(Path(args.track).read_text())
    tv = next(t for t in track['variants'] if t['id'] == args.variant)
    dt = track['action_dt_s']
    lo, hi = np.array(track['action_lower']), np.array(track['action_upper'])
    OFFICIAL = {'low': 'left_back_camera', 'high': 'right_front_camera', 'left_wrist': 'left_wrist_camera',
                'back_wrist': 'back_wrist_camera'}
    man = json.loads(Path(args.scenes).read_text())
    scenes = man['scenes'][args.variant]
    if args.select != 'all':
        keep = args.select.split(',')
        scenes = [s for s in scenes if s['name'] in keep]
        assert len(scenes) == len(keep), 'unknown scene name'
    rec['scenes'] = scenes
    rec['manifest_sha256'] = __import__('hashlib').sha256(Path(args.scenes).read_bytes()).hexdigest()
    splits = ('train',) if man['split'] == 'train' else ('validation',)
    cfg = tower_lab.make_cfg(args.variant, num_envs=1, colocated=True, terminate_on_success=False, terminate_on_failure=False,
                             episode_length_s=args.seconds + 20.0, reset_splits=splits)
    cfg.sim.device = f'cuda:{args.gpu}'
    if INPROC:
        cfg.sim.render_interval = 10 ** 9  # render only when the program looks (cams45 renders on demand)
    env = TowerEnv(cfg)
    env.reset()
    ids = torch.arange(1, device=env.device)
    env.reset_to(ids, [scenes[0]['episode']])
    R = cams45.Renderer(env)
    rec['renderer'] = R.report
    R.images(updates=64)
    sys.path.insert(0, str(HERE))
    import lighting_t5
    LIGHT = lighting_t5.Lighting(R)  # the 'lighting' case (render-only approximation; AMEND5)
    off = A.load_official(args.variant)
    fixed = off['block']['block_fixed_on_table']
    half = [half_of(s) for s in env.block_specs]
    GR = [7, 15]
    if INPROC:
        bundle = Path(args.policy.split(':', 1)[1])
        sys.path.insert(0, str(bundle))
        import controller_t5
        import runtime
        rec['program_version'] = controller_t5.VERSION
    summary = []
    for sc in scenes:
        e = sc['episode']
        d = A.load_episode(args.variant, e)
        assert d['split'] == man['split'], (e, d['split'])
        env._rng = np.random.default_rng(sc['seed'])
        env.reset_to(ids, [e], ['nominal' if sc['case'] == 'lighting' else sc['case']])
        # reset_to() does not clear DirectRLEnv's step counter: without this, the env auto-resets (time-out at
        # episode_length_s) in the middle of every scene after the first one (found 10-26 01:2xZ; see AMEND1)
        env.episode_length_buf[:] = 0
        case_rec = dict(case=sc['case'])
        try:  # realised physical parameters of the movable blocks (privileged; recorded for analysis only)
            rows = env.blk_rows[0].cpu().numpy()
            mov = [k for k in range(len(fixed)) if not fixed[k]]
            if hasattr(env, '_mass0'):
                ms = env.blocks_view.get_masses().cpu().numpy().reshape(-1)[rows]
                m0 = env._mass0.numpy().reshape(-1)[rows]
                mt = env.blocks_view.get_material_properties().cpu().numpy()[rows]
                case_rec.update(mass_mult=(ms[mov] / m0[mov]).round(4).tolist(), static_friction=mt[mov, 0, 0].round(4).tolist(),
                                dynamic_friction=mt[mov, 0, 1].round(4).tolist())
            case_rec['pose_delta_mm'] = ((env.block_state()[0].cpu().numpy()[0][mov, :2] - d['blocks'][0][mov, :2]) * 1000).round(3).tolist()
        except Exception as exc:  # noqa: BLE001
            case_rec['error'] = repr(exc)
        if sc['case'] == 'lighting':  # physics nominal; the renderer's lights changed for this scene only
            lc = lighting_t5.sample(np.random.default_rng(sc['seed']))
            c0 = env.block_state()[0].cpu().numpy()[0][:, :2].mean(0) * 1000.0
            case_rec['lighting'] = LIGHT.apply(lc, c0)
        q0 = env.joint_state()[0].cpu().numpy()
        b0 = env.block_state()[0].cpu().numpy()[0]
        layer = G.GripperLayer(1, q0[:, GR])
        Q, B, CMD, DRV = [q0[0]], [b0], [], []
        lat, nreq = [], 0

        def observe(step, images=True):
            q = Q[-1]
            o = dict(schema='tower-challenge-observation-v1', step_index=step, sim_time_s=step * dt,
                     task_variant=args.variant, instruction=tv['instruction'],
                     joint_positions=np.stack([q[:7], q[8:15]]).astype(np.float32),
                     gripper_widths_m=q[GR].astype(np.float32))
            if not images:  # in-process only: the program asked for joints only (runtime observe(images=False))
                return o
            env.sim.forward()  # PhysX block poses -> render side (does not step physics)
            ims = R.images(updates=args.updates)
            o['images'] = {OFFICIAL[n]: np.ascontiguousarray(cams45.display(n, ims[n])) for n in OFFICIAL}
            return o
        if INPROC:
            runner = runtime.ProgramRunner(controller_t5.main)
        else:
            _, port, pid = args.policy.split(':', 2)
            ws = connect(f'ws://127.0.0.1:{port}', compression=None, max_size=MAX_BYTES, open_timeout=60)
            m = unpack(ws.recv(timeout=180))
            assert m['policy_id'] == pid, m['policy_id']
            session, rid = str(uuid.uuid4()), [0]

            def req(kind, **kw):
                rid[0] += 1
                return dict(protocol='tower-infer-v1', session_id=session, trial_id=f'rax-t5-{args.tag}-{sc["name"]}',
                            request_id=str(rid[0]), policy_id=pid, type=kind, **kw)
            ws.send(pack(req('reset', seed=args.seed)))
            assert unpack(ws.recv(timeout=180))['type'] == 'reset_ack'
        queue = []
        wall0 = time.time()
        steps = int(round(args.seconds / dt))
        for step in range(steps):
            if not queue:
                t0 = time.time()
                if INPROC:
                    cur = Q[-1].copy()
                    a, info = runner.request(lambda flag=None, s=step: observe(s, images=flag is not False), cur)
                else:
                    r = req('infer', observation=observe(step))
                    ws.send(pack(r))
                    reply = unpack(ws.recv(timeout=track['inference_timeout_s']))
                    assert reply['type'] == 'infer_result' and reply['request_id'] == r['request_id'], reply.get('error', reply.get('type'))
                    assert reply['sample_index'] == nreq and reply['sample_seed'] == sample_seed(args.seed, nreq)
                    a = reply['actions']
                lat.append(time.time() - t0)
                nreq += 1
                a = np.asarray(a, np.float64)
                assert a.ndim == 2 and a.shape[1] == 16 and 1 <= len(a) <= track['max_chunk_actions'] and np.isfinite(a).all()
                assert (a >= lo - 1e-6).all() and (a <= hi + 1e-6).all()
                queue = list(a)
            a = queue.pop(0)
            drv = a.copy()
            drv[GR] = layer(a[GR][None], Q[-1][GR][None])[0]
            env.step(torch.as_tensor(drv[None], dtype=torch.float32, device=env.device))
            assert not bool(env.reset_buf.any()), f'env auto-reset at step {step}: the scene would be corrupted'
            Q.append(env.joint_state()[0].cpu().numpy()[0])
            B.append(env.block_state()[0].cpu().numpy()[0])
            CMD.append(a); DRV.append(drv[GR])
            if (step + 1) % 1800 == 0:
                print(f'PROGRESS {sc["name"]} t={(step + 1) * dt:.0f}s wall={time.time() - wall0:.0f}s requests={nreq}', flush=True)
        if INPROC:
            prog_log = dict(records=runner.records, result=runner.result, error=runner.error,
                            observations_read=runner.observations_read, hold_requests=runner.hold_requests)
            runner.close()
        else:
            ws.close()
            prog_log = dict(metadata=dict(policy_id=m['policy_id'], artifact_identity=m['artifact_identity']))
        Bn = np.asarray(B, np.float64)
        order = [t['block_index'] for t in d['target_mapping']]
        goals = [t['goal'] for t in d['target_mapping']]
        sc_ = run_scorer_batch('t5', [Bn], half, fixed, order, goals=[goals])[0]
        from scipy.spatial.transform import Rotation
        gerr = [dict(block_id=t['block_id'], pos_mm=float(np.linalg.norm(Bn[-1, t['block_index'], :3] - np.asarray(t['goal'][:3])) * 1000),
                     ang_deg=float((Rotation.from_quat(Bn[-1, t['block_index'], 3:]).inv() * Rotation.from_quat(t['goal'][3:])).magnitude() * 180 / np.pi))
                for t in d['target_mapping']]
        walls = [k for k in range(len(fixed)) if not fixed[k] and k not in order]
        res = dict(scene=sc['name'], episode=e, case=sc['case'], seed=sc['seed'], success_final=sc_['success'], ops=sc_['ops'],
                   ops_planned=len(order), failed=sc_['failed'], first_done_s=[None if x is None else x * dt for x in sc_['first']],
                   goal_err=gerr, walls_disp_max_mm=float(np.linalg.norm(Bn[:, walls, :3] - Bn[0, walls, :3], axis=2).max() * 1000) if walls else None,
                   requests=nreq, mean_latency_s=float(np.mean(lat)), max_latency_s=float(np.max(lat)), wall_s=time.time() - wall0,
                   case_record=case_rec, official_score=False)
        np.savez_compressed(OUT / f'{sc["name"]}.npz', q=np.asarray(Q), blocks=Bn, cmd=np.asarray(CMD), drive=np.asarray(DRV),
                            b0=b0)
        (OUT / f'{sc["name"]}_policy.json').write_text(json.dumps(prog_log, indent=1, default=float))
        LIGHT.restore()
        summary.append(res)
        (OUT / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
        print('EPISODE', json.dumps({k: res[k] for k in ('scene', 'case', 'success_final', 'ops', 'failed', 'requests', 'wall_s')}, default=float), flush=True)
    rec['status'] = 'finished'
    rec['aggregate'] = dict(n=len(summary), success=sum(s['success_final'] for s in summary),
                            ops=sum(s['ops'] for s in summary), ops_planned=sum(s['ops_planned'] for s in summary))
    write_rec()
    print('END status=finished', json.dumps(rec['aggregate']), flush=True)
except BaseException as exc:  # noqa: BLE001
    rec['status'] = 'failed'
    rec['error'] = ''.join(traceback.format_exception(exc))[-4000:]
    write_rec()
    print('END status=failed', repr(exc)[:300], flush=True)
    raise
finally:
    import os
    os._exit(0)
