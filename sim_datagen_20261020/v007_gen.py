"""D1 data generation in the frozen v007 replica (Isaac Sim 5.1), training-only.  Approved: user 2026-10-20 (D1 code,
route B); rendering profile rebuilt_wood_ao_off_preview_v1 for generated data (user 2026-10-20 01:46 UTC).

Frozen v007 is imported, never modified (six files hash-pinned).  No demonstration HDF5 is opened (audit hook); the
teacher reads only templates/*.npz derived from split['train'].  Scenes: train_rand_v1 only (split 'train_rand').

Modes (one Isaac process; launched through precision_20261019/devset/isaac_run.sh, which appends --gpu N):
  settle  2 s idle hold (command = qpos0), movable blocks must move < 1 mm            -> <out>/settle.json
  teach   pass 1: teacher closed loop, physics only (no image capture); success filter;
          pass 2 (--images 5hz): same batch, same slot order, replay the *executed* commands open loop and capture the
          policy cameras at 5 Hz for the passing slots; pass-2 states must reproduce pass 1 (else re-scored)
          -> <out>/episodes/<scene>.hdf5 (+ <out>/records/<scene>.npz for every slot, kept or not)
  replay  open-loop replay of executed commands from --replay-dir records (I3 physics A/B, determinism checks);
          with --images 5hz: pass 2 of a pass-1-only teach run (same scene list and order => same batches), renders
          the kept slots and writes their episodes
  student DAgger rollouts of a live policy (port / expected id / seed), 5 Hz dataset-orientation images stored
Flags: --no-rebuild (G1 baseline arm: original materials, AO left as frozen), --dart-sigma (OFF by default).
"""
import argparse
import hashlib
import io
import json
import pathlib
import sys
import time

sys.dont_write_bytecode = True
TS = pathlib.Path('/root/autodl-tmp/tower_sim')
V007_DIR = TS / 'v007'
HERE = pathlib.Path(__file__).resolve().parent
PINNED_V007_SHA256 = {
    'closed_loop_v007.py': '603a4c0fbd1c74cc7bed04ac8e9c7782c654f06ad70e7cf018fe78bb6a843f78',
    'v007_env.py': 'b059f1083c0f8ed09adcd1dc1d6b60db9eec08bf312a0aa155aedd07c6ff0c63',
    'v007_metrics.py': '0d79e6bd84143ba4734bd3b873c77270d22671692a8492f5b5220f0aa46b1261',
    'configs/v007_frozen.json': '380c55ac32939156957beb0c4cdcf1606bf516953bb9f57ea72b18a841a7b485',
    'boot.py': 'd132a5379cd7fcb98f4eabfab98745c77f3b6f719e38da891a7440bc75a61853',
    'official_config_v007.json': '12ee49e5345ecb010551026fec8895e783ff29ea31ef86ed224db0a4d9191270',
}
REBUILD_PY = TS / 'scene_inspection_20261019/rebuild_preview_materials.py'
POLICY_CAMS = {'low': 'left_back_camera', 'left_wrist': 'left_wrist_camera', 'back_wrist': 'back_wrist_camera'}

ap = argparse.ArgumentParser()
ap.add_argument('--mode', choices=['settle', 'teach', 'replay', 'student'], required=True)
ap.add_argument('--scenes', required=True, help='directory of tr_*.json (or a json list file of paths)')
ap.add_argument('--out', required=True)
ap.add_argument('--templates', default=str(HERE / 'templates'))
ap.add_argument('--replay-dir', default=None)
ap.add_argument('--images', choices=['none', '5hz'], default='none', help='capture the policy cameras (every --image-stride steps)')
ap.add_argument('--image-stride', type=int, default=2, help='10 Hz steps between captures: 2 = 5 Hz, 4 = 2.5 Hz')
ap.add_argument('--no-rebuild', action='store_true')
ap.add_argument('--dart-sigma', type=float, default=0.0)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--offset', type=int, default=0)
ap.add_argument('--envs', type=int, default=4)
ap.add_argument('--tail-s', type=float, default=2.0, help='hold the final command this long after the teacher ends')
ap.add_argument('--keep-xy-mm', type=float, default=2.0)
ap.add_argument('--keep-deg', type=float, default=2.0)
ap.add_argument('--port', type=int, default=0, help='student: local policy port')
ap.add_argument('--expected-policy-id', default=None)
ap.add_argument('--seed', type=int, default=42, help='student: policy sampling seed')
ap.add_argument('--seconds', type=float, default=75.0, help='student: episode length')
ap.add_argument('--gpu', type=int, default=0)
args = ap.parse_args()


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


CODE = {n: sha(V007_DIR / n) for n in PINNED_V007_SHA256}
bad = {n: v for n, v in CODE.items() if v != PINNED_V007_SHA256[n]}
assert not bad, f'v007 frozen files changed: {bad}'
OWN = {p.name: sha(p) for p in [pathlib.Path(__file__), HERE / 'teacher.py', HERE / 'kin_np.py',
                                 HERE / 'nero_back_chain.json', REBUILD_PY]}
sys.path.insert(0, str(V007_DIR))
sys.path.insert(0, str(HERE))
from boot import SimulationApp  # noqa: E402
import v007_env as V  # noqa: E402

kw, _ = V.app_settings(V.load_config())
kw.update({'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})
app = SimulationApp(kw)

import numpy as np  # noqa: E402
import v007_metrics as M  # noqa: E402
from kin_np import BackArm  # noqa: E402
from teacher import Teacher, TeacherCfg, Template  # noqa: E402


def deny_demo(event, params):
    if event == 'open' and params and isinstance(params[0], (str, bytes)):
        p = str(params[0]).lower()
        if '.hdf5' in p and '/datagen_20261020/' not in p or '/tower_sim/data/' in p:
            raise PermissionError(f'demonstration_access_forbidden: {p}')


sys.addaudithook(deny_demo)


def load_scenes():
    src = pathlib.Path(args.scenes)
    files = sorted(src.glob('tr_*.json')) if src.is_dir() else [pathlib.Path(p) for p in json.loads(src.read_text())]
    files = files[args.offset:]
    if args.limit:
        files = files[:args.limit]
    out = []
    for f in files:
        raw = f.read_bytes()
        s = json.loads(raw)
        assert s['split'] == 'train_rand' and s['episode'] == f.stem, f
        out.append((s, hashlib.sha256(raw).hexdigest()))
    return out


def jpeg(im):
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(im).save(b, format='JPEG', quality=95)
    return np.frombuffer(b.getvalue(), np.uint8)


out_dir = pathlib.Path(args.out)
out_dir.mkdir(parents=True, exist_ok=False)
(out_dir / 'records').mkdir()
(out_dir / 'episodes').mkdir()
env = V.V007(app, num_envs=args.envs)
scenes = load_scenes()
run = dict(args=vars(args), v007_sha256=CODE, own_sha256=OWN, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           render_profile=None if args.no_rebuild else 'rebuilt_wood_ao_off_preview_v1', unknowns=V.UNKNOWNS, batches=[])
rebuilt = False


def ensure_profile():
    """Apply the user-approved render profile once per process (after the first reset, before any physics step
    that is recorded): AO off + rebuilt wood materials.  --no-rebuild keeps the frozen look (I3 baseline arm)."""
    global rebuilt
    if args.no_rebuild or rebuilt:
        return
    import carb
    import importlib.util
    carb.settings.get_settings().set('/rtx/ambientOcclusion/enabled', False)
    spec = importlib.util.spec_from_file_location('rebuild_preview_materials', REBUILD_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    run['rebuild_report'] = mod.rebuild(env)
    rebuilt = True


def ep_metrics(scene, Q, B, A):
    m = M.episode_metrics(scene, Q, B, A)
    return json.loads(json.dumps(m, default=float))


def keep(m, tlog):
    pl = m['placement']
    ok = bool(m['task_success'])
    xy = [p.get('xy_err_mm', 1e9) for p in pl]
    ang = [p.get('angle_err_deg', 1e9) for p in pl]
    disturbed = m['disturbed_block_occurrences'] > 0
    reasons = []
    if not ok:
        reasons.append('not_success')
    if len(xy) != 2 or max(xy) > args.keep_xy_mm:
        reasons.append('xy')
    if len(ang) != 2 or max(ang) > args.keep_deg:
        reasons.append('angle')
    if disturbed:
        reasons.append('disturbed')
    if tlog.get('warnings'):
        reasons.append('teacher_warning')
    return not reasons, reasons


def settle_mode():
    rep = {}
    for b0 in range(0, len(scenes), args.envs):
        batch = scenes[b0:b0 + args.envs]
        pad = batch + [batch[0]] * (args.envs - len(batch))
        sc = [s for s, _ in pad]
        env.reset(sc)
        ensure_profile()
        P0 = np.array([s['block_poses0'] for s in sc])
        q0 = np.array([s['qpos0'] for s in sc])
        Bs = [env.blocks()]
        for _ in range(60):
            env.step(q0)
            Bs.append(env.blocks())
        Bs = np.asarray(Bs)
        for i, (s, h) in enumerate(batch):
            disp = np.linalg.norm(Bs[:, i, 6:8, :3] - P0[i][None, 6:8, :3], axis=-1).max() * 1000
            rep[s['episode']] = dict(sha256=h, max_disp_mm=float(disp), passed=bool(disp < 1.0))
            print('SETTLE', s['episode'], round(float(disp), 4), flush=True)
    run['settle'] = rep
    run['settle_summary'] = dict(n=len(rep), passed=sum(v['passed'] for v in rep.values()))


def rollout(sc, teachers=None, replay=None, capture=None):
    """Lockstep rollout of len(sc) env slots at 10 Hz (3 x 30 Hz ticks each).  teachers: closed loop; replay: list of
    executed-command arrays (open loop).  capture: set of slot indices to image at 5 Hz.  Returns per-slot arrays."""
    n = len(sc)
    env.reset(sc)
    ensure_profile()
    Q, B, L, X, F, G, IMG = ([[] for _ in range(n)] for _ in range(7))
    done = [False] * n
    tail = [0] * n
    tail_n = int(round(args.tail_s * 10))
    t = 0
    last = [np.array(s['cmd0'], float) for s in sc]
    while not all(done) and t < 4000:
        q, b = env.qpos(), env.blocks()
        if capture and t % args.image_stride == 0:
            need = [i for i in sorted(capture) if not done[i] and (replay is None or len(X[i]) < len(replay[i]['exe']))]
            if need:
                ims = env.images(envs=need)
                for i in need:
                    IMG[i].append((t, {POLICY_CAMS[c]: jpeg(np.ascontiguousarray(V.V007.dataset_view(c, ims[(i, c)])))
                                       for c in POLICY_CAMS}))
        cmd = np.zeros((n, 16))
        for i in range(n):
            if done[i]:
                cmd[i] = last[i]
                continue
            if teachers is not None:
                te = teachers[i]
                if te.finished():
                    lab, exe, info = last[i], last[i], dict(gate=None)
                    tail[i] += 1
                    frame = -1
                else:
                    lab, exe, info = te.act(q[i].astype(float), b[i].astype(float))
                    frame = te.last_frame
            else:
                R = replay[i]
                k = len(X[i])
                if k >= len(R['exe']):
                    done[i] = True
                    cmd[i] = last[i]
                    continue
                lab, exe, info, frame = R['lab'][k], R['exe'][k], dict(gate=None), int(R['frame'][k])
            Q[i].append(q[i]); B[i].append(b[i]); L[i].append(lab); X[i].append(exe); F[i].append(frame)
            G[i].append(info.get('gate') or '')
            cmd[i] = exe
            last[i] = exe
            if teachers is not None and teachers[i].finished() and tail[i] >= tail_n:
                done[i] = True
        for _ in range(3):
            env.step(cmd)
        t += 1
    return [dict(q=np.array(Q[i]), blocks=np.array(B[i]), lab=np.array(L[i]), exe=np.array(X[i]), frame=np.array(F[i]),
                 gate=np.array(G[i]), images=IMG[i]) for i in range(n)]


def write_episode(path, s, h, r, m, tlog, provenance):
    import h5py
    with h5py.File(path, 'w') as f:
        f.create_dataset('q10', data=r['q'].astype(np.float32))
        f.create_dataset('blocks10', data=r['blocks'].astype(np.float32))
        f.create_dataset('label10', data=r['lab'].astype(np.float32))
        f.create_dataset('exec10', data=r['exe'].astype(np.float32))
        f.create_dataset('tpl_frame10', data=r['frame'].astype(np.int32))
        f.create_dataset('phase10', data=r['phase'].astype(np.int16))
        f.create_dataset('gate10', data=np.array([g.encode() for g in r['gate']], dtype='S8'))
        idx = np.array([t for t, _ in r['images']], np.int32)
        f.create_dataset('image_frames10', data=idx)
        vl = h5py.vlen_dtype(np.uint8)
        for cam in POLICY_CAMS.values():
            d = f.create_dataset(f'images/{cam}', (len(idx),), dtype=vl)
            for j, (_, ims) in enumerate(r['images']):
                d[j] = ims[cam]
        f.attrs['scene_json'] = json.dumps(s)
        f.attrs['scene_sha256'] = h
        f.attrs['metrics_json'] = json.dumps(m)
        f.attrs['teacher_log_json'] = json.dumps(tlog, default=float)
        f.attrs['provenance_json'] = json.dumps(provenance)
        f.attrs['sim_generated'] = True
        f.attrs['teacher'] = 'privileged_scripted_v1'
        f.attrs['camera_orientation'] = 'dataset_view (left_back rotated 180 like the training JPEGs)'
        f.attrs['rate_hz'] = 10
        f.attrs['image_rate_hz'] = 10 / args.image_stride


def same(a, b):
    return bool(np.array_equal(a['q'], b['q']) and np.array_equal(a['blocks'], b['blocks']))


def teach_mode():
    arm = BackArm()
    tcfg = TeacherCfg(dart_sigma=args.dart_sigma)
    prov = dict(v007_sha256=CODE, own_sha256=OWN, render_profile=run['render_profile'], dart_sigma=args.dart_sigma,
                teacher_cfg=tcfg.__dict__, keep_xy_mm=args.keep_xy_mm, keep_deg=args.keep_deg)
    for b0 in range(0, len(scenes), args.envs):
        batch = scenes[b0:b0 + args.envs]
        pad = batch + [batch[0]] * (args.envs - len(batch))
        sc = [s for s, _ in pad]
        teachers = []
        for j, s in enumerate(sc):
            tpl = Template.load(pathlib.Path(args.templates) / f"{s['gen']['base_episode']}.npz", s['target_mapping'])
            teachers.append(Teacher(tpl, arm, TeacherCfg(dart_sigma=args.dart_sigma, dart_seed=s['gen']['seed'])))
        t0 = time.time()
        try:
            r1 = rollout(sc, teachers=teachers)
        except RuntimeError as ex:
            print('BATCH_FAIL', [s['episode'] for s, _ in batch], repr(ex), flush=True)
            run['batches'].append(dict(scenes=[s['episode'] for s, _ in batch], error=repr(ex)))
            continue
        res = []
        for i, (s, h) in enumerate(batch):
            m = ep_metrics(s, r1[i]['q'], r1[i]['blocks'], r1[i]['exe'])
            ok, why = keep(m, teachers[i].log)
            np.savez_compressed(out_dir / 'records' / f"{s['episode']}.npz", q=r1[i]['q'], blocks=r1[i]['blocks'],
                                lab=r1[i]['lab'], exe=r1[i]['exe'], frame=r1[i]['frame'], gate=r1[i]['gate'])
            (out_dir / 'records' / f"{s['episode']}.json").write_text(json.dumps(
                dict(scene=s['episode'], sha256=h, metrics=m, keep=ok, reasons=why, teacher=teachers[i].log), default=float))
            res.append((ok, why, m))
            print('PASS1', s['episode'], 'KEEP' if ok else f'DROP {why}', flush=True)
        brec = dict(scenes=[s['episode'] for s, _ in batch], keep=[r[0] for r in res], pass1_s=time.time() - t0)
        cap = {i for i, r in enumerate(res) if r[0]}
        if args.images == '5hz' and cap:
            t1 = time.time()
            rep = [dict(lab=r1[i]['lab'], exe=r1[i]['exe'], frame=r1[i]['frame']) for i in range(len(sc))]
            r2 = rollout(sc, replay=rep, capture=cap)
            for i in sorted(cap):
                s, h = batch[i]
                identical = same(r1[i], r2[i])
                m2 = ep_metrics(s, r2[i]['q'], r2[i]['blocks'], r2[i]['exe'])
                ok2, why2 = keep(m2, teachers[i].log)
                ph = teachers[i].t.phase10
                r2[i]['phase'] = np.where(r2[i]['frame'] >= 0, ph[np.clip(r2[i]['frame'], 0, len(ph) - 1)], 13)
                if ok2:
                    write_episode(out_dir / 'episodes' / f"{s['episode']}.hdf5", s, h, r2[i], m2, teachers[i].log,
                                  dict(prov, pass2_identical_to_pass1=identical, pass1_metrics=res[i][2]))
                print('PASS2', s['episode'], 'identical' if identical else 'DIFFERS', 'WRITE' if ok2 else f'DROP {why2}', flush=True)
                brec.setdefault('pass2', {})[s['episode']] = dict(identical=identical, keep=ok2, reasons=why2)
            brec['pass2_s'] = time.time() - t1
        run['batches'].append(brec)
        (out_dir / 'run.json').write_text(json.dumps(run, default=float, indent=1))


def student_mode():
    """DAgger rollouts: a live tower-infer-v1 policy (same protocol and observation as closed_loop_v007.py: raw,
    official-orientation images, joints [2,7], gripper widths [2]) drives the env slots; every even 10 Hz step the
    three policy cameras are stored in dataset orientation (5 Hz) for later teacher labelling (dagger_label.py).
    Teacher labels are NOT computed here (offline, CPU)."""
    sys.path.insert(0, str(V.W / 'reference/protocol'))
    from tower_protocol import MAX_BYTES, pack, sample_seed, unpack
    from websockets.sync.client import connect
    import uuid
    track = json.loads((V.W / 'reference/protocol/task3-2_track_10hz.json').read_text())
    lower, upper = np.array(track['action_lower']), np.array(track['action_upper'])
    cam_names = {name: d for name, (_, d, _) in V.CAMERAS.items()}
    steps_total = int(round(args.seconds * 10))
    for b0 in range(0, len(scenes), args.envs):
        batch = scenes[b0:b0 + args.envs]
        pad = batch + [batch[0]] * (args.envs - len(batch))
        live = len(batch)
        sc = [s for s, _ in pad]
        env.reset(sc)
        ensure_profile()
        wss, sessions, rid, pids = [], [], [0] * live, []
        for i in range(live):
            ws = connect(f'ws://127.0.0.1:{args.port}', compression='deflate', max_size=MAX_BYTES, open_timeout=60)
            md = unpack(ws.recv(timeout=180))
            assert md['policy_id'] == args.expected_policy_id, md['policy_id']
            wss.append(ws); pids.append(md['policy_id']); sessions.append(str(uuid.uuid4()))

        def req(i, kind, **kw):
            rid[i] += 1
            return dict(protocol='tower-infer-v1', session_id=sessions[i], trial_id=f"d1dagger-{batch[i][0]['episode']}",
                        request_id=str(rid[i]), policy_id=pids[i], type=kind, **kw)
        for i in range(live):
            wss[i].send(pack(req(i, 'reset', seed=args.seed)))
            assert unpack(wss[i].recv(timeout=180))['type'] == 'reset_ack'
        queues = [[] for _ in range(live)]
        hold = env.qpos().copy()
        Q, B, X, IMG, REQ = ([[] for _ in range(live)] for _ in range(5))
        t0 = time.time()
        for step in range(steps_total):
            q, b = env.qpos(), env.blocks()
            need = [i for i in range(live) if not queues[i]]
            cap = list(range(live)) if step % 2 == 0 else need
            ims = env.images(envs=cap) if cap else {}
            if step % 2 == 0:
                for i in range(live):
                    IMG[i].append((step, {POLICY_CAMS[c]: jpeg(np.ascontiguousarray(V.V007.dataset_view(c, ims[(i, c)])))
                                          for c in POLICY_CAMS}))
            for i in need:
                obs = dict(schema=track['observation_schema'], step_index=step, sim_time_s=step / 10,
                           task_variant=track['variants'][0]['id'], instruction=track['variants'][0]['instruction'],
                           joint_positions=np.stack([q[i, :7], q[i, 8:15]]).astype(np.float32),
                           gripper_widths_m=q[i, [7, 15]].astype(np.float32),
                           images={d: ims[(i, name)] for name, d in cam_names.items()})
                r = req(i, 'infer', observation=obs)
                wss[i].send(pack(r))
                reply = unpack(wss[i].recv(timeout=track['inference_timeout_s']))
                assert reply['type'] == 'infer_result' and reply['request_id'] == r['request_id']
                assert reply['sample_index'] == len(REQ[i]) and reply['sample_seed'] == sample_seed(args.seed, len(REQ[i]))
                chunk = np.asarray(reply['actions'], np.float64)
                assert chunk.ndim == 2 and chunk.shape[1] == 16 and 1 <= len(chunk) <= 16 and np.isfinite(chunk).all()
                assert (chunk >= lower - 1e-6).all() and (chunk <= upper + 1e-6).all()
                queues[i] = list(chunk)
                REQ[i].append(step)
            a = hold.copy()
            for i in range(live):
                a[i] = queues[i].pop(0)
                Q[i].append(q[i]); B[i].append(b[i]); X[i].append(a[i].copy())
            for _ in range(3):
                env.step(a)
        for ws in wss:
            ws.close()
        for i, (s, h) in enumerate(batch):
            r = dict(q=np.array(Q[i]), blocks=np.array(B[i]), exe=np.array(X[i]), images=IMG[i])
            m = ep_metrics(s, r['q'], r['blocks'], r['exe'])
            import h5py
            with h5py.File(out_dir / 'episodes' / f"{s['episode']}_s{args.seed}.hdf5", 'w') as f:
                f.create_dataset('q10', data=r['q'].astype(np.float32))
                f.create_dataset('blocks10', data=r['blocks'].astype(np.float32))
                f.create_dataset('exec10', data=r['exe'].astype(np.float32))
                f.create_dataset('request_steps', data=np.array(REQ[i], np.int32))
                idx = np.array([t for t, _ in r['images']], np.int32)
                f.create_dataset('image_frames10', data=idx)
                vl = h5py.vlen_dtype(np.uint8)
                for cam in POLICY_CAMS.values():
                    d = f.create_dataset(f'images/{cam}', (len(idx),), dtype=vl)
                    for j, (_, ims_j) in enumerate(r['images']):
                        d[j] = ims_j[cam]
                f.attrs['scene_json'] = json.dumps(s)
                f.attrs['scene_sha256'] = h
                f.attrs['metrics_json'] = json.dumps(m)
                f.attrs['policy_id'] = pids[i]
                f.attrs['seed'] = args.seed
                f.attrs['provenance_json'] = json.dumps(dict(v007_sha256=CODE, own_sha256=OWN, render_profile=run['render_profile'],
                                                             kind='student_rollout_for_dagger'))
            print('STUDENT', s['episode'], m['progress'], [round(p['xy_err_mm'], 2) for p in m['placement']], flush=True)
        run['batches'].append(dict(scenes=[s['episode'] for s, _ in batch], wall_s=time.time() - t0))
        (out_dir / 'run.json').write_text(json.dumps(run, default=float, indent=1))


def replay_mode():
    rd = pathlib.Path(args.replay_dir)
    rep_out = {}
    for b0 in range(0, len(scenes), args.envs):
        batch = scenes[b0:b0 + args.envs]
        pad = batch + [batch[0]] * (args.envs - len(batch))
        sc = [s for s, _ in pad]
        recs = [dict(np.load(rd / f"{s['episode']}.npz")) for s in sc]
        metas = [json.loads((rd / f"{s['episode']}.json").read_text()) for s in sc]
        cap = {i for i in range(len(batch)) if metas[i]['keep']} if args.images == '5hz' else None
        r = rollout(sc, replay=recs, capture=cap)
        for i, (s, h) in enumerate(batch):
            ref = recs[i]
            n = min(len(ref['q']), len(r[i]['q']))
            dq = float(np.abs(r[i]['q'][:n] - ref['q'][:n]).max())
            db = float(np.linalg.norm(r[i]['blocks'][:n, :, :3] - ref['blocks'][:n, :, :3], axis=-1).max() * 1000)
            m = ep_metrics(s, r[i]['q'], r[i]['blocks'], r[i]['exe'])
            rep_out[s['episode']] = dict(max_abs_q_rad=dq, max_block_dev_mm=db, bit_identical=same(r[i], dict(q=ref['q'], blocks=ref['blocks'])),
                                         metrics=m)
            np.savez_compressed(out_dir / 'records' / f"{s['episode']}.npz", **{k: r[i][k] for k in ('q', 'blocks', 'lab', 'exe', 'frame', 'gate')})
            print('REPLAY', s['episode'], 'max_block_dev_mm', round(db, 4), flush=True)
            if cap and i in cap:
                ok2, why2 = keep(m, metas[i]['teacher'])
                identical = rep_out[s['episode']]['bit_identical']
                ph = np.load(pathlib.Path(args.templates) / f"{s['gen']['base_episode']}.npz")['phase10']
                r[i]['phase'] = np.where(r[i]['frame'] >= 0, ph[np.clip(r[i]['frame'], 0, len(ph) - 1)], 13)
                if ok2 and identical:
                    prov = dict(v007_sha256=CODE, own_sha256=OWN, render_profile=run['render_profile'],
                                pass1_run=str(rd.parent), pass1_record_sha256=sha(rd / f"{s['episode']}.npz"),
                                keep_xy_mm=args.keep_xy_mm, keep_deg=args.keep_deg, pass2_identical_to_pass1=identical,
                                dart_sigma=float(json.loads((rd.parent / 'run.json').read_text())['args'].get('dart_sigma', 0.0)))
                    write_episode(out_dir / 'episodes' / f"{s['episode']}.hdf5", s, h, r[i], m, metas[i]['teacher'], prov)
                print('RENDER', s['episode'], 'WRITE' if ok2 and identical else f'DROP {why2} identical={identical}', flush=True)
    run['replay'] = rep_out


t_start = time.time()
if args.mode == 'settle':
    settle_mode()
elif args.mode == 'teach':
    teach_mode()
elif args.mode == 'student':
    assert args.port and args.expected_policy_id
    student_mode()
else:
    replay_mode()
run['wall_s'] = time.time() - t_start
run['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
(out_dir / 'run.json').write_text(json.dumps(run, default=float, indent=1))
print('RUN_COMPLETE', args.mode, out_dir, flush=True)
app.close()
