"""tower-infer-v1 server for the multi-task pi0.5 policy (Task1-3, six variants, 10 Hz) with the training data's camera
orientation applied to the delivered images (2026-10-17).

Model: comparison_mt/runs/pi05mt_t123_s42_20261015 (full fine-tune on all six Task1-3 variants, trainer
comparison_mt/train_mt.py, checkpoint 30000 = best = final). Everything the model sees is rebuilt exactly as the trainer
built it (train_mt.py MTData.batch / evaluate, checked by test_mt_parity.py):
  * state [18] = L_j1..7, L_grip, B_j1..7, B_grip, lift_L, lift_B: the frozen adapter maps the official observation to
    [jp[0], g[0], jp[1], g[1], 0, 0] (tower_current_adapter.Candidate.prepare; gripper_widths_m are the full opening
    widths in metres like the training qpos; both lifters are exactly 0 in every prepared training frame);
    normalised with the pooled q01/q99 of norms_mt.npz and clipped to [-1, 1] in float32 (train_mt.py:689,707);
  * prompt = mt_prompt.prompt_for(task_variant, observation["instruction"]) = the served instruction verbatim + the
    layer suffix of the task_variant (user decision 2026-10-15; training used the official instruction of the family);
    PaligemmaTokenizer(128) with the discretised state (train_mt.py:690);
  * images: left_back -> base_0_rgb, left_wrist -> left_wrist_0_rgb, back_wrist -> right_wrist_0_rgb; the training
    HDF5 root attribute camera_transforms (left_back / right_front rotate_180, wrists identity, identical in all 331
    Task1-3 files and checked for every task at start) is applied to the delivered arrays first, then the frozen PIL
    bilinear resize to 224 (as prepare_mt.py:217). The official evaluation delivers the Isaac images without that
    transform (serve_v4.py, verified 2026-10-16 on official Task3-2 videos; for Task1/2 this follows from identical
    simulator/camera configuration in every task's HDF5, not yet seen on official Task1/2 frames);
  * model: Pi0Config(pi05, horizon 16, action_dim 32, max_token_len 128, discrete state), params-only checkpoint
    restored exactly as train_mt.py restore_params; 10 flow steps; inputs placed with the trainer's 1-device mesh
    sharding (train_mt.py:1086-1088,1172);
  * output: un-normalised with the pooled action q01/q99; the dimensions inactive in THAT task's training actions are
    set to that task's training mean (norms_mt.npz active_<task> / action_mean_<task>, train_mt.py:1173-1174; for the
    3-x tasks this holds the whole left arm at its training mean pose); the first 16 dims clipped to the track bounds
    by the frozen adapter (bounded()).
No phase input and no done-hold: the done-hold of serve_v4 counts Task3-2's two releases and is not defined for the
other tasks (Task1 has 4-6 placements), so it is deliberately not offered here.

Track (--track): the frozen adapter takes bounds, cameras, observation/action schema, action_dt_s and the accepted
task_variant ids from the track file; any task_variant not listed there is rejected with the frozen
`invalid_task_variant` error, as is any listed id the model was not trained on (start is refused in that case).
  * default: the official Task3-2 10 Hz track (closed_loop_20261012/task3-2_track_10hz.json), i.e. only Task3-2 is
    served, as on the official endpoint that exists today;
  * a Task1-3 evaluation needs the official Task1-3 10 Hz track.json (website: Connect your model -> Task1-3 six tasks
    -> 10 Hz -> Download track.json), passed with --track. Its variants[].id must be the six ids below, its
    action_lower/action_upper (track-level, shared by all variants) become the clipping bounds, action_dt_s must be 0.1
    and the three model cameras must be 480x640. Each served instruction is compared with the training instruction at
    start (mt_prompt.check_instruction) and recorded in the manifest; a difference is reported, never rewritten;
  * test_track_task123_local.json (make_local_test_track.py) is a LOCAL TEST track only: the Task3-2 track with six
    variants and the documented instructions; it is not official and must not be used for an official submission.

For manual official evaluation. Listens on 127.0.0.1 only; nothing here opens a public route.
- Request handling, seed stream, observation validation and action bounding are the frozen adapter's code
  (tower_current_adapter.Candidate / handler_factory), unchanged on disk; this process reports its own plugin name
  and version (task123-pi05-mt-camfix / 1), because its inputs differ from the frozen candidates'.
- Seeds: key = fold_in(key(sample_seed & 0xffffffff), sample_seed >> 32) of tower-seed-stream-v1 (frozen adapter).
- The artifact identity is a sha256 over the checkpoint files, run config, norms, pi_normalization, data protocol,
  tokenizer, mt_prompt.py, this file and the camera_transforms setting; written once next to this script and verified
  on every start (a changed identity, policy id or track under the same key refuses to start).
- A passive per-connection log keeps the low-dimensional observation fields and the returned actions (no images). It
  never feeds back into the policy.
GPU: exactly one GPU index in CUDA_VISIBLE_DEVICES (PCI bus order), idle at start (< 1 GiB used, no compute process);
after JAX init this process must hold memory on that GPU's UUID only (pattern of train_mt.py gpu7_owner_check).
"""
import os
import re
import sys
import json
import time
import types
import shutil
import asyncio
import hashlib
import argparse
import itertools
import importlib.util
import subprocess
import pathlib

sys.dont_write_bytecode = True
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
MT = B / 'comparison_mt'
RUN_DEFAULT = MT / 'runs/pi05mt_t123_s42_20261015'
HERE = pathlib.Path(__file__).resolve().parent
PLUGIN, VERSION = 'task123-pi05-mt-camfix', '1'
TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
         'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']
# From the training HDF5 root attribute camera_transforms (identical in every Task1-3 episode; checked at start).
CAMERA_TRANSFORMS = {'left_back_camera': 'rotate_180', 'right_front_camera': 'rotate_180',
                     'left_wrist_camera': 'identity', 'back_wrist_camera': 'identity'}
Q_KEYS = ['state_center', 'state_scale', 'action_center', 'action_scale']
HORIZON, DIMS, PAD, MAX_TOKENS = 16, 18, 14, 128          # train_mt.py:194
TOKENIZER_SRC = MT / 'openpi-cache/big_vision/paligemma_tokenizer.model'
TOKENIZER = HERE / 'openpi-cache/big_vision/paligemma_tokenizer.model'
TOKENIZER_SHA = '8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'  # train_mt.py:128
# Input audit: every observation field this server reads, and what for.
OBSERVATION_KEYS_READ = {
    'schema': 'validated (frozen adapter)', 'task_variant': 'validated against the track; selects layer suffix and mask',
    'instruction': 'prompt, verbatim + layer suffix', 'step_index': 'validated only', 'sim_time_s': 'validated only',
    'joint_positions': 'state', 'gripper_widths_m': 'state',
    'images.left_back_camera': 'model input (rotate_180, resize 224)', 'images.left_wrist_camera': 'model input (resize 224)',
    'images.back_wrist_camera': 'model input (resize 224)', 'images.right_front_camera': 'shape-validated only'}

# Environment (before JAX starts). Forced like train_mt.py FORCED_ENV: the XLA flags and device order of training.
os.environ.update({'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'XLA_FLAGS': '--xla_gpu_enable_triton_gemm=false',
                   'HF_HUB_OFFLINE': '1', 'WANDB_MODE': 'disabled', 'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1',
                   'TOWER_DEADLINE': '2099-01-01T00:00:00+00:00', 'OPENPI_DATA_HOME': str(HERE / 'openpi-cache')})
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.60')


def sha(path):
    with pathlib.Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def nvidia_smi(*query):
    out = subprocess.run(['nvidia-smi', *query, '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    return [tuple(x.strip() for x in line.split(',')) for line in out.stdout.splitlines() if line.strip()]


def gpu_guard():
    """Exactly one GPU index visible; that GPU idle (< 1 GiB used, no compute process) before this process uses it."""
    index = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not re.fullmatch(r'\d+', index):
        raise SystemExit('serve_mt.py: expose exactly one GPU by its nvidia-smi index (CUDA_VISIBLE_DEVICES=<n>)')
    info = {r[0]: r for r in nvidia_smi('--query-gpu=index,uuid,memory.used,name')}
    if index not in info:
        raise SystemExit(f'serve_mt.py: no GPU {index}')
    uuid = info[index][1]
    busy = [r for r in nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory') if r[0] == uuid]
    if busy or int(info[index][2]) >= 1024:
        raise SystemExit(f'serve_mt.py: GPU{index} is in use ({info[index][2]} MiB, processes {busy}); refusing to start')
    return {'index': index, 'uuid': uuid, 'name': info[index][3], 'memory_used_mib_at_start': int(info[index][2])}


def gpu_owner_check(timeout=60):
    """After JAX created its client: this PID holds memory on GPU_INFO's UUID only, and no other PID uses that GPU."""
    pid, mine, others = str(os.getpid()), set(), []
    end = time.monotonic() + timeout
    while True:
        apps = nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory')
        mine = {r[0] for r in apps if r[1] == pid}
        others = [r[1:] for r in apps if r[0] == GPU_INFO['uuid'] and r[1] != pid]
        if mine or time.monotonic() > end:
            break
        time.sleep(2)
    if mine != {GPU_INFO['uuid']} or others:
        raise SystemExit(f'GPU check failed after JAX init: this process on {sorted(mine)} (want only GPU{GPU_INFO["index"]} '
                         f'{GPU_INFO["uuid"]}), other processes there: {others}')
    return {'pid': int(pid), 'gpu_uuids_of_this_process': sorted(mine), 'other_processes_on_gpu': others}


GPU_INFO = gpu_guard()

# The tokenizer is read from a sha-checked copy next to this script, so openpi never touches comparison*/ caches.
if not TOKENIZER.exists():
    TOKENIZER.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TOKENIZER_SRC, TOKENIZER.with_name('.tokenizer.tmp'))
    os.replace(TOKENIZER.with_name('.tokenizer.tmp'), TOKENIZER)
assert sha(TOKENIZER) == TOKENIZER_SHA, 'tokenizer differs from training'

# numpydantic (imported by openpi) rewrites a type stub inside the shared venv on import; same no-op stand-in as
# train_mt.py:134-142 so this process writes nothing there (no runtime effect).
if 'numpydantic' not in sys.modules:
    _shim = types.ModuleType('numpydantic.meta')
    _shim.update_ndarray_stub = lambda: None
    sys.modules['numpydantic.meta'] = _shim

sys.path.insert(0, str(B))
sys.path.insert(0, str(H))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import tower_current_adapter as A  # noqa: E402
from comparison_pi05 import M, pi0_config, tokenizer, sharding, jax, nnx  # noqa: E402

# The prompt rule shared with training, loaded by path exactly as train_mt.py:172-175.
MT_PROMPT_PATH = MT / 'mt_prompt.py'
_spec = importlib.util.spec_from_file_location('mt_prompt', MT_PROMPT_PATH)
mt_prompt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mt_prompt)
jax.config.update('jax_compilation_cache_dir', str(HERE / 'jax-cache'))


def oriented(images):
    """Delivered official arrays -> training orientation (serve_v4.py:49-56). rotate_180 keeps [H, W, 3]."""
    out = dict(images)
    for cam, t in CAMERA_TRANSFORMS.items():
        assert t in ('identity', 'rotate_180'), t
        if t == 'rotate_180' and cam in out:
            out[cam] = np.ascontiguousarray(np.asarray(out[cam])[::-1, ::-1])
    return out


def check_camera_transforms(protocol, per_task=3):
    """The transforms applied here must equal what the training episodes of every task record."""
    import h5py
    seen = {}
    for t in TASKS:
        for e in protocol['tasks'][t]['split']['train'][:per_task]:
            with h5py.File(B / 'data/data' / t / f'{e}.hdf5', 'r') as f:
                v = f.attrs['camera_transforms']
                recorded = json.loads(v if isinstance(v, str) else v.decode())
            assert {f'{k}_camera': x for k, x in recorded.items()} == CAMERA_TRANSFORMS, (t, e, recorded)
            seen[t] = seen.get(t, 0) + 1
    return seen


class MTPredictor:
    """The run's own inference: train_mt.py MTData.batch (inputs), restore_params (model), evaluate (outputs)."""

    def __init__(self, run=RUN_DEFAULT, checkpoint='best'):
        assert jax.device_count() == 1, 'Expose one GPU only'
        assert checkpoint in ('best', 'final')
        self.run = pathlib.Path(run).resolve()
        assert self.run.parent == MT / 'runs', self.run
        self.name = self.run.name
        self.config = json.loads((self.run / 'config.json').read_text())
        self.complete = json.loads((self.run / 'complete.json').read_text())
        assert self.complete['ok'], 'run did not complete'
        self.step = json.loads((self.run / f'{checkpoint}_metrics.json').read_text())['step']
        self.checkpoint = self.run / 'checkpoints' / str(self.step) / 'params'
        assert self.checkpoint.is_dir(), self.checkpoint
        assert sha(MT_PROMPT_PATH) == self.config['code_sha256']['mt_prompt.py'], 'mt_prompt.py changed since training'
        assert sha(TOKENIZER) == self.config['tokenizer_sha256']
        self.protocol_path = MT / 'data_protocol_mt.json'
        assert sha(self.protocol_path) == self.config['protocol_sha256'], 'data protocol changed since training'
        self.norms_path = self.run / 'norms_mt.npz'
        assert sha(self.norms_path) == self.config['norms_sha256'], 'norms changed since training'
        norms = dict(np.load(self.norms_path))
        pi_norm = dict(np.load(self.run / 'pi_normalization.npz'))
        self.q = {k: norms[k] for k in Q_KEYS}
        for k in Q_KEYS:
            assert self.q[k].dtype == np.float32 and self.q[k].shape == (DIMS,) and np.array_equal(self.q[k], pi_norm[k]), k
        self.tasks = list(self.config['task_order'])
        assert self.tasks == sorted(TASKS), self.tasks
        self.active = {t: norms['active_' + t].astype(bool) for t in self.tasks}
        self.fill = {t: norms['action_mean_' + t].astype(np.float32) for t in self.tasks}
        assert np.array_equal(norms['active_union'], np.any([self.active[t] for t in self.tasks], axis=0))
        self.prompts = {t: mt_prompt.training_prompt(t) for t in self.tasks}
        assert self.prompts == self.config['prompts'], 'prompt rule differs from training'
        assert self.config['cameras'] == dict(zip(M.IMAGE_KEYS, A.CAMERAS)), self.config['cameras']
        self.tok = tokenizer.PaligemmaTokenizer(max_len=MAX_TOKENS)
        mc = pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON, action_dim=32, max_token_len=MAX_TOKENS,
                                  discrete_state_input=True, paligemma_variant='gemma_2b', action_expert_variant='gemma_300m')
        model = mc.load(M.restore_params(self.checkpoint), remove_extra_params=False)
        model.eval()
        self.graph, self.params = nnx.split(model)
        jax.block_until_ready(self.params)
        assert sum(x.size for x in jax.tree.leaves(self.params)) == self.config['params']
        mesh = sharding.make_mesh(1)
        self.ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        graph = self.graph

        @jax.jit
        def sample(params, rng, observation):
            model = nnx.merge(graph, params)
            model.eval()
            return model.sample_actions(rng, observation, num_steps=10)
        self.sample = sample
        print('MT_CHECKPOINT_RESTORED', json.dumps({'run': self.name, 'step': self.step, 'tasks': self.tasks}), flush=True)

    def observation(self, images, state, prompts):
        """images uint8 [B,3,224,224,3] in CAMERAS order, state float32 [B,18], one prompt per row (MTData.batch)."""
        images, state = np.asarray(images), np.asarray(state)
        n = len(state)
        if state.shape != (n, DIMS) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError('Expected finite float32 [B,18] state')
        if images.shape != (n, 3, 224, 224, 3) or images.dtype != np.uint8 or len(prompts) != n:
            raise ValueError('Expected RGB uint8 [B,3,224,224,3] and one prompt per row')
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        tokens, masks = zip(*(self.tok.tokenize(p, s) for p, s in zip(prompts, st)))
        tokens, masks = np.array(tokens, dtype=np.int32), np.array(masks, dtype=bool)
        if masks.sum(1).max() >= MAX_TOKENS:      # training asserted this impossible; never truncate the state
            raise ValueError('invalid_instruction')
        return M.Observation.from_dict({
            'image': {k: images[:, c] for c, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(n, bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, PAD))),
            'tokenized_prompt': tokens, 'tokenized_prompt_mask': masks})

    def unmasked(self, images, state, prompts, key):
        """Raw-unit [B,16,18] before the per-task inactive-dimension fill."""
        out = np.asarray(self.sample(self.params, key, jax.device_put(self.observation(images, state, prompts), self.ds)))
        return out[:, :, :DIMS] * self.q['action_scale'] + self.q['action_center']

    def predict(self, images, state, tasks, prompts, key):
        """key: a jax PRNG key. Returns raw-unit float32 [B,16,18], inactive dims of each row's task = its train mean."""
        raw = self.unmasked(images, state, prompts, key)
        for b, t in enumerate(tasks):
            raw[b][:, ~self.active[t]] = self.fill[t][~self.active[t]]
        if raw.shape != (len(state), HORIZON, DIMS) or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError('invalid_model_output')
        return raw


class MTCandidate(A.Candidate):
    """The frozen adapter's candidate with the multi-task model: prepare/bounded/infer/metadata inherited unchanged."""

    @classmethod
    def build(cls, track, manifest, predictor):
        check_track(track, predictor)
        c = cls.__new__(cls)  # skip A.Candidate.__init__: it accepts the Task3-2 track only and loads a frozen model
        c.kind, c.track, c.manifest = 'pi05', track, manifest
        c.lo, c.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        c.predictor, c.jax, c.norm = predictor, jax, None
        return c

    def model_inputs(self, obs):
        """Validated official observation -> (rgb [1,3,224,224,3] uint8, state [1,18] float32, [task], [prompt])."""
        state = self.prepare(obs)                     # frozen validation and state mapping (raises frozen error codes)
        tv = obs['task_variant']
        if tv not in self.predictor.active:
            raise ValueError('invalid_task_variant')
        try:
            prompt = mt_prompt.prompt_for(tv, obs['instruction'])
        except (TypeError, ValueError):
            raise ValueError('invalid_instruction') from None
        images = oriented(obs['images'])
        rgb = np.stack([np.asarray(Image.fromarray(images[c]).resize((224, 224), Image.Resampling.BILINEAR))
                        for c in A.CAMERAS])[None]
        return rgb, state[None], [tv], [prompt]

    def raw(self, obs, seed):
        rgb, state, tasks, prompts = self.model_inputs(obs)
        j = self.jax
        # Consume all 64 bits of the sample seed, exactly as the frozen adapter (tower_current_adapter.py:124).
        key = j.random.fold_in(j.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
        return self.predictor.predict(rgb, state, tasks, prompts, key)[0]


def check_track(track, predictor):
    """Refuse a track this model cannot serve as trained (bounds and accepted ids are the track's own)."""
    assert track['action_dt_s'] == .1, 'the model was trained on 10 Hz actions'
    assert track['max_chunk_actions'] >= HORIZON
    assert len(track['action_lower']) == len(track['action_upper']) == 16
    for c in A.CAMERAS:
        assert list(track['cameras'][c]) == [480, 640], f'{c}: training images were 480x640'
    ids = [v['id'] for v in track['variants']]
    assert ids and len(set(ids)) == len(ids), ids
    unknown = sorted(set(ids) - set(predictor.tasks))
    assert not unknown, f'track lists variants the model was not trained on: {unknown}'


def freeze(predictor, policy_id, track_path, track, out, transforms_checked, gpu):
    """Hash every file that defines the inference; refuse to start if a previously frozen manifest differs."""
    files = sorted(p for p in predictor.checkpoint.rglob('*') if p.is_file())
    files += [predictor.run / 'config.json', predictor.run / 'norms_mt.npz', predictor.run / 'pi_normalization.npz',
              predictor.protocol_path, TOKENIZER, MT_PROMPT_PATH, pathlib.Path(__file__).resolve()]
    entries = [dict(path=str(f.relative_to(B)), bytes=f.stat().st_size, sha256=sha(f)) for f in files]
    entries.append(dict(path='inference_setting:camera_transforms', bytes=0,
                        sha256=hashlib.sha256(json.dumps(CAMERA_TRANSFORMS, sort_keys=True).encode()).hexdigest()))
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    sources = [H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', B / 'comparison_pi05.py',
               MT / 'train_mt.py', MT_PROMPT_PATH, pathlib.Path(__file__).resolve()]
    variants = [v['id'] for v in track['variants']]
    manifest = dict(
        kind='pi05-mt', policy_id=policy_id, run=predictor.name, checkpoint_step=predictor.step,
        artifact_identity=identity,
        identity_algorithm='sha256(canonical JSON sorted file manifest; UTF8; sort_keys=True; separators comma/colon)',
        artifacts=entries, sources={str(p): sha(p) for p in sources},
        track_path=str(track_path), track_sha256=sha(track_path), track_id=track.get('id'), track_official=track.get('official'),
        track_variants=variants, bounds=dict(action_lower=track['action_lower'], action_upper=track['action_upper'],
                                             source='track file (track-level, shared by all variants)'),
        plugin=PLUGIN, plugin_version=VERSION, camera_transforms=CAMERA_TRANSFORMS,
        camera_transforms_checked_hdf5_per_task=transforms_checked,
        prompt_rule=mt_prompt.RULE, served_prompts={v['id']: mt_prompt.prompt_for(v['id'], v['instruction']) for v in track['variants']},
        training_prompts=predictor.prompts,
        instruction_check={v['id']: mt_prompt.check_instruction(v['id'], v['instruction']) for v in track['variants']},
        state_mapping='[jp[0], g[0], jp[1], g[1], lift_L=0, lift_B=0] -> clip((s - q01q99 center) / scale, -1, 1)',
        inactive_dims={t: [int(i) for i in np.flatnonzero(~predictor.active[t])] for t in variants},
        observation_keys_read=OBSERVATION_KEYS_READ, done_hold='not offered (Task3-2-specific)', gpu=gpu)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
        assert old['track_sha256'] == manifest['track_sha256'], 'Track changed under the same key: use a new --key'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


class Tap:
    """Wraps one websocket for the frozen handler and records what passes through (no images). Logging failures are
    ignored; nothing here feeds back into the policy."""
    def __init__(self, ws, conn, log):
        self.ws, self.conn, self.log = ws, conn, log

    def note(self, **row):
        try:
            self.log.write(json.dumps(dict(t=round(time.time(), 3), conn=self.conn, **row)) + '\n')
            self.log.flush()
        except Exception:
            pass

    async def send(self, data):
        try:
            r = A.unpack(data)
            if r.get('type') == 'infer_result':
                self.note(type='result', sample_index=r['sample_index'], infer_ms=r['server_timing']['infer_ms'],
                          actions=np.round(r['actions'], 6).tolist())
            elif r.get('type') == 'error':
                self.note(type='error', code=r['error']['code'])
        except Exception:
            pass
        await self.ws.send(data)

    async def close(self, *args, **kwargs):
        await self.ws.close(*args, **kwargs)

    def __aiter__(self):
        return self.messages()

    async def messages(self):
        async for raw in self.ws:
            try:
                r = A.unpack(raw)
                if r.get('type') == 'reset':
                    self.note(type='reset', seed=r.get('seed'), trial_id=r.get('trial_id'), session_id=r.get('session_id'))
                elif r.get('type') == 'infer':
                    o = r['observation']
                    self.note(type='infer', step_index=o['step_index'], sim_time_s=o['sim_time_s'], task_variant=o['task_variant'],
                              instruction=o['instruction'], joint_positions=np.asarray(o['joint_positions'], dtype=float).round(7).tolist(),
                              gripper_widths_m=np.asarray(o['gripper_widths_m'], dtype=float).round(6).tolist(),
                              image_mean_rgb={k: np.asarray(v).reshape(-1, 3).mean(0).round(2).tolist() for k, v in o['images'].items()})
            except Exception:
                pass
            yield raw
        self.note(type='closed')


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True, help='name of the frozen manifest and log next to this script')
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run', default=str(RUN_DEFAULT))
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='best')
    ap.add_argument('--track', type=pathlib.Path, default=H / 'task3-2_track_10hz.json',
                    help='track.json whose variants, bounds and cameras are served (default: official Task3-2 10 Hz; '
                         'a Task1-3 evaluation needs the official Task1-3 10 Hz track.json from the website)')
    args = ap.parse_args()
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', args.policy_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', args.key)
    track_path = args.track.resolve()
    track = json.loads(track_path.read_text())
    predictor = MTPredictor(args.run, args.checkpoint)
    transforms_checked = check_camera_transforms(json.loads(predictor.protocol_path.read_text()))
    owner = gpu_owner_check()
    check_track(track, predictor)
    manifest = freeze(predictor, args.policy_id, track_path, track, HERE / f'{args.key}_manifest.json', transforms_checked,
                      dict(GPU_INFO, owner_check=owner))
    A.PLUGIN, A.VERSION = PLUGIN, VERSION  # this process only (the frozen file is unchanged)
    c = MTCandidate.build(track, manifest, predictor)
    for v in track['variants']:
        r = mt_prompt.check_instruction(v['id'], v['instruction'])
        if not r['matches_official']:
            print('WARNING_INSTRUCTION_DIFFERS_FROM_TRAINING', json.dumps(r), flush=True)
    # Warm up with the kind of input the official endpoint check sends (all-zero images, in-bound joints), every variant.
    for v in track['variants']:
        probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=v['id'],
                     instruction=v['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                     gripper_widths_m=np.full(2, .05, dtype='<f4'),
                     images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
        for i in range(2):
            actions, _ = c.infer(dict(probe, step_index=16 * i, sim_time_s=1.6 * i), A.sample_seed(42, i))
            assert actions.shape == (16, 16) and actions.dtype == np.dtype('<f4') and np.isfinite(actions).all()
    (HERE / 'obslog').mkdir(exist_ok=True)
    log = (HERE / 'obslog' / f'{args.key}.jsonl').open('a')
    counter = itertools.count(1)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    handle = A.handler_factory(c)   # one model, one lock: requests are serialized, episode state is per connection

    async def tapped(ws):
        await handle(Tap(ws, f'{stamp}-{next(counter)}', log))
    from websockets.asyncio.server import serve
    async with serve(tapped, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], manifest['artifact_identity'][:23],
              'variants=' + ','.join(manifest['track_variants']), flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
