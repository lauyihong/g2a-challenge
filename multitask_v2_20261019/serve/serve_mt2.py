"""tower-infer-v1 server for the MT v2 multi-task pi0.5 policy (Task1-3, six variants, 10 Hz) with the multi-arm
gripper-event counters (mt_phase 'events'), the training data's camera orientation and a selectable inference mode
(2026-10-20). Copy-and-extend of deployment/task_mt_20261017/serve_mt.py (that file is not edited).

Model: a comparison_mt/train_mt_v2.py run with --phase-input events (sha 55e88a16, e.g.
pi05mt2_t123_events_s42_stage1_20261019 / ..._stage2_20261019). Everything the model sees is rebuilt exactly as the
trainer built it (train_mt_v2.py MTData.__init__ / batch / evaluate, checked by test_mt2_parity.py):
  * state [18] = the frozen adapter's mapping of the official observation [jp[0], g[0], jp[1], g[1], 0, 0]
    (tower_current_adapter.Candidate.prepare), normalised with the pooled q01/q99 of the run's norms_mt.npz and
    clipped to [-1, 1] in float32 (train_mt_v2.py:814,835);
  * counters [3] = mt_phase.EpisodeHistory of THIS connection: per request history.sync(observation['step_index'])
    commits the commands of the previously returned chunk that the worker executed, then history.features() =
    [since_last_gripper_event/300*2-1, releases_left/4*2-1, releases_back/3*2-1] (mt_phase.py, sha 4e799428), the
    same EventCounters.push arithmetic that produced the training rows (row i = counters after the recorded commands
    0..i-1, train_mt_v2.py:772); after the chunk is bounded, history.returned(chunk) records it. A reset message
    (tapped before the frozen handler sees it) calls history.reset(); step_index 0 or a step_index below the previous
    one also starts a new episode (mt_phase rule). Nothing else (no simulator state, scene, demonstration) is read;
  * model state = concat(clip((s - center) / scale, -1, 1), counters) [21], tokenised with the prompt by
    PaligemmaTokenizer(128) exactly as the trainer (train_mt_v2.py:814-818) and zero-padded to 32 (= 18 + 3 + 11,
    train_mt_v2.py:844);
  * prompt = mt_prompt.prompt_for(task_variant, observation["instruction"]) (served instruction verbatim + layer
    suffix; user decision 2026-10-15), as serve_mt;
  * images: camfix exactly as serve_mt (left_back / right_front rotate_180, wrists identity, checked against the
    training HDF5 root attribute camera_transforms of 3 train episodes per task at start), then the frozen PIL bilinear
    resize to 224; left_back -> base_0_rgb, left_wrist -> left_wrist_0_rgb, back_wrist -> right_wrist_0_rgb;
  * model: Pi0Config(pi05, horizon 16, action_dim 32, max_token_len 128, discrete state), params-only checkpoint
    restored as the trainer (M.restore_params, model.eval()), 10 flow steps (train_mt_v2.py make_sampler);
  * output: un-normalised with the pooled action q01/q99; the dimensions inactive in THAT task's training actions are
    set to that task's training mean (norms_mt.npz active_<task> / action_mean_<task>, train_mt_v2.py:1733-1734); the
    first 16 dims clipped to the track bounds by the frozen adapter (bounded()).
No done-hold: serve_mt.py offers none (its done-hold reasoning: Task1 has 4-6 placements), so none is offered here.

Inference modes (--inference-mode; enters the artifact identity and the plugin version):
  mean8     (default) like serve_v6.py mean8 (pi05_v3_candidate.V3Candidate samples=8, selection='mean'): sample 0
            with key = fold_in(key(seed low32), seed high32) at batch 1, samples 1..7 with fold_in(key, 1) at batch 7
            (inputs repeated), element-wise float32 mean of the 8 un-normalised chunks; the inactive-dimension fill is
            applied AFTER the mean (inactive dims are exactly the task's training mean, as in serve_mt; V3Candidate
            fills before averaging, which can differ there by float32 rounding only);
  sample10  one 10-step sample with that key at batch 1 (serve_mt's sampling).
Both modes use the official sample seed (seed_mode 'sample_seed', tower-seed-stream-v1).

Track (--track): as serve_mt (bounds, cameras, schema, dt and accepted task_variant ids come from the track file;
default the official Task3-2 10 Hz track; test_track_task123_local.json is a LOCAL TEST track only).

Per connection: one candidate copy (shared model, own EpisodeHistory), one frozen-adapter handler (its own asyncio
lock); model calls of all connections are serialised by GPU_LOCK. Listens on 127.0.0.1 only; nothing here opens a
public route. Manifest, obslog: serve/<KEY>_manifest.json, serve/obslog/<KEY>.jsonl next to this file.
The artifact identity is a sha256 over the checkpoint files, run config, norms, pi_normalization, data protocol,
tokenizer, mt_prompt.py, mt_phase.py, openpi models/pi0.py (sampling path), this file and the inference settings
(camera transforms, phase input, inference mode); written once per --key and verified on every start.
GPU (exactly one index in CUDA_VISIBLE_DEVICES, PCI bus order): GPU7 = headroom next to production services (never
touched): XLA_PYTHON_CLIENT_MEM_FRACTION <= 0.30, XLA_PYTHON_CLIENT_PREALLOCATE=false, >= 35 GiB free (and >=
fraction x total + 1 GiB); GPU0-3 only when idle (no compute process, < 1 GiB used); GPU4/5/6 always refused. After JAX
init this process must hold memory on that GPU's UUID only. The launcher (run_serve_mt2.sh) adds the lock.
CPU test mode (tests only): MT2_CPU_TEST=1 forces JAX_PLATFORMS=cpu; MT2Predictor(load_params=False) skips the model.
"""
import os
import re
import sys
import copy
import json
import time
import types
import shutil
import asyncio
import hashlib
import argparse
import itertools
import threading
import importlib.util
import subprocess
import pathlib

sys.dont_write_bytecode = True
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
MT = B / 'comparison_mt'
R = B / 'comparison'
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / 'serve'
RUN_STAGE1 = MT / 'runs/pi05mt2_t123_events_s42_stage1_20261019'
RUN_STAGE2 = MT / 'runs/pi05mt2_t123_events_s42_stage2_20261019'
PLUGIN, VERSION = 'task123-pi05-mt2-events-camfix', '1'
TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
         'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']
CAMERA_TRANSFORMS = {'left_back_camera': 'rotate_180', 'right_front_camera': 'rotate_180',
                     'left_wrist_camera': 'identity', 'back_wrist_camera': 'identity'}
Q_KEYS = ['state_center', 'state_scale', 'action_center', 'action_scale']
HORIZON, DIMS, MAX_TOKENS, MODEL_STATE = 16, 18, 128, 32            # train_mt_v2.py:297
TRAINER_SHA = '55e88a16e6126e9741591da453956886be93e0c9c82da8e12cb56b208a72c8f4'
PHASE_SHA = '4e799428e964a618962b0bcbff6066f3208de8f556fcaabf4e555757c2cf40ad'
TOKENIZER_SRC = MT / 'openpi-cache/big_vision/paligemma_tokenizer.model'
TOKENIZER = HERE / 'openpi-cache/big_vision/paligemma_tokenizer.model'
TOKENIZER_SHA = '8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'
PI0_PY = R / 'vendor/openpi/src/openpi/models/pi0.py'
MODES = {
    'mean8': dict(num_steps=10, samples=8, seed_mode='sample_seed',
                  noise='sample 0: key = fold_in(key(seed low32), seed high32), batch 1; samples 1-7: fold_in(key, 1), '
                        'batch 7 (inputs repeated); element-wise float32 mean of the 8 un-normalised chunks, then the '
                        'inactive-dimension fill'),
    'sample10': dict(num_steps=10, samples=1, seed_mode='sample_seed',
                     noise='one sample: key = fold_in(key(seed low32), seed high32), batch 1'),
}
DEFAULT_MODE = 'mean8'
# Input audit (AGENTS.md 2026-10-17 item 3): every observation field this server reads, and what for.
OBSERVATION_KEYS_READ = {
    'schema': 'validated (frozen adapter)',
    'task_variant': 'validated against the track and the trained tasks; selects layer suffix and inactive-dim mask',
    'instruction': 'prompt, verbatim + layer suffix',
    'step_index': 'validated (frozen adapter); mt_phase.EpisodeHistory.sync(step_index): commits the first '
                  '(step_index - previous step_index) commands of the chunk this connection returned last, i.e. the '
                  'commands the worker executed (counter input); 0 or a smaller value starts a new episode',
    'sim_time_s': 'validated only',
    'joint_positions': 'state', 'gripper_widths_m': 'state',
    'images.left_back_camera': 'model input (rotate_180, resize 224)',
    'images.left_wrist_camera': 'model input (resize 224)',
    'images.back_wrist_camera': 'model input (resize 224)',
    'images.right_front_camera': 'shape-validated only'}
OWN_HISTORY_READ = ('this connection\'s own returned (bounded) chunks since its last reset, committed by step_index: '
                    'gripper command dims 7 (left) and 15 (back) only (mt_phase GRIP_DIMS)')
CPU_TEST = os.environ.get('MT2_CPU_TEST') == '1'

# Environment (before JAX starts): the trainer's XLA flags and device order (train_mt_v2.py FORCED_ENV).
os.environ.update({'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'XLA_FLAGS': '--xla_gpu_enable_triton_gemm=false',
                   'HF_HUB_OFFLINE': '1', 'WANDB_MODE': 'disabled', 'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1',
                   'TOWER_DEADLINE': '2099-01-01T00:00:00+00:00', 'OPENPI_DATA_HOME': str(HERE / 'openpi-cache')})
if CPU_TEST:
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.25')
# No persistent XLA compilation cache (train_mt_v2.py top: cached XLA:CPU executables were wrong with jax 0.5.3).
os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)


def sha(path):
    with pathlib.Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def nvidia_smi(*query):
    out = subprocess.run(['nvidia-smi', *query, '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True)
    return [tuple(x.strip() for x in line.split(',')) for line in out.stdout.splitlines() if line.strip()]


SHARED_GPUS, IDLE_GPUS = ('7',), ('0', '1', '2', '3')
SHARED_MAX_FRACTION, SHARED_MIN_FREE_MIB = 0.30, 35840


def gpu_guard():
    """One visible GPU index; GPU7 only as capped headroom, GPU0-3 only idle; everything else refused."""
    index = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not re.fullmatch(r'\d', index):
        raise SystemExit('serve_mt2.py: expose exactly one GPU by its nvidia-smi index (CUDA_VISIBLE_DEVICES=<n>)')
    if index not in SHARED_GPUS + IDLE_GPUS:
        raise SystemExit(f'serve_mt2.py: GPU{index} is not allowed (GPU4/5/6 host other work)')
    info = {r[0]: r for r in nvidia_smi('--query-gpu=index,uuid,memory.used,memory.free,memory.total,name')}
    if index not in info:
        raise SystemExit(f'serve_mt2.py: no GPU {index}')
    _, uuid, used, free, total, name = info[index]
    used, free, total = int(used), int(free), int(total)
    busy = [r for r in nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory') if r[0] == uuid]
    frac = float(os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'])
    if index in SHARED_GPUS:
        if frac > SHARED_MAX_FRACTION or os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') != 'false':
            raise SystemExit(f'serve_mt2.py: GPU{index} needs XLA_PYTHON_CLIENT_MEM_FRACTION <= {SHARED_MAX_FRACTION} '
                             f'(got {frac}) and XLA_PYTHON_CLIENT_PREALLOCATE=false')
        need = max(SHARED_MIN_FREE_MIB, int(frac * total) + 1024)
        if free < need:
            raise SystemExit(f'serve_mt2.py: GPU{index} has {free} MiB free, needs {need}; refusing to start')
    elif busy or used >= 1024:
        raise SystemExit(f'serve_mt2.py: GPU{index} is in use ({used} MiB, processes {busy}); refusing to start')
    return {'index': index, 'uuid': uuid, 'name': name, 'memory_used_mib_at_start': used, 'memory_free_mib_at_start': free,
            'memory_total_mib': total, 'mem_fraction': frac, 'shared': index in SHARED_GPUS,
            'other_processes_at_start': [list(r[1:]) for r in busy]}


def gpu_owner_check(gpu, timeout=60):
    """After JAX created its client: this PID holds memory on the guarded GPU's UUID only; on an idle-only GPU no
    other PID is there (on the shared GPU7 the production processes are recorded, never touched)."""
    pid, mine, others = str(os.getpid()), set(), []
    end = time.monotonic() + timeout
    while True:
        apps = nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory')
        mine = {r[0] for r in apps if r[1] == pid}
        others = [list(r[1:]) for r in apps if r[0] == gpu['uuid'] and r[1] != pid]
        if mine or time.monotonic() > end:
            break
        time.sleep(2)
    if mine != {gpu['uuid']} or (others and not gpu['shared']):
        raise SystemExit(f'GPU check failed after JAX init: this process on {sorted(mine)} (want only GPU{gpu["index"]} '
                         f'{gpu["uuid"]}), other processes there: {others}')
    return {'pid': int(pid), 'gpu_uuids_of_this_process': sorted(mine), 'other_processes_on_gpu': others}


# The tokenizer is read from a sha-checked copy next to this script, so openpi never touches comparison*/ caches.
if not TOKENIZER.exists():
    TOKENIZER.parent.mkdir(parents=True, exist_ok=True)
    _tmp = TOKENIZER.with_name(f'.tokenizer.{os.getpid()}.tmp')     # per process: concurrent first starts are safe
    shutil.copyfile(TOKENIZER_SRC, _tmp)
    os.replace(_tmp, TOKENIZER)
assert sha(TOKENIZER) == TOKENIZER_SHA, 'tokenizer differs from training'

# numpydantic (imported by openpi) rewrites a type stub inside the shared venv on import; same no-op stand-in as
# serve_mt.py / train_mt_v2.py so this process writes nothing there (no runtime effect).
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


def load_module(name, path):
    """Shared training modules are loaded by path (never a same-named module elsewhere on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MT_PROMPT_PATH, MT_PHASE_PATH = MT / 'mt_prompt.py', MT / 'mt_phase.py'
mt_prompt = load_module('mt_prompt', MT_PROMPT_PATH)
mt_phase = load_module('mt_phase', MT_PHASE_PATH)
assert sha(MT_PHASE_PATH) == PHASE_SHA, 'mt_phase.py differs from the reviewed version 4e799428'
STATE_DIMS = DIMS + mt_phase.FEATURES                         # 21 values tokenised and placed in the model state
STATE_PAD = MODEL_STATE - STATE_DIMS                          # 11 zeros
GPU_LOCK = threading.Lock()   # one model, many connections: model calls are serialised


def oriented(images):
    """Delivered official arrays -> training orientation (serve_mt.py / serve_v4.py). rotate_180 keeps [H, W, 3]."""
    out = dict(images)
    for cam, t in CAMERA_TRANSFORMS.items():
        assert t in ('identity', 'rotate_180'), t
        if t == 'rotate_180' and cam in out:
            out[cam] = np.ascontiguousarray(np.asarray(out[cam])[::-1, ::-1])
    return out


def check_camera_transforms(protocol, per_task=3):
    """The transforms applied here must equal what the training episodes of every task record (train split only)."""
    import h5py
    seen = {}
    for t in TASKS:
        split = protocol['tasks'][t]['split']
        for e in split['train'][:per_task]:
            assert e not in split['test'] and e not in split['validation']
            with h5py.File(B / 'data/data' / t / f'{e}.hdf5', 'r') as f:
                v = f.attrs['camera_transforms']
                recorded = json.loads(v if isinstance(v, str) else v.decode())
            assert {f'{k}_camera': x for k, x in recorded.items()} == CAMERA_TRANSFORMS, (t, e, recorded)
            seen[t] = seen.get(t, 0) + 1
    return seen


class MT2Predictor:
    """The run's own inference: train_mt_v2.py MTData (inputs incl. counters), restore (model), evaluate (outputs)."""

    def __init__(self, run=RUN_STAGE1, checkpoint='final', load_params=True):
        assert checkpoint in ('best', 'final')
        self.run = pathlib.Path(run).resolve()
        assert self.run.parent == MT / 'runs', self.run
        self.name = self.run.name
        self.config = json.loads((self.run / 'config.json').read_text())
        self.complete = json.loads((self.run / 'complete.json').read_text())
        c = self.complete
        assert c['ok'] and c.get('schedule_completed') and not c.get('stopped_early'), 'run did not complete'
        assert c['steps'] == self.config['steps'], (c['steps'], self.config['steps'])
        self.checkpoint_kind = checkpoint
        self.step = json.loads((self.run / f'{checkpoint}_metrics.json').read_text())['step']
        assert str(self.step) in [str(x) for x in c.get('checkpoints', [self.step])], (self.step, c.get('checkpoints'))
        if checkpoint == 'final':
            assert self.step == c['steps'], (self.step, c['steps'])
        self.checkpoint = self.run / 'checkpoints' / str(self.step) / 'params'
        assert self.checkpoint.is_dir(), self.checkpoint
        # Counter input: the run must have been trained with exactly this mt_phase.
        assert self.config['phase_input'] == 'events', self.config.get('phase_input')
        mt_phase.check_constants(self.config['phase_constants'])
        assert sha(MT_PHASE_PATH) == self.config['phase_module_sha256'] == self.config['code_sha256']['mt_phase.py']
        assert self.config['code_sha256']['train_mt_v2.py'] == TRAINER_SHA, 'run not trained by train_mt_v2.py 55e88a16'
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
        assert max(self.config['max_tokens'].values()) < MAX_TOKENS
        self.tok = tokenizer.PaligemmaTokenizer(max_len=MAX_TOKENS)
        mesh = sharding.make_mesh(1)
        self.ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        self.graph = self.params = self.sample = None
        if load_params:
            assert jax.device_count() == 1, 'Expose one GPU only'
            mc = pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON, action_dim=32, max_token_len=MAX_TOKENS,
                                      discrete_state_input=True, paligemma_variant='gemma_2b',
                                      action_expert_variant='gemma_300m')
            model = mc.load(M.restore_params(self.checkpoint), remove_extra_params=False)
            model.eval()
            self.graph, self.params = nnx.split(model)
            jax.block_until_ready(self.params)
            assert sum(x.size for x in jax.tree.leaves(self.params)) == self.config['params']
            graph = self.graph

            @jax.jit
            def sample(params, rng, observation):          # train_mt_v2.py make_sampler
                model = nnx.merge(graph, params)
                model.eval()
                return model.sample_actions(rng, observation, num_steps=10)
            self.sample = sample
            print('MT2_CHECKPOINT_RESTORED', json.dumps({'run': self.name, 'step': self.step, 'tasks': self.tasks}), flush=True)

    def observation(self, images, state, features, prompts):
        """images uint8 [B,3,224,224,3] in CAMERAS order, state float32 [B,18], counters float32 [B,3], one prompt per
        row -> the model Observation of train_mt_v2.py MTData.batch (state [B,32] = 18 + 3 + 11 zeros)."""
        images, state, features = np.asarray(images), np.asarray(state), np.asarray(features)
        n = len(state)
        if state.shape != (n, DIMS) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError('Expected finite float32 [B,18] state')
        if features.shape != (n, mt_phase.FEATURES) or features.dtype != np.float32 or not (np.abs(features) <= 1).all():
            raise ValueError('Expected float32 [B,3] counters in [-1, 1]')
        if images.shape != (n, 3, 224, 224, 3) or images.dtype != np.uint8 or len(prompts) != n:
            raise ValueError('Expected RGB uint8 [B,3,224,224,3] and one prompt per row')
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        st = np.concatenate([st, features], axis=1)
        tokens, masks = zip(*(self.tok.tokenize(p, s) for p, s in zip(prompts, st)))
        tokens, masks = np.array(tokens, dtype=np.int32), np.array(masks, dtype=bool)
        if masks.sum(1).max() >= MAX_TOKENS:      # training asserted this impossible; never truncate the state
            raise ValueError('invalid_instruction')
        return M.Observation.from_dict({
            'image': {k: images[:, c] for c, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(n, bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, STATE_PAD))),
            'tokenized_prompt': tokens, 'tokenized_prompt_mask': masks})

    def unmasked(self, images, state, features, prompts, key):
        """Raw-unit float32 [B,16,18] before the per-task inactive-dimension fill."""
        out = np.asarray(self.sample(self.params, key, jax.device_put(self.observation(images, state, features, prompts), self.ds)))
        return out[:, :, :DIMS] * self.q['action_scale'] + self.q['action_center']

    def filled(self, raw, tasks):
        """Inactive dims of each row's task = that task's train mean (train_mt_v2.py:1734)."""
        raw = np.array(raw, dtype=np.float32, copy=True)
        for b, t in enumerate(tasks):
            raw[b][:, ~self.active[t]] = self.fill[t][~self.active[t]]
        if raw.shape != (len(tasks), HORIZON, DIMS) or not np.isfinite(raw).all():
            raise ValueError('invalid_model_output')
        return raw

    def predict(self, images, state, features, tasks, prompts, key):
        """key: a jax PRNG key. One sample per row: raw-unit float32 [B,16,18] with the inactive-dimension fill."""
        return self.filled(self.unmasked(images, state, features, prompts, key), tasks)


def mode_chunk(predictor, mode, rgb, state, features, tasks, prompts, key):
    """One request [1,...] -> raw-unit float32 [16,18] in the inference mode (one GPU_LOCK hold per request)."""
    spec = MODES[mode]
    with GPU_LOCK:
        first = predictor.unmasked(rgb, state, features, prompts, key)
        if spec['samples'] == 1:
            return predictor.filled(first, tasks)[0].astype('<f4')
        n = spec['samples'] - 1
        more = predictor.unmasked(np.repeat(rgb, n, 0), np.repeat(state, n, 0), np.repeat(features, n, 0), prompts * n,
                                  jax.random.fold_in(key, 1))
    mean = np.concatenate([first, more]).mean(0).astype('<f4')
    return predictor.filled(mean[None], tasks)[0].astype('<f4')


class MT2Candidate(A.Candidate):
    """The frozen adapter's candidate (prepare / bounded / metadata inherited unchanged) with the MT v2 model, the
    per-connection counters and the inference mode. Use shared.connection() once per websocket connection."""

    @classmethod
    def build(cls, track, manifest, predictor, mode=DEFAULT_MODE):
        check_track(track, predictor)
        assert mode in MODES, mode
        c = cls.__new__(cls)  # skip A.Candidate.__init__: it accepts the Task3-2 track only and loads a frozen model
        c.kind, c.track, c.manifest = 'pi05', track, manifest
        c.lo, c.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        c.predictor, c.jax, c.norm, c.mode = predictor, jax, None, mode
        c.history, c.trial, c.stats, c.last_features = None, None, None, None
        return c

    def connection(self):
        """A copy that shares the model but owns this connection's episode state."""
        c = copy.copy(self)
        c.history = mt_phase.EpisodeHistory()
        c.trial, c.last_features = None, None
        c.stats = dict(requests=0, resets=0)
        return c

    def on_reset(self, trial_id):
        self.history.reset()
        self.trial = trial_id
        self.stats['resets'] += 1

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

    def model_request(self, obs):
        """model_inputs + this connection's counters after committing the executed commands (sync before features)."""
        rgb, state, tasks, prompts = self.model_inputs(obs)
        self.history.sync(obs['step_index'])
        features = self.history.features()[None]
        self.last_features = features[0].tolist()      # passive logging only
        return rgb, state, features, tasks, prompts

    def raw(self, obs, seed):
        rgb, state, features, tasks, prompts = self.model_request(obs)
        self.stats['requests'] += 1
        j = self.jax
        # Consume all 64 bits of the sample seed, exactly as the frozen adapter (tower_current_adapter.py:124).
        key = j.random.fold_in(j.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
        return mode_chunk(self.predictor, self.mode, rgb, state, features, tasks, prompts, key)

    def infer(self, obs, seed):
        actions, metadata = self.bounded(self.raw(obs, seed))
        self.history.returned(actions)                 # what the worker will execute (after clipping)
        return actions, metadata

    def metadata(self):
        md = super().metadata()
        md['policy_metadata'] = dict(md['policy_metadata'], method='pi05-mt2', inference_mode=self.mode,
                                     phase_input='events', phase_features=list(mt_phase.FEATURE_NAMES),
                                     done_hold='not offered')
        md['config_metadata'] = dict(md['config_metadata'],
                                     seed_mapping='jax fold_in(key(low32), high32); ' + MODES[self.mode]['noise'])
        return md

    def summary(self):
        h = self.history
        return dict(trial_id=self.trial, history_anomalies=h.anomalies, executed=h.executed, **self.stats,
                    counters=h.counter.raw())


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


def mode_digest(mode):
    spec = dict(MODES[mode], mode=mode)
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def plugin_version(mode):
    return f'{VERSION}-{mode}'


def artifact_entries(predictor, mode):
    files = sorted(p for p in predictor.checkpoint.rglob('*') if p.is_file())
    files += [predictor.run / 'config.json', predictor.run / 'norms_mt.npz', predictor.run / 'pi_normalization.npz',
              predictor.protocol_path, TOKENIZER, MT_PROMPT_PATH, MT_PHASE_PATH, PI0_PY, pathlib.Path(__file__).resolve()]
    entries = [dict(path=str(f.relative_to(B)), bytes=f.stat().st_size, sha256=sha(f)) for f in files]
    settings = {'camera_transforms': CAMERA_TRANSFORMS,
                'phase_input': dict(phase_input='events', phase_constants=mt_phase.constants(), module_sha256=PHASE_SHA),
                'done_hold': 'not offered'}
    for k, v in settings.items():
        entries.append(dict(path=f'inference_setting:{k}', bytes=0,
                            sha256=hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()))
    entries.append(dict(path='inference_setting:inference_mode', bytes=0, sha256=mode_digest(mode)))
    return entries


def freeze(predictor, policy_id, track_path, track, out, transforms_checked, gpu, mode):
    """Hash every file that defines the inference; refuse to start if a previously frozen manifest differs."""
    entries = artifact_entries(predictor, mode)
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    sources = [H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', B / 'comparison_pi05.py',
               MT / 'train_mt_v2.py', MT_PROMPT_PATH, MT_PHASE_PATH, PI0_PY, pathlib.Path(__file__).resolve()]
    variants = [v['id'] for v in track['variants']]
    manifest = dict(
        kind='pi05-mt2', policy_id=policy_id, run=predictor.name, checkpoint=predictor.checkpoint_kind,
        checkpoint_step=predictor.step, artifact_identity=identity,
        identity_algorithm='sha256(canonical JSON sorted file manifest; UTF8; sort_keys=True; separators comma/colon)',
        artifacts=entries, sources={str(p): sha(p) for p in sources},
        track_path=str(track_path), track_sha256=sha(track_path), track_id=track.get('id'), track_official=track.get('official'),
        track_variants=variants, bounds=dict(action_lower=track['action_lower'], action_upper=track['action_upper'],
                                             source='track file (track-level, shared by all variants)'),
        plugin=PLUGIN, plugin_version=plugin_version(mode), inference_mode=mode, inference_mode_spec=MODES[mode],
        seed_mode=MODES[mode]['seed_mode'], camera_transforms=CAMERA_TRANSFORMS,
        camera_transforms_checked_hdf5_per_task=transforms_checked,
        phase_input='events', phase_constants=predictor.config['phase_constants'], phase_module_sha256=PHASE_SHA,
        state_layout=f'model state [32] = clip((s - q01q99 center) / scale, -1, 1) [18] + mt_phase counters [3] + 0 x {STATE_PAD}',
        prompt_rule=mt_prompt.RULE, served_prompts={v['id']: mt_prompt.prompt_for(v['id'], v['instruction']) for v in track['variants']},
        training_prompts=predictor.prompts,
        instruction_check={v['id']: mt_prompt.check_instruction(v['id'], v['instruction']) for v in track['variants']},
        state_mapping='[jp[0], g[0], jp[1], g[1], lift_L=0, lift_B=0] -> clip((s - q01q99 center) / scale, -1, 1)',
        inactive_dims={t: [int(i) for i in np.flatnonzero(~predictor.active[t])] for t in variants},
        observation_keys_read=OBSERVATION_KEYS_READ, own_history_read=OWN_HISTORY_READ,
        done_hold='not offered (serve_mt.py offers none)', gpu=gpu)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
        assert old['track_sha256'] == manifest['track_sha256'], 'Track changed under the same key: use a new --key'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


class Tap:
    """Wraps one websocket for the frozen handler: tells the connection's candidate about resets (before the handler
    sees the message) and records what passes through (no images). Logging failures are ignored; nothing here feeds
    back into the policy."""
    def __init__(self, ws, conn, log, candidate):
        self.ws, self.conn, self.log, self.candidate = ws, conn, log, candidate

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
                          phase_features=self.candidate.last_features, executed=self.candidate.history.executed,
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
                    self.candidate.on_reset(r.get('trial_id'))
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
        try:
            summary = self.candidate.summary()
        except Exception:
            summary = {}
        self.note(type='closed', **summary)


def connection_handler(shared, log, stamp):
    """Websocket handler: one candidate copy, one Tap and one frozen-adapter handler per connection."""
    counter = itertools.count(1)

    async def handle(ws):
        c = shared.connection()
        await A.handler_factory(c)(Tap(ws, f'{stamp}-{next(counter)}', log, c))
    return handle


def warm_up(shared, track):
    """Every variant, a fresh connection, two requests (16 executed steps between them): compiles batch 1 (and 7)."""
    for v in track['variants']:
        probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=v['id'],
                     instruction=v['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                     gripper_widths_m=np.full(2, .05, dtype='<f4'),
                     images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
        c = shared.connection()
        c.on_reset(f'warm-{v["id"]}')
        for i in range(2):
            actions, _ = c.infer(dict(probe, step_index=16 * i, sim_time_s=1.6 * i), A.sample_seed(42, i))
            assert actions.shape == (16, 16) and actions.dtype == np.dtype('<f4') and np.isfinite(actions).all()
        assert c.history.anomalies == 0 and c.history.executed == 16


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True, help='name of the frozen manifest and obslog in serve/')
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run', required=True, help='a comparison_mt/runs/<name> trained by train_mt_v2.py --phase-input events')
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    ap.add_argument('--inference-mode', choices=list(MODES), default=DEFAULT_MODE)
    ap.add_argument('--track', type=pathlib.Path, default=H / 'task3-2_track_10hz.json',
                    help='track.json whose variants, bounds and cameras are served (default: official Task3-2 10 Hz)')
    args = ap.parse_args()
    assert not CPU_TEST, 'MT2_CPU_TEST is for tests only'
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', args.policy_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', args.key)
    run = pathlib.Path(args.run)
    run = run if run.is_absolute() else MT / 'runs' / run
    gpu = gpu_guard()
    track_path = args.track.resolve()
    track = json.loads(track_path.read_text())
    OUT.mkdir(exist_ok=True)
    predictor = MT2Predictor(run, args.checkpoint)
    transforms_checked = check_camera_transforms(json.loads(predictor.protocol_path.read_text()))
    owner = gpu_owner_check(gpu)
    check_track(track, predictor)
    manifest = freeze(predictor, args.policy_id, track_path, track, OUT / f'{args.key}_manifest.json', transforms_checked,
                      dict(gpu, owner_check=owner), args.inference_mode)
    A.PLUGIN, A.VERSION = PLUGIN, plugin_version(args.inference_mode)   # this process only (the frozen file is unchanged)
    shared = MT2Candidate.build(track, manifest, predictor, args.inference_mode)
    for v in track['variants']:
        r = mt_prompt.check_instruction(v['id'], v['instruction'])
        if not r['matches_official']:
            print('WARNING_INSTRUCTION_DIFFERS_FROM_TRAINING', json.dumps(r), flush=True)
    warm_up(shared, track)
    (OUT / 'obslog').mkdir(exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    handle = connection_handler(shared, log, time.strftime('%Y%m%dT%H%M%S', time.gmtime()))
    from websockets.asyncio.server import serve
    async with serve(handle, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], args.inference_mode, manifest['artifact_identity'][:23],
              'run=' + predictor.name, 'step=' + str(predictor.step), 'variants=' + ','.join(manifest['track_variants']),
              flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
