"""tower-infer-v1 server for the MolmoAct2 version of E1 (Task3-2, 10 Hz; only the back arm moves), 2026-10-20.

Runs in the MolmoAct2 venv (Python 3.12, lerobot 0.6.1, torch 2.11 cu128):
    /nvme4/tower-challenge-training/molmoact2_20261020/venv/bin/python serve_molmo.py --key K --checkpoint DIR \
        --policy-id ID --port P --gpu 4 [--inference-mode mean8|sample] [--serve-dtype bf16|fp32-amp|fp32] [--done-hold 100]
Listens on 127.0.0.1 only. Request handling is the same as serve_v4 / serve_v6 (deployment/task32_v4_20261016/serve_v4.py,
evaluation/precision_20261019/e5/serve_v6.py); only the predictor differs.

Reused unchanged, imported by file path (sys.path is restored right after, so nothing else resolves from B):
  closed_loop_20261012/tower_current_adapter.py  observation validation (Candidate.prepare), action bounding (Candidate.bounded:
                                                 clip to the published track bounds), greeting base (Candidate.metadata),
                                                 request handling and seed stream (handler_factory, sample_seed)
  closed_loop_20261012/official/tower_protocol.py
  pi05_v3_phase.py                               EpisodeHistory / EventCounter (the two gripper-event counters)
Re-implemented here, because serve_v4.py and pi05_v3_policy.py import JAX, which this venv does not have. The code follows
those files line by line; their sha256 are recorded in the manifest 'sources'. tests/test_serve_molmo_logic.py checks the
counters, done-hold and bounding against the original pi05_v3_candidate.V3Candidate:
  camfix   serve_v4.CAMERA_TRANSFORMS / oriented(): left_back and right_front are rotated by 180 degrees before anything else
           uses the images. The transforms are checked against the HDF5 root attribute of every train episode at start.
  Tap      serve_v4.Tap: per-connection reset notification and a passive obslog. It keeps low-dimensional fields, counters
           and returned actions, no images, and is never fed back to the policy.
  counters and done-hold  pi05_v3_candidate.V3Candidate connection/on_reset/holding/raw/infer:
           - per connection, EpisodeHistory('events') is synced by step_index before predicting and given the returned
             actions after;
           - --done-hold N: after two releases and N executed steps without a gripper event, return the last executed
             command held, without calling the model.
Model path (MolmoAct2Policy, lerobot 0.6.1):
  inputs   - observation.images.<cam> for each visual feature of the checkpoint. E1 uses left_back, left_wrist and back_wrist;
             right_front is validated and rotated but unused.
           - Each image: uint8 HxWx3 -> float32 CHW / 255 (torchvision ToTensor, which is what LeRobotDataset gives the
             policy). It is resized with PIL bilinear only if the checkpoint's image shape differs from the delivered 480x640.
           - observation.state = [back J1-7 (joint_positions[1]), back gripper (gripper_widths_m[1]), since/300*2-1,
             releases-1], 10 dims.
           - task = the official observation.instruction.
           The checkpoint's own saved preprocessor (normalizer, clamp, prompt/tokenizer packing) and postprocessor
           (clamp, unnormalize) are used unchanged.
  output   [16, 8] back-arm absolute commands (J1-7 rad, gripper m) mapped to the 16-dim wire action:
           - [left J1-7, left gripper] = the constant training command leader/qpos[0:8]. It is exactly constant over every
             frame of the 40 train episodes, which is asserted at start;
           - [back J1-7, back gripper] = model output;
           - then clipped to the published track bounds by the frozen adapter.
  --inference-mode
           mean8 (default; the mode E5 adopted for all candidates): element-wise mean of 8 flow samples drawn in one
                 batched call. Noise is torch.randn((8, 16, 32)) from torch.Generator(device).manual_seed(sample_seed),
                 using all 64 bits of the official per-request sample seed. The mean is taken after the postprocessor
                 (clamp + unnormalize) of each sample, as E1's mean8 averages its 8 unnormalized samples.
           sample: one flow sample; noise torch.randn((1, 16, 32)) from the same generator seeding.
  --serve-dtype
           bf16 (default): weights bf16, lerobot's own bf16 autocast inside predict_action_chunk (the path the env check
                 measured);
           fp32-amp: fp32 weights with a bf16 autocast around the call (cache_enabled=False because of CUDA graphs), the
                 same numerics as the training forward;
           fp32: no autocast.
Artifact identity: sha256 over the canonical JSON of {path, bytes, sha256} entries for
  - every checkpoint file;
  - the base MolmoAct2 snapshot and FAST tokenizer files the checkpoint loads;
  - the installed lerobot policy/processor code and the venv lock file;
  - the frozen adapter/protocol/counter code and this server;
  - inference_setting entries (inference mode, serve dtype, done-hold, camera transforms, left-arm constants, image path,
    model settings, runtime versions).
The manifest is written once to serve/manifests/<key>_manifest.json. A later start under the same key whose identity or
policy_id differs is refused.
--dryrun (base allenai/MolmoAct2 weights; no trained checkpoint yet):
  - builds the policy from the base snapshot with the train-split q01/q99 stats in logs/counter_norm_check.json and identity
    stats (q01=-1, q99=1) for the two counters;
  - the identity is computed and reported but never frozen, and policy_id must start with 'dryrun-';
  - for interface tests only, never an evaluation.
The server reads only the official observation fields and this connection's own returned commands.
"""
import sys
sys.dont_write_bytecode = True   # never drop __pycache__ next to the frozen files under B
import os
import re
import copy
import json
import time
import asyncio
import hashlib
import argparse
import itertools
import pathlib
import threading
import contextlib
import concurrent.futures
import importlib.util
import importlib.metadata as md

B = pathlib.Path('/nvme4/tower-challenge-training')
W = B / 'molmoact2_20261020'
H = B / 'closed_loop_20261012'
R = B / 'comparison'
V4 = B / 'deployment/task32_v4_20261016'
DATA = B / 'data/data/task3-2_vertical_stacking_2'
HERE = pathlib.Path(__file__).resolve().parent
OUT = W / 'serve'
CK = W / 'hf_home/hub/models--allenai--MolmoAct2/snapshots/e432d85f6e039edca44afb93c262f3084ab72a9c'
TK = W / 'hf_home/hub/models--allenai--MolmoAct2-FAST-Tokenizer/snapshots/d45593b4c863d0bc1ca064f8b352fa16b75c38e8'
DRYRUN_STATS = W / 'logs/counter_norm_check.json'

PLUGIN, VERSION = 'task32-molmoact2-e1-camfix', '1'
# GPU rules of 2026-10-20: GPU0-3 MT v2 training, GPU5 reserved for F1, GPU6 production endpoint. GPU4 (this experiment)
# and GPU7 (evaluation servers) only.
FORBIDDEN_GPUS = {0, 1, 2, 3, 5, 6}

import numpy as np          # noqa: E402  pre-imported (as are msgpack and PIL) so the frozen modules below never resolve
import msgpack              # noqa: E402,F401  a third-party name from B while B is briefly on sys.path
from PIL import Image       # noqa: E402


def _import_frozen():
    """Import the frozen adapter (unchanged on disk), its protocol module and the counter module by file path.
    tower_current_adapter.py puts B and closed_loop_20261012/official on sys.path when imported; sys.path is restored
    right after, so this process never resolves anything else from B."""
    saved = list(sys.path)
    try:
        sys.path.insert(0, str(H))
        import tower_current_adapter as adapter
        import pi05_v3_phase as phase
    finally:
        sys.path[:] = saved
    for mod, path in ((adapter, H / 'tower_current_adapter.py'), (phase, B / 'pi05_v3_phase.py'),
                      (sys.modules['tower_protocol'], H / 'official/tower_protocol.py')):
        assert pathlib.Path(mod.__file__).resolve() == path.resolve(), (mod.__name__, mod.__file__)
    return adapter, phase


A, P = _import_frozen()

# From the training HDF5 root attribute camera_transforms (identical in every Task3-2 episode; checked at start).
# Copied from serve_v4.py (CAMERA_TRANSFORMS, oriented).
CAMERA_TRANSFORMS = {'left_back_camera': 'rotate_180', 'right_front_camera': 'rotate_180',
                     'left_wrist_camera': 'identity', 'back_wrist_camera': 'identity'}


def oriented(images):
    """Delivered official arrays -> training orientation. rotate_180 keeps [H, W, 3]; identity returns the array as is."""
    out = dict(images)
    for cam, t in CAMERA_TRANSFORMS.items():
        assert t in ('identity', 'rotate_180'), t
        if t == 'rotate_180' and cam in out:
            out[cam] = np.ascontiguousarray(np.asarray(out[cam])[::-1, ::-1])
    return out


MODES = {
    'mean8': dict(samples=8, reduce='mean of the 8 postprocessed (clamped, unnormalized) samples',
                  noise='torch.randn((8, 16, 32), generator=torch.Generator(device).manual_seed(sample_seed)) in one batched '
                        'predict_action_chunk call; all 64 bits of the official sample seed',
                  seed_mode='sample_seed'),
    'sample': dict(samples=1, reduce='none',
                   noise='torch.randn((1, 16, 32), generator=torch.Generator(device).manual_seed(sample_seed)); all 64 bits '
                         'of the official sample seed',
                   seed_mode='sample_seed'),
}
SERVE_DTYPES = {
    'bf16': dict(model_dtype='bfloat16', outer_autocast=None,
                 note='weights cast to bf16 at load; lerobot predict_action_chunk runs under its own bf16 autocast'),
    'fp32-amp': dict(model_dtype='float32', outer_autocast='bfloat16',
                     note='fp32 weights; torch.autocast(cuda, bfloat16, cache_enabled=False) around predict_action_chunk '
                          '(the training forward numerics)'),
    'fp32': dict(model_dtype='float32', outer_autocast=None, note='fp32 weights, no autocast'),
}
STATE_LAYOUT = ['back_j1', 'back_j2', 'back_j3', 'back_j4', 'back_j5', 'back_j6', 'back_j7', 'back_gripper_m',
                'since_last_gripper_event/300*2-1', 'releases-1']
IMAGE_PATH = dict(order='validate (frozen adapter) -> camfix -> per checkpoint visual feature',
                  resize='PIL bilinear to the checkpoint feature HxW only if it differs from the delivered 480x640',
                  to_tensor='torch.from_numpy(uint8 HxWx3).permute(2,0,1).float().div(255) (torchvision ToTensor)',
                  camera_key='observation.images.<name> -> official <name> (+ "_camera" if missing)')
INPUT_AUDIT = dict(
    read_by_server=['schema', 'task_variant', 'instruction', 'step_index', 'sim_time_s', 'joint_positions', 'gripper_widths_m',
                    'images'],
    fed_to_model=['images.left_back_camera (rotated 180)', 'images.left_wrist_camera', 'images.back_wrist_camera',
                  'joint_positions[1] (back arm)', 'gripper_widths_m[1] (back gripper)', 'instruction',
                  'counters from this connection\'s own executed commands (step_index)'],
    validated_only=['schema', 'task_variant', 'sim_time_s', 'joint_positions[0]', 'gripper_widths_m[0]',
                    'images.right_front_camera'],
    never_read=['simulator state', 'demonstration files at inference (train split only at start: camera attrs, '
                'left-arm constant)', 'scene identity'])
GPU_LOCK = threading.Lock()   # one model, many connections: inference is serialized as in pi05_v3_candidate


def mode_spec_digest(mode):
    return hashlib.sha256(json.dumps(dict(MODES[mode], mode=mode), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def plugin_version(mode, serve_dtype, done_hold, dryrun):
    return f'{VERSION}-{mode}-{serve_dtype}' + (f'-hold{done_hold}' if done_hold else '') + ('-dryrun' if dryrun else '')


def setting(name, value):
    return dict(path=f'inference_setting:{name}', bytes=0,
                sha256=hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest())


def rel(path):
    path = pathlib.Path(path)
    try:
        return str(path.relative_to(B))
    except ValueError:
        return str(path)


def train_split_checks(split):
    """Reads only the 40 train episodes (never validation or test):
    - camera_transforms of every train HDF5 must equal CAMERA_TRANSFORMS (as serve_v4 checks on three of them);
    - arm_order must be [left, back];
    - leader/qpos[:, 0:8] (left J1-7 + left gripper command) over every frame must be one exact constant vector,
      which the server then sends for the left arm."""
    import h5py
    lo = hi = None
    frames = 0
    for e in split['train']:
        assert e not in split['test'] and e not in split['validation'], e
        with h5py.File(DATA / f'{e}.hdf5', 'r') as f:
            recorded = json.loads(f.attrs['camera_transforms'])
            order = f.attrs['arm_order']
            order = json.loads(order) if isinstance(order, (str, bytes)) else [str(x) for x in order]
            a = f['leader/qpos'][:, :8]
        assert {f'{k}_camera': v for k, v in recorded.items()} == CAMERA_TRANSFORMS, (e, recorded)
        assert list(order) == ['left', 'back'], (e, order)
        assert a.dtype == np.float32, a.dtype
        frames += len(a)
        lo = a.min(0) if lo is None else np.minimum(lo, a.min(0))
        hi = a.max(0) if hi is None else np.maximum(hi, a.max(0))
    assert (lo == hi).all(), f'left-arm training command is not constant: {lo} vs {hi}'
    return lo.astype('<f4'), frames


def local_dir(ref):
    p = pathlib.Path(str(ref))
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(repo_id=str(ref), local_files_only=True))


def checkpoint_dir(path):
    p = pathlib.Path(path).resolve()
    if (p / 'pretrained_model' / 'config.json').is_file():
        p = p / 'pretrained_model'
    assert (p / 'config.json').is_file() and (p / 'model.safetensors').is_file(), f'not a lerobot checkpoint: {p}'
    return p


def site_packages():
    return pathlib.Path(importlib.util.find_spec('lerobot').origin).resolve().parent.parent


def code_files():
    """Installed lerobot code on the inference path (policy, processors, pretrained loading, factory), the lerobot RECORD,
    the venv lock file, the frozen adapter/protocol/counter code and this server."""
    sp = site_packages()
    lr = sp / 'lerobot'
    files = sorted((lr / 'policies/molmoact2').rglob('*.py')) + sorted((lr / 'processor').rglob('*.py'))
    files += [lr / 'policies/pretrained.py', lr / 'policies/factory.py', lr / 'configs/policies.py', lr / 'configs/types.py']
    files += sorted(sp.glob('lerobot-*.dist-info/RECORD'))
    files += [W / 'requirements.lock.txt', H / 'tower_current_adapter.py', H / 'official/tower_protocol.py',
              B / 'pi05_v3_phase.py', R / 'data_protocol.json', pathlib.Path(__file__).resolve()]
    return [f for f in files if '__pycache__' not in f.parts]


def runtime_versions():
    import torch
    out = {name: md.version(name) for name in ['torch', 'torchvision', 'transformers', 'lerobot', 'peft', 'accelerate',
                                               'numpy', 'pillow', 'safetensors', 'tokenizers', 'huggingface-hub', 'msgpack',
                                               'websockets', 'h5py', 'scipy']}
    out.update(python=sys.version.split()[0], torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return out


def hash_entries(files):
    files = list(dict.fromkeys(pathlib.Path(f) for f in files))
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        digests = list(pool.map(A.sha, files))
    return [dict(path=rel(f), bytes=f.stat().st_size, sha256=d) for f, d in zip(files, digests)]


def build_identity(args, ckpt, base_dir, tok_dir, left8, model_settings):
    """Entries of the artifact identity, in the serve_v4 format (sha256 of canonical sorted JSON)."""
    files = []
    if ckpt is not None:
        files += sorted(p for p in ckpt.rglob('*') if p.is_file())
    files += sorted(p for p in base_dir.rglob('*') if p.is_file())
    files += sorted(p for p in tok_dir.rglob('*') if p.is_file())
    if args.dryrun:
        files.append(DRYRUN_STATS)
    files += code_files()
    entries = hash_entries(files)
    if args.done_hold:
        entries.append(dict(path='inference_setting:done_hold_steps', bytes=0,
                            sha256=hashlib.sha256(str(args.done_hold).encode()).hexdigest()))
    entries.append(dict(path='inference_setting:camera_transforms', bytes=0,
                        sha256=hashlib.sha256(json.dumps(CAMERA_TRANSFORMS, sort_keys=True).encode()).hexdigest()))
    entries.append(dict(path='inference_setting:inference_mode', bytes=0, sha256=mode_spec_digest(args.inference_mode)))
    entries.append(setting('serve_dtype', dict(SERVE_DTYPES[args.serve_dtype], name=args.serve_dtype)))
    entries.append(setting('wire_left_constants', [float(x).hex() for x in left8]))
    entries.append(setting('image_path', IMAGE_PATH))
    entries.append(setting('model_settings', model_settings))
    entries.append(setting('runtime_versions', runtime_versions()))
    if args.dryrun:
        entries.append(setting('dryrun', True))
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return identity, entries


class MolmoPredictor:
    """MolmoAct2Policy with the checkpoint's own pre/post-processors. predict() returns [n, 16, 8] float32 back-arm commands
    (postprocessed: clamp to [-1, 1] in normalized units, then unnormalize)."""

    def __init__(self, args, device, track):
        import torch
        from lerobot.configs import FeatureType
        from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
        self.torch, self.device = torch, device
        spec = SERVE_DTYPES[args.serve_dtype]
        t0 = time.time()
        if args.dryrun:
            from lerobot.policies.molmoact2.processor_molmoact2 import make_molmoact2_pre_post_processors
            cfg, stats = dryrun_config(device, spec['model_dtype'])
            self.pre, self.post = make_molmoact2_pre_post_processors(cfg, dataset_stats=stats)
            policy = MolmoAct2Policy(cfg)
            policy.to(device)
            policy.eval()
        else:
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.factory import make_pre_post_processors
            ckpt = checkpoint_dir(args.checkpoint)
            cfg = PreTrainedConfig.from_pretrained(str(ckpt))
            assert cfg.type == 'molmoact2', cfg.type
            self.trained_model_dtype = cfg.model_dtype
            cfg.device = device
            cfg.model_dtype = spec['model_dtype']
            cfg.inference_action_mode = 'continuous'
            cfg.enable_inference_cuda_graph = device == 'cuda'
            cfg.push_to_hub = False
            policy = MolmoAct2Policy.from_pretrained(str(ckpt), config=cfg, strict=True)
            self.pre, self.post = make_pre_post_processors(
                cfg, pretrained_path=str(ckpt),
                preprocessor_overrides={'device_processor': {'device': device}},
                postprocessor_overrides={'device_processor': {'device': 'cpu'}})
        self.load_s = time.time() - t0
        self.policy, self.cfg = policy, cfg
        self.outer_autocast = spec['outer_autocast']
        # Interface of the checkpoint: 10-dim state, 8-dim action, >= 16 action steps, images of the official cameras.
        assert tuple(cfg.input_features['observation.state'].shape) == (10,), cfg.input_features['observation.state']
        assert tuple(cfg.output_features['action'].shape) == (8,), cfg.output_features['action']
        assert cfg.n_action_steps >= 16 and cfg.chunk_size >= 16, (cfg.n_action_steps, cfg.chunk_size)
        self.cameras = []
        for key, feat in cfg.input_features.items():
            if feat.type is not FeatureType.VISUAL:
                continue
            assert key.startswith('observation.images.'), key
            name = key[len('observation.images.'):]
            cam = name if name.endswith('_camera') else name + '_camera'
            assert cam in track['cameras'], (key, cam)
            c, h, w = (int(x) for x in feat.shape)
            assert c == 3, feat.shape
            self.cameras.append((key, cam, (h, w)))
        assert self.cameras, 'no visual input feature'
        pack = self.step('MolmoAct2PackInputsProcessorStep')
        self.prompt = dict(image_keys=list(pack.image_keys), setup_type=pack.setup_type, control_mode=pack.control_mode,
                           normalize_language=pack.normalize_language, num_state_tokens=pack.num_state_tokens,
                           action_mode=pack.action_mode)
        hf_cfg = getattr(policy._hf_model(), 'config', None)
        self.settings = dict(chunk_size=int(cfg.chunk_size), n_action_steps=int(cfg.n_action_steps), served_steps=16,
                             inference_action_mode='continuous', num_inference_steps=cfg.num_inference_steps,
                             checkpoint_flow_steps=getattr(hf_cfg, 'flow_matching_num_steps', None),
                             cuda_graph=bool(cfg.enable_inference_cuda_graph), model_dtype=cfg.model_dtype,
                             outer_autocast=self.outer_autocast, normalization_mapping={k: str(v) for k, v in cfg.normalization_mapping.items()},
                             normalize_gripper=bool(cfg.normalize_gripper), cameras=[[k, c, list(s)] for k, c, s in self.cameras],
                             prompt=self.prompt)
        self.counter_check = self.check_counter_identity()

    def step(self, class_name):
        found = [s for s in self.pre.steps if type(s).__name__ == class_name]
        assert len(found) == 1, (class_name, [type(s).__name__ for s in self.pre.steps])
        return found[0]

    def check_counter_identity(self):
        """The two counter dims must pass the normalizer and clamp unchanged (identity stats q01=-1, q99=1), as E1 fed them
        un-normalized. Functional check on the loaded preprocessor steps; refuses to start otherwise."""
        torch = self.torch
        from lerobot.lerobot_types import TransitionKey
        norm, clamp = self.step('MolmoAct2MaskedNormalizerProcessorStep'), self.step('MolmoAct2ClampNormalizedProcessorStep')
        vals = np.array([-1.0, -0.5, -2 / 3, 0.0, 0.42, 1.0], dtype=np.float32)
        x = np.zeros((len(vals) ** 2, 10), dtype=np.float32)
        x[:, 8] = np.repeat(vals, len(vals))
        x[:, 9] = np.tile(vals, len(vals))
        t = torch.from_numpy(x)
        y = clamp(norm({TransitionKey.OBSERVATION: {'observation.state': t}}))[TransitionKey.OBSERVATION]['observation.state']
        err = float((y[:, 8:].detach().cpu().float() - t[:, 8:]).abs().max())
        assert err < 1e-6, f'counter dims are not identity-normalized (max err {err})'
        return dict(counter_identity_max_abs_err=err)

    def autocast(self):
        if self.outer_autocast is None:
            return contextlib.nullcontext()
        return self.torch.autocast(device_type='cuda', dtype=getattr(self.torch, self.outer_autocast), cache_enabled=False)

    def predict(self, images, state10, task, seed, n):
        torch = self.torch
        obs = {}
        for key, cam, (h, w) in self.cameras:
            img = images[cam]
            if img.shape[:2] != (h, w):
                img = np.asarray(Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR))
            t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255)
            obs[key] = t.unsqueeze(0).expand(n, -1, -1, -1).contiguous()
        obs['observation.state'] = torch.from_numpy(np.repeat(np.asarray(state10, dtype=np.float32)[None], n, 0))
        obs['task'] = [task] * n
        batch = self.pre(obs)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        with self.autocast():
            a = self.policy.predict_action_chunk(batch, generator=gen)
        a = self.post(a)
        a = a.detach().cpu().float().numpy()
        assert a.ndim == 3 and a.shape[0] == n and a.shape[1] >= 16 and a.shape[2] == 8, a.shape
        return a[:, :16]


def dryrun_config(device, model_dtype):
    """Base allenai/MolmoAct2 with the layout the dataset converter writes (3 native 480x640 cameras, state 10, action 8)
    and the train-split q01/q99 of logs/counter_norm_check.json (identity stats for the counters). Interface tests only."""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.molmoact2.configuration_molmoact2 import MolmoAct2Config
    keys = ['observation.images.left_back', 'observation.images.left_wrist', 'observation.images.back_wrist']
    cfg = MolmoAct2Config(
        checkpoint_path=str(CK), discrete_action_tokenizer=str(TK), model_dtype=model_dtype,
        chunk_size=16, n_action_steps=16, action_mode='both', inference_action_mode='continuous',
        setup_type='dryrun: bimanual arms, only the back arm moves', control_mode='absolute joint pose',
        image_keys=list(keys), normalize_gripper=True, enable_lora_vlm=False, gradient_checkpointing=False,
        enable_inference_cuda_graph=(device == 'cuda'), device=device, push_to_hub=False,
        input_features={**{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)) for k in keys},
                        'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(10,))},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(8,))})
    s = json.loads(DRYRUN_STATS.read_text())
    one2 = np.ones(2, np.float32)

    def stats(lo, hi):
        lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        return {'q01': torch.tensor(lo), 'q99': torch.tensor(hi), 'min': torch.tensor(lo), 'max': torch.tensor(hi),
                'mean': torch.tensor((lo + hi) / 2), 'std': torch.tensor((hi - lo) / 2)}
    return cfg, {'observation.state': stats(np.concatenate([s['state_q01'], -one2]), np.concatenate([s['state_q99'], one2])),
                 'action': stats(s['action_q01'], s['action_q99'])}


class MolmoCandidate(A.Candidate):
    """Per-connection tower-infer-v1 candidate. Validation, bounding, greeting base and request handling are the frozen
    adapter's; the counters and done-hold follow pi05_v3_candidate.V3Candidate exactly."""

    def __init__(self, track, manifest, model, mode, left8, done_hold=None, serve_dtype='bf16', dryrun=False):
        self.kind, self.track, self.manifest = 'molmoact2', track, manifest
        assert track['id'] == 'tower-sim-task3-2' and track['action_dt_s'] == .1 and track['max_chunk_actions'] >= 16
        self.lo, self.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        assert mode in MODES, mode
        self.model, self.mode, self.samples = model, mode, MODES[mode]['samples']
        self.left8 = np.asarray(left8, dtype='<f4')
        assert self.left8.shape == (8,)
        self.done_hold, self.serve_dtype, self.dryrun = done_hold, serve_dtype, dryrun
        self.history, self.trial, self.stats, self.last_features, self.done, self.last_held = None, None, None, None, None, False

    def connection(self):
        """A copy that shares the model but owns this connection's episode state."""
        c = copy.copy(self)
        c.history = P.EpisodeHistory(None, 'events')
        c.trial = None
        c.done = P.EpisodeHistory(None, 'events') if self.done_hold else None
        c.stats = dict(requests=0, held_requests=0, model_calls=0, model_ms=0.0)
        c.last_features, c.last_held = None, False
        return c

    def on_reset(self, trial_id):
        self.history.reset()
        if self.done is not None:
            self.done.reset()
        self.trial = trial_id

    def holding(self):
        d = self.done
        return d is not None and bool(d.executed) and d.counter.releases >= 2 and d.counter.since >= self.done_hold

    def raw(self, obs, seed):
        state = self.prepare(obs)                  # frozen adapter validation; 18-dim [q0, g0, q1, g1, lifter 0, 0]
        self.history.sync(obs['step_index'])
        self.stats['requests'] += 1
        self.last_held = False
        if self.done is not None:
            self.done.sync(obs['step_index'])
            if self.holding():
                self.stats['held_requests'] += 1
                hold = np.zeros((16, 18), dtype='<f4')
                hold[:, :16] = self.done.executed[-1]
                self.last_features, self.last_held = None, True
                return hold
        images = oriented(obs['images'])            # camfix before any image use
        features = self.history.features()
        self.last_features = features.tolist()      # for passive logging only
        state10 = np.concatenate([state[8:16], features]).astype('<f4')
        start = time.perf_counter()
        with GPU_LOCK:
            samples = self.model.predict(images, state10, obs['instruction'], seed, self.samples)
        self.stats['model_calls'] += 1
        self.stats['model_ms'] += (time.perf_counter() - start) * 1000
        samples = np.asarray(samples, dtype=np.float64)
        assert samples.shape == (self.samples, 16, 8), samples.shape
        back = samples.mean(0) if self.mode == 'mean8' else samples[0]
        out = np.zeros((16, 18), dtype='<f4')      # lifter dims 16:18 are dropped by bounded()
        out[:, :8] = self.left8
        out[:, 8:16] = back.astype('<f4')
        return out

    def infer(self, obs, seed):
        actions, metadata = self.bounded(self.raw(obs, seed))
        self.history.returned(actions)
        if self.done is not None:
            self.done.returned(actions)
        return actions, metadata

    def metadata(self):
        out = super().metadata()
        out['seed_mode'] = MODES[self.mode]['seed_mode']
        out['policy_metadata'] = dict(method='molmoact2', base_model='allenai/MolmoAct2@e432d85f6e039edca44afb93c262f3084ab72a9c',
                                      horizon=16, inference_mode=self.mode, samples=self.samples, serve_dtype=self.serve_dtype,
                                      state_layout=STATE_LAYOUT, action_dims='back J1-7 + back gripper (8)',
                                      left_arm_fill='constant training command leader/qpos[0:8]',
                                      done_hold_steps=int(self.done_hold or 0), lifter_state_fill=[0., 0.], dryrun=bool(self.dryrun))
        out['config_metadata'] = dict(track_sha256=self.manifest['track_sha256'], seed_mapping=MODES[self.mode]['noise'],
                                      clipping='published_action_bounds_only', camera_order=self.manifest['camera_order'],
                                      camera_transforms=CAMERA_TRANSFORMS)
        return out

    def summary(self):
        return json.dumps(dict(trial_id=self.trial, history_anomalies=self.history.anomalies, **self.stats))


class Tap:
    """Wraps one websocket for the frozen handler: tells the connection's candidate about resets and records what passes
    through (copied from serve_v4.Tap; adds the 'held' flag). Logging failures are ignored."""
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
                          phase_features=self.candidate.last_features, held=self.candidate.last_held,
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
        self.note(type='closed', history_anomalies=self.candidate.history.anomalies, stats=self.candidate.stats)


def setup_environment(gpu):
    """Caches under W, offline Hub, no proxies, and the GPU choice; all before torch is imported."""
    env = dict(HF_HOME=W / 'hf_home', HF_HUB_CACHE=W / 'hf_home/hub', TMPDIR=W / 'tmp', XDG_CACHE_HOME=W / 'tmp/xdg_cache',
               TORCH_HOME=W / 'tmp/torch_home', TRITON_CACHE_DIR=W / 'tmp/triton_cache')
    for k, v in env.items():
        os.environ[k] = str(v)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', WANDB_MODE='disabled',
                      CUDA_DEVICE_ORDER='PCI_BUS_ID', TOKENIZERS_PARALLELISM='false')
    for k in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(k, None)
    if gpu == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        return 'cpu'
    g = int(gpu)
    if g in FORBIDDEN_GPUS:
        raise SystemExit(f'REFUSED: GPU{g} is not available to this experiment (allowed: 4, 7, cpu)')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    return 'cuda'


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True, help='manifest/obslog name (letters, digits, . _ -)')
    ap.add_argument('--checkpoint', help='lerobot checkpoint: <run>/checkpoints/<step> or its pretrained_model dir')
    ap.add_argument('--dryrun', action='store_true', help='base allenai/MolmoAct2 weights, dryrun stats, identity never frozen')
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--gpu', required=True, help="GPU index (4 or 7) or 'cpu'")
    ap.add_argument('--inference-mode', choices=list(MODES), default='mean8')
    ap.add_argument('--serve-dtype', choices=list(SERVE_DTYPES), default='bf16')
    ap.add_argument('--done-hold', type=int, default=100,
                    help='hold the last executed command after two releases and this many executed steps without a further '
                         'gripper event (0 = off; 100 as E1: 93-99 steps in every training demonstration)')
    ap.add_argument('--track', type=pathlib.Path, default=H / 'task3-2_track_10hz.json')
    args = ap.parse_args()
    t_start = time.time()
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', args.key), args.key
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', args.policy_id), args.policy_id
    assert args.done_hold >= 0
    if args.dryrun:
        assert args.checkpoint is None, '--dryrun uses the base weights; do not pass --checkpoint'
        assert args.policy_id.startswith('dryrun-'), 'dryrun policy_id must start with dryrun-'
    else:
        assert args.checkpoint, '--checkpoint is required (or --dryrun)'
        assert not args.policy_id.startswith('dryrun-')
    device = setup_environment(args.gpu)
    track = json.loads(args.track.read_text())
    split = json.loads((R / 'data_protocol.json').read_text())['split']
    left8, frames = train_split_checks(split)
    print('TRAIN_SPLIT_CHECKS', dict(train_episodes=len(split['train']), frames=frames, left8=left8.tolist()), flush=True)

    ckpt = None if args.dryrun else checkpoint_dir(args.checkpoint)
    if ckpt is None:
        base_dir, tok_dir = CK, TK
    else:
        saved = json.loads((ckpt / 'config.json').read_text())
        base_dir, tok_dir = local_dir(saved['checkpoint_path']), local_dir(saved['discrete_action_tokenizer'])
    import torch
    t0 = time.time()
    model = MolmoPredictor(args, device, track)
    print('MODEL_LOADED', dict(load_s=round(time.time() - t0, 1), device=device, serve_dtype=args.serve_dtype,
                               gpu_mem_GiB=round(torch.cuda.memory_allocated() / 2**30, 2) if device == 'cuda' else None,
                               cameras=model.cameras, prompt=model.prompt, counter_check=model.counter_check), flush=True)
    t0 = time.time()
    identity, entries = build_identity(args, ckpt, base_dir, tok_dir, left8, model.settings)
    print('IDENTITY', identity, f'{len(entries)} entries, hashed in {time.time() - t0:.1f}s', flush=True)
    sources = [V4 / 'serve_v4.py', B / 'pi05_v3_candidate.py', B / 'evaluation/precision_20261019/e5/serve_v6.py',
               H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', B / 'pi05_v3_phase.py', pathlib.Path(__file__).resolve()]
    manifest = dict(kind='molmoact2', policy_id=args.policy_id, dryrun=bool(args.dryrun),
                    checkpoint=None if ckpt is None else rel(ckpt), base_snapshot=rel(base_dir), fast_tokenizer=rel(tok_dir),
                    trained_model_dtype=getattr(model, 'trained_model_dtype', None), serve_dtype=args.serve_dtype,
                    serve_dtype_spec=SERVE_DTYPES[args.serve_dtype], inference_mode=args.inference_mode,
                    inference_mode_spec=MODES[args.inference_mode], seed_mode=MODES[args.inference_mode]['seed_mode'],
                    done_hold_steps=args.done_hold, camera_transforms=CAMERA_TRANSFORMS,
                    camera_order=[cam for _, cam, _ in model.cameras], model_settings=model.settings,
                    counter_check=model.counter_check, wire_left_constants=left8.tolist(),
                    wire_left_constants_hex=[float(x).hex() for x in left8], wire_left_source=f'leader/qpos[:, 0:8], {frames} frames of the 40 train episodes',
                    state_layout=STATE_LAYOUT, image_path=IMAGE_PATH, input_audit=INPUT_AUDIT,
                    artifact_identity=identity, artifacts=entries, sources={str(p): A.sha(p) for p in sources},
                    track_sha256=A.sha(args.track), plugin=PLUGIN,
                    plugin_version=plugin_version(args.inference_mode, args.serve_dtype, args.done_hold, args.dryrun),
                    runtime_versions=runtime_versions())
    if args.dryrun:   # never frozen; written for inspection only, overwritten on every dryrun start
        (OUT / 'dryrun').mkdir(parents=True, exist_ok=True)
        (OUT / 'dryrun' / f'{args.key}_identity.json').write_text(json.dumps(manifest, indent=2))
    else:
        (OUT / 'manifests').mkdir(parents=True, exist_ok=True)
        out = OUT / 'manifests' / f'{args.key}_manifest.json'
        if out.exists():
            old = json.loads(out.read_text())
            assert old['artifact_identity'] == identity and old['policy_id'] == args.policy_id, 'Frozen candidate changed'
        else:
            out.write_text(json.dumps(manifest, indent=2))
    A.PLUGIN, A.VERSION = PLUGIN, manifest['plugin_version']   # this process only
    shared = MolmoCandidate(track, manifest, model, args.inference_mode, left8, done_hold=args.done_hold or None,
                            serve_dtype=args.serve_dtype, dryrun=args.dryrun)
    # One inference thread. The frozen handler runs candidate.infer through asyncio.to_thread (the default executor); with a
    # single worker every request runs on the thread the warm-up used, so no request pays the first-call cost of a fresh
    # thread (about 1.3 s measured on H20 on 2026-10-20). Inference is serialized by GPU_LOCK anyway.
    asyncio.get_running_loop().set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='molmo-infer'))
    # Warm up as serve_v4 (all-zero images, in-bound joints, two steps), on that thread; captures the CUDA graphs.
    probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=track['variants'][0]['id'],
                 instruction=track['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                 gripper_widths_m=np.full(2, .05, dtype='<f4'), images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
    warm = shared.connection()
    warm_ms = []
    for i in range(2):
        t0 = time.perf_counter()
        actions, _ = await asyncio.to_thread(warm.infer, dict(probe, step_index=16 * i, sim_time_s=1.6 * i), A.sample_seed(42, i))
        warm_ms.append(round((time.perf_counter() - t0) * 1000, 1))
        assert actions.shape == (16, 16) and actions.dtype == np.dtype('<f4') and np.isfinite(actions).all()
    print('WARM', dict(warm_ms=warm_ms, gpu_max_alloc_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == 'cuda' else None),
          flush=True)
    (OUT / 'obslog').mkdir(parents=True, exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    counter = itertools.count(1)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())

    async def tapped(ws):
        c = shared.connection()
        await A.handler_factory(c)(Tap(ws, f'{stamp}-{next(counter)}', log, c))
    from websockets.asyncio.server import serve
    async with serve(tapped, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, args.policy_id, args.inference_mode, args.serve_dtype, identity[:23],
              f'startup_s={time.time() - t_start:.0f}', flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
