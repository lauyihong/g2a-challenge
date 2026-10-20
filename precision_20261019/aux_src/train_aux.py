"""Task3-2 full pi0.5 fine-tuning, AUX-src (2026-10-19, PLACEMENT_PRECISION_PLAN_20261019.md rank 3): SF-motivated
auxiliary supervision of the action expert with the source block's offset on approach frames.

A copy of comparison_pi05_v3.py (E1's trainer; same sampler, batches, normalization, loss, augmentation, schedule,
validation, selection and checkpoint format) plus, during training only (aux_jax.py):
  * a head on the action expert output suffix_out (16 tokens x 1024) at the zero-noise t=1 operating point that predicts
    the source block's (dx, dy, dyaw) relative to its train-split nominal pose (labels: build_aux_labels.py, train
    split only, approach frames t_grasp-4.5..-2.5 s of each block, Huber on normalised labels);
  * L = L_action(E1's batch, E1's rng) + beta * L_aux(aux batch of --aux-batch labelled train frames, own RNG streams);
  * the head is a separate pytree with its own AdamW (lr --aux-head-lr), pre-fit --aux-prefit-steps steps on the frozen
    initial model; beta is ONE number, given (--aux-beta X) or calibrated once after the pre-fit (--aux-beta auto) so
    that beta * ||g_aux|| = --aux-ratio-target * ||g_action|| on the shared parameters (all except action_out_proj),
    root-mean-square over --aux-calib-batches fixed batches;
  * every validation also reports the head's validation R^2 (source y gates the run at --aux-gate-step, see
    gate_2500.py) and the gradient ratio on a fixed batch;
  * the head always learns the unweighted L_aux (aux_jax.aux_train_step), so --aux-beta 0 is E1 plus a probe; at
    beta == 0 each step is aux_jax.head_step (pre-update parameters) followed by the unmodified openpi train_step
    jitted exactly as in comparison_pi05_v3.py, so the model update is E1's compiled program.
The checkpoints are the inference parameters in E1's format WITHOUT the head (saved apart under aux_head/), so
serve_v4 / V3Predictor load them unchanged (check_ckpt_compat.py proves it). The train/validation prepared arrays are
read through TrainValData (comparison_pi05.Data restricted to train+validation); the test split is never opened
(aux_common.TestSplitGuard). The frozen files it imports are not modified. No test-set evaluation, uploads, public
endpoint changes or automatic retries.
With --aux-compare-run <E1> the hyperparameters must equal E1's, the normalization must be bit-identical, and the step-1
action loss must equal E1's step-1 loss (--step1-rtol, default 0 = bit-identical); at beta = 0 also step 2.
"""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.90')
os.environ.setdefault('TOWER_DEADLINE', '2099-01-01T00:00:00+00:00')  # this script enforces its own --deadline-utc
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
B = Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(B))
import aux_common as AC  # noqa: E402
GUARD = AC.TestSplitGuard.install()
from comparison_pi05 import (  # noqa: E402
    R, PROMPT, C, M, pi0_config, optimizer, sharding,
    weight_loaders, official_train, metrics, jax, nnx, tokenizer,
)
import argparse  # noqa: E402
from datetime import datetime  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
from flax import traverse_util  # noqa: E402
from pi05_v2_state import MODES, transform  # noqa: E402
from pi05_v3_phase import FEATURES, episode_features, constants  # noqa: E402

DISK_FLOOR = 80 * 1024**3
TRANSITION_M = .020  # recorded gripper width range within a chunk, same definition as validation_actions_20261012
TINY = os.environ.get('AUX_TINY_TEST') == '1'   # CPU smoke only: openpi 'dummy' Gemma sizes, random init
CONTROL_KEYS = ['seed', 'steps', 'batch_size', 'peak_lr', 'warmup_steps', 'ema', 'state_mode', 'state_noise', 'phase_input',
                'checkpoints', 'transition_weight', 'pad_end', 'pad_stride', 'eval_every', 'init_params']
E1 = 'pi05v3_G_events_s42_cont7500_lr5e6_20261015'
CODE_FILES = {'train_aux.py': HERE / 'train_aux.py', 'aux_jax.py': HERE / 'aux_jax.py', 'aux_common.py': HERE / 'aux_common.py',
              'pi05_v2_state.py': B / 'pi05_v2_state.py', 'pi05_v3_phase.py': B / 'pi05_v3_phase.py',
              'comparison_pi05.py': B / 'comparison_pi05.py', 'comparison_pi05_v3.py (parent trainer)': B / 'comparison_pi05_v3.py'}


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=AC.json_default))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


class TrainValData:
    """comparison_pi05.Data restricted to the train and validation episodes: the test episodes' prepared arrays are
    never opened. items, ids['train'|'validation'], q, norm, batch() and eval_ids() are Data's for those episodes."""

    def __init__(self):
        self.protocol = json.loads((R / 'data_protocol.json').read_text())
        self.norm = dict(np.load(R / 'norms.npz'))
        split = self.protocol['split']
        episodes = split['train'] + split['validation']
        assert not set(episodes) & set(split['test'])
        self.items = {e: {k: np.load(R / 'prepared' / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']}
                      for e in episodes}
        self.ids = {s: [(e, i) for e in split[s] for i in range(len(self.items[e]['state']) - 15)] for s in ('train', 'validation')}
        self.q = AC.train_quantiles(self.items, split['train'])
        tokpath = Path(os.environ['OPENPI_DATA_HOME']) / 'big_vision/paligemma_tokenizer.model'
        self.tokenizer_sha = hashlib.sha256(tokpath.read_bytes()).hexdigest()
        tok = tokenizer.PaligemmaTokenizer(max_len=128)
        maxlen = 0
        for e, item in self.items.items():
            states = np.clip((item['state'] - self.q['state_center']) / self.q['state_scale'], -1, 1)
            tokens, masks = zip(*(tok.tokenize(PROMPT, s) for s in states))
            item['tokens'] = np.array(tokens, dtype=np.int32)
            item['masks'] = np.array(masks, dtype=bool)
            maxlen = max(maxlen, int(item['masks'].sum(1).max()))
        assert maxlen < 128, 'Prompt/state truncation'
        print('DATA_READY_MAX_TOKENS', maxlen, 'episodes', len(episodes), '(train+validation only)', flush=True)

    def batch(self, ids):
        images = np.stack([self.items[e]['images'][i] for e, i in ids])
        state = np.stack([self.items[e]['state'][i] for e, i in ids])
        actions = np.stack([self.items[e]['actions'][i:i + 16] for e, i in ids])
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        ac = (actions - self.q['action_center']) / self.q['action_scale']
        ac[:, :, ~self.norm['active']] = 0
        ob = M.Observation.from_dict({'image': {k: images[:, i] for i, k in enumerate(M.IMAGE_KEYS)},
                                      'image_mask': {k: np.ones(len(ids), bool) for k in M.IMAGE_KEYS},
                                      'state': np.pad(st, ((0, 0), (0, 14))),
                                      'tokenized_prompt': np.stack([self.items[e]['tokens'][i] for e, i in ids]),
                                      'tokenized_prompt_mask': np.stack([self.items[e]['masks'][i] for e, i in ids])})
        return ob, np.pad(ac, ((0, 0), (0, 0), (0, 14))).astype('float32')

    def eval_ids(self, split, n=16):
        return [(e, int(i)) for e in self.protocol['split'][split] for i in np.linspace(0, len(self.items[e]['state']) - 16, n, dtype=int)]


class Batcher:
    """comparison_pi05_v3.py's frame / window / make_batch closures as one object (same arithmetic, same noise stream)."""

    def __init__(self, data, phase_input, state_mode='recorded', state_noise=0.0, seed=42, pad_end=0):
        self.data, self.state_mode, self.state_noise, self.pad_end = data, state_mode, state_noise, pad_end
        self.active = data.norm['active']
        self.tok = tokenizer.PaligemmaTokenizer(max_len=128)
        self.noise_rng = np.random.default_rng(seed + 1)
        self.n_of = {e: len(item['state']) for e, item in data.items.items()}
        # Row i of an episode's features = counters after the recorded commands 0..i-1 (what the server knows at step i).
        self.phase = ({e: episode_features(self.padded_actions(item), data.q['action_scale'], phase_input) for e, item in data.items.items()}
                      if phase_input != 'none' else None)

    def padded_actions(self, item):
        a = np.asarray(item['actions'])
        return np.concatenate([a, np.repeat(a[-1:], self.pad_end, axis=0)]) if self.pad_end else a

    def frame(self, e, i):
        return min(i, self.n_of[e] - 1)

    def window(self, e, i):
        if i + 16 <= self.n_of[e]:
            return self.data.items[e]['actions'][i:i + 16]
        return np.asarray(self.data.items[e]['actions'])[np.minimum(np.arange(i, i + 16), self.n_of[e] - 1)]

    def state20(self, ids):
        """The numbers the state tokens encode (before tokenization), as make_batch builds them (no state noise)."""
        st = np.clip((np.stack([self.data.items[e]['state'][self.frame(e, i)] for e, i in ids]) - self.data.q['state_center'])
                     / self.data.q['state_scale'], -1, 1)
        st = transform(st, self.state_mode, self.active, None)
        if self.phase is not None:
            st = np.concatenate([st, np.stack([self.phase[e][i] for e, i in ids])], axis=1).astype(np.float32)
        return st

    def __call__(self, ids, train):
        data, active = self.data, self.active
        images = np.stack([data.items[e]['images'][self.frame(e, i)] for e, i in ids])
        state = np.stack([data.items[e]['state'][self.frame(e, i)] for e, i in ids])
        actions = np.stack([self.window(e, i) for e, i in ids])
        st = np.clip((state - data.q['state_center']) / data.q['state_scale'], -1, 1)
        noise = None
        if train and self.state_noise > 0:
            noise = self.noise_rng.normal(0, self.state_noise, size=(len(ids), int(active.sum()))).astype(np.float32)
        st = transform(st, self.state_mode, active, noise)
        if self.phase is not None:
            st = np.concatenate([st, np.stack([self.phase[e][i] for e, i in ids])], axis=1).astype(np.float32)
        tokens, masks = zip(*(self.tok.tokenize(PROMPT, s) for s in st))
        assert max(np.count_nonzero(m) for m in masks) < 128, 'Prompt/state truncation'
        ac = (actions - data.q['action_center']) / data.q['action_scale']
        ac[:, :, ~active] = 0
        ob = M.Observation.from_dict({
            'image': {k: images[:, i] for i, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(len(ids), bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, 32 - st.shape[1]))),
            'tokenized_prompt': np.array(tokens, dtype=np.int32),
            'tokenized_prompt_mask': np.array(masks, dtype=bool)})
        return ob, np.pad(ac, ((0, 0), (0, 0), (0, 14))).astype('float32')


def model_config_for(tiny=TINY):
    return pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128, discrete_state_input=True,
                                paligemma_variant='dummy' if tiny else 'gemma_2b',
                                action_expert_variant='dummy' if tiny else 'gemma_300m')


def model_param_keys(model_config):
    """Flattened parameter paths of the openpi model (no parameter is created)."""
    model = nnx.eval_shape(model_config.create, jax.random.key(0))
    return set(traverse_util.flatten_dict(nnx.state(model).to_pure_dict()).keys())


def save_inference_params(path, params_state, model_config):
    """E1's checkpoint format: {'params': pure dict of the openpi model state}. Refuses any tree whose keys differ from
    the model's own parameter keys (so no auxiliary head can ever be saved into a serving checkpoint)."""
    pure = params_state.to_pure_dict()
    keys = set(traverse_util.flatten_dict(pure).keys())
    expected = model_param_keys(model_config)
    assert keys == expected, f'checkpoint keys differ from the model: extra {sorted(keys - expected)[:5]}, missing {sorted(expected - keys)[:5]}'
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path, {'params': pure})


def labelled_sets(data, batcher, labels):
    """Train/validation labelled frames from the label file, cross-checked against this trainer's frames and state."""
    out = {}
    for split in ('train', 'validation'):
        m = labels['split'] == split
        ids = list(zip(labels['episode'][m].tolist(), labels['frame'][m].tolist()))
        valid = set(data.ids[split])
        assert all(x in valid for x in ids), f'labelled {split} frame is not a window start'
        out[split] = {'ids': ids, 'norm': labels['label_norm'][m].astype(np.float32), 'raw': labels['label_raw'][m],
                      'order': labels['order'][m]}
    probe = out['train']['ids'][::97] + out['validation']['ids'][::41]
    lab_state = np.concatenate([labels['state20'][labels['split'] == 'train'][::97], labels['state20'][labels['split'] == 'validation'][::41]])
    assert np.array_equal(batcher.state20(probe), lab_state), 'label-file state20 differs from the trainer state input'
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--peak-lr', type=float, default=1e-5)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--ema', type=float, default=0.0)
    parser.add_argument('--state-mode', choices=MODES, default='recorded')
    parser.add_argument('--state-noise', type=float, default=0.0)
    parser.add_argument('--phase-input', choices=['none', 'counters', 'events'], default='none')
    parser.add_argument('--checkpoints', choices=['best_and_final', 'final'], default='best_and_final')
    parser.add_argument('--transition-weight', type=float, default=1.0)
    parser.add_argument('--pad-end', type=int, default=0)
    parser.add_argument('--pad-stride', type=int, default=5)
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--deadline-utc', required=True)
    parser.add_argument('--init-params', default=str(R / 'pi05_base/params'))
    # Defaults inside this component's directory (never the shared comparison/runs or comparison/jax-cache); the
    # checkpoints still load in serve_v4/serve_v6 by absolute run path (V2Predictor: R / 'runs' / <absolute path>).
    parser.add_argument('--runs-dir', default=str(HERE / 'runs'))
    parser.add_argument('--jax-cache', default=str(HERE / 'jax-cache'))
    parser.add_argument('--no-save', action='store_true', help='tests only: never write parameter checkpoints')
    # ---- AUX-src ----
    parser.add_argument('--aux-off', action='store_true',
                        help='tests only: no head, no aux batch, the unmodified openpi train_step (= comparison_pi05_v3.py)')
    parser.add_argument('--aux-beta', default='auto', help="'auto' (calibrate once after the pre-fit) or a number (0 allowed)")
    parser.add_argument('--aux-ratio-target', type=float, default=0.35, help='beta * ||g_aux|| / ||g_action|| on shared params, in [0.2, 0.5]')
    parser.add_argument('--aux-calib-batches', type=int, default=4)
    parser.add_argument('--aux-batch', type=int, default=4, help='labelled approach frames per step (own RNG streams)')
    parser.add_argument('--aux-huber-delta', type=float, default=1.0)
    parser.add_argument('--aux-head-lr', type=float, default=1e-4)
    parser.add_argument('--aux-head-warmup', type=int, default=100)
    parser.add_argument('--aux-prefit-steps', type=int, default=500)
    parser.add_argument('--aux-prefit-lr', type=float, default=1e-4)
    parser.add_argument('--aux-prefit-warmup', type=int, default=50)
    parser.add_argument('--aux-prefit-batch', type=int, default=8)
    parser.add_argument('--aux-seed', type=int, default=4242, help='aux batch sampler, aux augmentation key, head init')
    parser.add_argument('--aux-diag-seed', type=int, default=4343, help='fixed calibration / diagnostic batches')
    parser.add_argument('--aux-train-r2-rows', type=int, default=256, help='train labelled frames scored at each validation')
    parser.add_argument('--aux-gate-step', type=int, default=AC.GATE['step'])
    parser.add_argument('--aux-gate-action', choices=['record', 'stop'], default='record',
                        help="'stop': end the run (final parameters saved) if the gate fails")
    parser.add_argument('--aux-save-gate-params', type=int, default=1, help='1: also keep the parameters of the gate step')
    parser.add_argument('--aux-compare-run', default=None)
    parser.add_argument('--aux-compare-ignore', default='')
    parser.add_argument('--step1-rtol', type=float, default=0.0)
    parser.add_argument('--stop-factor', type=float, default=2.0)
    parser.add_argument('--stop-from', type=int, default=1000)
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline_utc).timestamp()
    assert time.time() < deadline, 'Deadline already passed'
    devices = jax.device_count()
    assert devices == 1, 'AUX-src is a single-GPU run'
    assert args.state_noise == 0 or args.state_mode == 'robust'
    aux = not args.aux_off
    if aux:
        assert 0.2 <= args.aux_ratio_target <= 0.5, 'plan: gradient-ratio target 0.2-0.5'
        assert args.aux_batch >= 1 and args.aux_prefit_steps >= 0
        assert args.aux_gate_step > args.steps or args.aux_gate_step % args.eval_every == 0, 'the gate step must be a validation step'
    run = Path(args.runs_dir) / args.name
    run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    data = TrainValData()
    active = data.norm['active']
    batcher = Batcher(data, args.phase_input, args.state_mode, args.state_noise, args.seed, args.pad_end)
    make_batch, window, n_of, phase = batcher, batcher.window, batcher.n_of, batcher.phase

    # With the recorded state this must be exactly the frozen recipe's batch (comparison_pi05_v3.py checks).
    probe_ids = data.ids['train'][:3] + data.ids['train'][-3:]
    if args.state_mode == 'recorded' and phase is None:
        old_ob, old_ac = data.batch(probe_ids)
        new_ob, new_ac = make_batch(probe_ids, train=True)
        assert np.array_equal(old_ac, new_ac) and np.array_equal(old_ob.state, new_ob.state)
        assert np.array_equal(old_ob.tokenized_prompt, new_ob.tokenized_prompt)
        assert np.array_equal(old_ob.tokenized_prompt_mask, new_ob.tokenized_prompt_mask)
    elif phase is not None:
        old_ob, old_ac = data.batch(probe_ids)
        new_ob, new_ac = make_batch(probe_ids, train=True)
        assert args.state_mode == 'recorded' and np.array_equal(old_ac, new_ac)
        assert np.array_equal(np.asarray(old_ob.state)[:, :18], np.asarray(new_ob.state)[:, :18])
        assert np.array_equal(np.asarray(new_ob.state)[:, 18:18 + FEATURES], np.stack([phase[e][i] for e, i in probe_ids]))
        assert not np.asarray(new_ob.state)[:, 18 + FEATURES:].any()
        assert all(e.max() <= 1 and e.min() >= -1 for e in phase.values())
        assert all(np.array_equal(phase[e][0], [-1, -1]) for e in phase)
        assert np.count_nonzero(np.asarray(new_ob.tokenized_prompt_mask)) > np.count_nonzero(np.asarray(old_ob.tokenized_prompt_mask))
    else:
        ob, _ = make_batch(probe_ids, train=False)
        assert np.all(np.asarray(ob.state)[:, :18][:, ~active] == 0)

    train_ids = list(data.ids['train'])
    padded_ids = [(e, i) for e in data.protocol['split']['train'] for i in range(n_of[e] - 15, n_of[e] - 15 + args.pad_end, args.pad_stride)]
    if padded_ids:
        assert args.phase_input == 'events', 'Padding only makes sense with an input that tells "finished" from "start"'
        train_ids += padded_ids
    is_transition = np.array([np.ptp(window(e, i)[:, 15]) >= TRANSITION_M for e, i in train_ids])
    weights = np.where(is_transition, args.transition_weight, 1.0)
    weights = weights / weights.sum()

    # ---------------- control run (E1): same hyperparameters, same normalization ----------------
    compare = None
    if args.aux_compare_run:
        cdir = Path(args.runs_dir if (Path(args.runs_dir) / args.aux_compare_run).exists() else R / 'runs') / args.aux_compare_run
        compare = {'dir': cdir, 'config': json.loads((cdir / 'config.json').read_text()),
                   'progress': {r['step']: r for r in read_jsonl(cdir / 'progress.jsonl')}, 'metrics_path': cdir / 'metrics.jsonl'}
        ignore = {k for k in args.aux_compare_ignore.split(',') if k}
        assert ignore <= set(CONTROL_KEYS), ignore
        differ = {k: [getattr(args, k), compare['config'].get(k)] for k in CONTROL_KEYS
                  if k not in ignore and getattr(args, k) != compare['config'].get(k)}
        assert not differ, f'hyperparameters differ from the control run {args.aux_compare_run}: {differ}'
        assert compare['config']['protocol_sha'] == (R / 'data_protocol.sha256').read_text().strip()
        cq = dict(np.load(cdir / 'pi_normalization.npz'))
        assert set(cq) == set(data.q) and all(np.array_equal(cq[k], data.q[k]) for k in cq), 'normalization differs from the control run'

    model_config = model_config_for()
    assert model_config.get_freeze_filter() is nnx.Nothing
    schedule = optimizer.CosineDecaySchedule(
        warmup_steps=args.warmup_steps, peak_lr=args.peak_lr,
        decay_steps=max(args.steps, args.warmup_steps + 1), decay_lr=args.peak_lr / 10)
    config = C.TrainConfig(
        name='tower_task3_2_full_v2', exp_name=args.name, model=model_config,
        weight_loader=weight_loaders.NoOpWeightLoader() if TINY else weight_loaders.CheckpointWeightLoader(args.init_params),
        lr_schedule=schedule, freeze_filter=nnx.Nothing, ema_decay=args.ema or None,
        seed=args.seed, batch_size=args.batch_size, num_train_steps=args.steps,
        wandb_enabled=False, fsdp_devices=1)
    jax.config.update('jax_compilation_cache_dir', args.jax_cache)
    mesh = sharding.make_mesh(1)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng, init_rng = jax.random.split(jax.random.key(args.seed))
    state, state_sharding = official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    total, trainable = count(state.params), count(state.params.filter(config.trainable_filter))
    assert total == trainable and (TINY or total > 3_000_000_000)
    print('MODEL_READY', json.dumps({'params': total, 'seconds': time.monotonic() - start}), flush=True)

    # ---------------- AUX-src: labels, head, pre-fit, beta ----------------
    aux_info, gate_rule = None, dict(AC.GATE, step=args.aux_gate_step)
    if aux:
        import optax
        from openpi.models import gemma as _gemma
        import aux_jax as AJ
        labels, label_meta = AC.load_labels()
        assert label_meta['protocol_sha256'] == AC.sha256(R / 'data_protocol.json')
        assert label_meta['test_split_opened'] is False and label_meta['q_equal_e1_pi_normalization'] is True
        lab = labelled_sets(data, batcher, labels)
        norm_mean, norm_std = labels['norm_mean'], labels['norm_std']
        ridge = json.loads(AC.RIDGE.read_text())
        assert ridge['labels_sha256'] == label_meta['outputs'][AC.LABELS.name], 'ridge baseline was fitted on other labels'
        ridge_r2_y = ridge['gate_reference']['ridge_validation_r2_y_pooled']
        width = _gemma.get_config(model_config.action_expert_variant).width
        head = AJ.head_init(jax.random.key(args.aux_seed + 1), width)
        aux_np = np.random.default_rng(args.aux_seed)
        aux_key = jax.random.key(args.aux_seed)
        n_lab = len(lab['train']['ids'])

        def adamw(lr):  # openpi AdamW settings, no clipping (the head is not part of the clipped model)
            return optax.adamw(lr, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
        head_schedule = optimizer.CosineDecaySchedule(
            warmup_steps=args.aux_head_warmup, peak_lr=args.aux_head_lr,
            decay_steps=max(args.steps, args.aux_head_warmup + 1), decay_lr=args.aux_head_lr / 10).create()
        prefit_schedule = optimizer.CosineDecaySchedule(
            warmup_steps=args.aux_prefit_warmup, peak_lr=args.aux_prefit_lr,
            decay_steps=max(args.aux_prefit_steps, args.aux_prefit_warmup + 1), decay_lr=args.aux_prefit_lr / 10).create()
        head_tx, prefit_tx = adamw(head_schedule), adamw(prefit_schedule)
        delta = args.aux_huber_delta

        def aux_batch_of(idx):
            ids = [lab['train']['ids'][i] for i in idx]
            ob, _ = make_batch(ids, train=True)
            return ob, lab['train']['norm'][idx]

        predict_fn = jax.jit(functools.partial(AJ.predict_eval, state.model_def))
        prefit_fn = jax.jit(functools.partial(AJ.prefit_step, prefit_tx, delta, state.model_def), donate_argnums=(2, 3))
        diag_fn = {w: jax.jit(functools.partial(AJ.gradient_sq_norms, config.trainable_filter, w, delta, None, state.model_def))
                   for w in ('action', 'aux')}
        sub_rng = np.random.default_rng(args.aux_seed + 2)
        train_rows = np.sort(sub_rng.choice(n_lab, size=min(args.aux_train_r2_rows, n_lab), replace=False))
        if TINY:
            train_rows = train_rows[:16]

        def head_scores(params, head, split, rows=None):
            ids = lab[split]['ids'] if rows is None else [lab[split]['ids'][i] for i in rows]
            if TINY and split == 'validation':
                ids = ids[:16]
            preds = []
            for off in range(0, len(ids), 8):
                sub = ids[off:off + 8]
                padded = sub + [sub[-1]] * (8 - len(sub))   # fixed shape, one compilation
                ob, _ = make_batch(padded, train=False)
                preds.append(np.asarray(predict_fn(params, head, jax.device_put(ob, ds)))[:len(sub)])
            pred_raw = np.concatenate(preds).astype(np.float64) * norm_std + norm_mean
            raw = lab[split]['raw'] if rows is None else lab[split]['raw'][rows]
            order = lab[split]['order'] if rows is None else lab[split]['order'][rows]
            raw, order = raw[:len(pred_raw)], order[:len(pred_raw)]
            table = AC.r2_table(raw, pred_raw, order)
            y, py = raw[:, AC.Y], pred_raw[:, AC.Y]
            return {'r2': table, 'rmse': {n: float(np.sqrt(np.mean((raw[:, k] - pred_raw[:, k]) ** 2))) for k, n in enumerate(AC.LABEL_NAMES)},
                    'slope_y': float(np.cov(py, y)[0, 1] / max(np.var(y, ddof=1), 1e-12)), 'rows': len(raw)}

        def aux_validation(params, head):
            v = head_scores(params, head, 'validation')
            t = head_scores(params, head, 'train', train_rows)
            return {'val_r2_y': v['r2'][AC.LABEL_NAMES[AC.Y]]['pooled'], 'val_r2_x': v['r2'][AC.LABEL_NAMES[0]]['pooled'],
                    'val_rmse_y_mm': v['rmse'][AC.LABEL_NAMES[AC.Y]], 'val_slope_y': v['slope_y'],
                    'train_r2_y': t['r2'][AC.LABEL_NAMES[AC.Y]]['pooled'], 'validation': v, 'train_subset': t}

        # Fixed calibration / diagnostic batches (own RNG streams; nothing drawn from the training streams).
        diag_np = np.random.default_rng(args.aux_diag_seed)
        diag_sets = []
        for j in range(max(args.aux_calib_batches, 1)):
            mids = [train_ids[i] for i in diag_np.integers(len(train_ids), size=args.batch_size)]
            aidx = diag_np.integers(n_lab, size=args.aux_batch)
            ab, al = aux_batch_of(aidx)
            diag_sets.append((jax.device_put(make_batch(mids, train=False), ds), jax.device_put(ab, ds), jax.device_put(al, ds),
                              jax.random.fold_in(jax.random.key(args.aux_diag_seed), 2 * j),
                              jax.random.fold_in(jax.random.key(args.aux_diag_seed), 2 * j + 1)))

        def grad_norms(params, head, sets):
            out = {'action': [], 'aux': []}
            for batch_, ab, al, r1, r2 in sets:
                for w in ('action', 'aux'):
                    with sharding.set_mesh(mesh):
                        tot, sh = diag_fn[w](params, head, r1, r2, batch_, ab, al)
                    out[w].append((float(tot), float(sh)))
            return out

        def aux_row(step, stage, extra):
            row = {'step': step, 'stage': stage, **extra, 'elapsed_seconds': time.monotonic() - start}
            with (run / 'aux_metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row, default=AC.json_default) + '\n')
            print('AUX', json.dumps({k: v for k, v in row.items() if k not in ('validation', 'train_subset')}, default=AC.json_default), flush=True)

        def save_head(tag, step):
            directory = run / 'aux_head'
            directory.mkdir(exist_ok=True)
            np.savez(directory / f'{tag}.npz', step=np.int64(step), **{k: np.asarray(v) for k, v in jax.device_get(head).items()})

        # Stage 0: head pre-fit on the frozen initial model (the model parameters are not changed).
        aux_row(0, 'before_prefit', aux_validation(state.params, head))
        prefit_np = np.random.default_rng(args.aux_seed + 3)
        prefit_key = jax.random.key(args.aux_seed + 3)
        prefit_opt = prefit_tx.init(head)
        prefit_hist = []
        for k in range(1, args.aux_prefit_steps + 1):
            ab, al = aux_batch_of(prefit_np.integers(n_lab, size=args.aux_prefit_batch))
            with sharding.set_mesh(mesh):
                head, prefit_opt, pinfo = prefit_fn(state.params, jax.random.fold_in(prefit_key, k), head, prefit_opt,
                                                    jax.device_put(ab, ds), jax.device_put(al, ds))
            pinfo = {key: float(v) for key, v in pinfo.items()}
            assert all(np.isfinite(v) for v in pinfo.values()), pinfo
            prefit_hist.append(pinfo['aux_loss'])
            if k <= 2 or k % 100 == 0 or k == args.aux_prefit_steps:
                aux_row(k, 'prefit', {**pinfo, 'learning_rate': float(prefit_schedule(k - 1))})
        save_head('prefit', 0)
        after = aux_validation(state.params, head)
        norms = grad_norms(state.params, head, diag_sets)
        act_sh = [s for _, s in norms['action']]
        aux_sh = [s for _, s in norms['aux']]
        if args.aux_beta == 'auto':
            beta, g_act, g_aux = AJ.beta_from_norms(act_sh, aux_sh, args.aux_ratio_target)
            beta_source = (f'calibrated once after the pre-fit: beta = {args.aux_ratio_target} * rms ||g_action||_shared / '
                           f'rms ||g_aux||_shared over {len(diag_sets)} fixed batches')
        else:
            beta = float(args.aux_beta)
            _, g_act, g_aux = AJ.beta_from_norms(act_sh, aux_sh, args.aux_ratio_target)
            beta_source = 'given (--aux-beta)'
        assert beta >= 0 and np.isfinite(beta)
        calib = {'beta': beta, 'beta_source': beta_source, 'rms_grad_action_shared': g_act, 'rms_grad_aux_shared_unweighted': g_aux,
                 'realized_ratio': beta * g_aux / g_act, 'per_batch': norms,
                 'shared_set': 'all model parameters except action_out_proj'}
        aux_row(0, 'after_prefit', {**after, **{k: v for k, v in calib.items() if k != 'per_batch'}})
        write_json(run / 'aux_start.json', {'after_prefit': after, 'calibration': calib,
                                            'prefit_last100_loss': float(np.mean(prefit_hist[-100:])) if prefit_hist else None})
        aux_info = {
            'beta': beta, 'beta_source': beta_source, 'ratio_target': args.aux_ratio_target, 'calibration': {k: v for k, v in calib.items() if k != 'per_batch'},
            'labels': str(AC.LABELS), 'labels_sha256': label_meta['outputs'][AC.LABELS.name], 'labels_meta_sha256': AC.sha256(AC.LABELS_META),
            'label_definition': {k: label_meta[k] for k in ('window_s_relative_to_t_grasp', 't_grasp', 'label_names', 'frame', 'block_order', 'nominal_from', 'normaliser')},
            'labelled_frames': {s: len(lab[s]['ids']) for s in lab}, 'ridge_baseline': str(AC.RIDGE), 'ridge_sha256': AC.sha256(AC.RIDGE),
            'ridge_validation_r2_y': ridge_r2_y, 'gate': gate_rule, 'gate_action': args.aux_gate_action,
            'head': f'per token: LayerNorm({width}) -> Dense({width}, {AJ.HIDDEN}) -> GELU(erf) -> Dense({AJ.HIDDEN}, {AJ.N_OUT}); '
                    'input suffix_out[:, -16:] of the zero-noise t=1 pass (= sample_actions(noise=0, num_steps=1) step 1); '
                    'all 16 tokens supervised with the frame label; evaluation = token mean. Separate pytree, own AdamW '
                    '(b1 .9, b2 .95, eps 1e-8, wd 1e-10), no clipping; not saved in the model checkpoints (aux_head/*.npz).',
            'head_params': count(head), 'loss': f'action + beta * Huber(delta={delta}) on normalised labels',
            'aux_batch': args.aux_batch, 'aux_sampler': f'numpy default_rng({args.aux_seed}).integers over the train labelled frames; '
                                                        f'augmentation key jax.random.key({args.aux_seed}) folded with the step',
            'head_lr': args.aux_head_lr, 'head_warmup': args.aux_head_warmup, 'prefit_steps': args.aux_prefit_steps,
            'prefit_lr': args.aux_prefit_lr, 'prefit_warmup': args.aux_prefit_warmup, 'prefit_batch': args.aux_prefit_batch,
            'seeds': {'aux': args.aux_seed, 'diag': args.aux_diag_seed}, 'after_prefit': {k: after[k] for k in ('val_r2_y', 'val_r2_x', 'train_r2_y', 'val_slope_y')},
            'leakage': 'head input = zero-noise t=1 suffix pass; the training x_t (contains future actions) never reaches the head',
        }

    np.savez(run / 'pi_normalization.npz', **data.q)
    write_json(run / 'config.json', {
        **vars(args), 'gpus': devices, 'native_config': repr(config), 'prompt': PROMPT, 'params': total, 'frozen': 0,
        'protocol_sha': (R / 'data_protocol.sha256').read_text().strip(),
        'tokenizer_sha256': data.tokenizer_sha, 'jax': jax.__version__,
        'code_sha256': {k: AC.sha256(p) for k, p in CODE_FILES.items()},
        'phase_features': None if phase is None else f'pi05_v3_phase.episode_features(mode={args.phase_input!r}) with the run action_scale; '
                          'appended after the 18 normalized state values, tokenized with them; rows = counters after the recorded commands before the frame',
        'phase_constants': None if phase is None else constants(),
        'cameras': dict(zip(M.IMAGE_KEYS, data.protocol['cameras'])),
        'train_windows': len(train_ids), 'padded_windows': len(padded_ids), 'transition_windows': int(is_transition.sum()),
        'transition_sampling_probability': float(weights[is_transition].sum()),
        'state_preprocessing': 'pi05_v2_state.transform; noise in normalized units, training only',
        'loss': 'Native flow matching, mean over 16 future steps and all 32 dimensions; native image augmentation.'
                + ('' if aux_info is None else ' Plus AUX-src auxiliary head loss (training only), see aux_src.'),
        'selection': 'Lowest validation normalized active MSE, 7 episodes x 16 fixed windows; no test evaluation.',
        'checkpoint_policy': 'Inference parameters only (EMA if enabled): ' + ('final step only (best step recorded, not saved).'
                             if args.checkpoints == 'final' else 'best validation step and final step.')
                             + ('' if aux_info is None else ' The AUX head is not part of them (aux_head/*.npz).'),
        'aux_src': aux_info, 'data_access': 'TrainValData: train + validation prepared arrays only; test split never opened',
        'tiny_cpu_test': TINY,
    })

    # The unmodified openpi train_step, jitted exactly as comparison_pi05_v3.py does (E1). Used by --aux-off and by the
    # beta == 0 split path (head_step on the pre-update parameters, then this program), so a beta = 0 run is E1's model
    # trajectory by construction.
    e1_train_step = jax.jit(functools.partial(official_train.train_step, config),
                            in_shardings=(rep, state_sharding, ds), out_shardings=(state_sharding, rep), donate_argnums=(1,))
    split_beta0 = False
    if aux:
        beta_ = aux_info['beta']
        split_beta0 = beta_ == 0
        if split_beta0:
            head_step_fn = jax.jit(functools.partial(AJ.head_step, head_tx, delta, state.model_def), donate_argnums=(3, 4))
        else:
            train_step = jax.jit(functools.partial(AJ.aux_train_step, config, beta_, delta, head_tx),
                                 in_shardings=(rep, rep, state_sharding, rep, rep, ds, ds, ds),
                                 out_shardings=(state_sharding, rep, rep, rep), donate_argnums=(2, 3, 4))
        head_opt = head_tx.init(head)
        aux_info['step_program'] = ('beta == 0: aux_jax.head_step (pre-update parameters, stop-gradient features) then the '
                                    'unmodified openpi train_step (E1 program)' if split_beta0 else
                                    'aux_jax.aux_train_step (fused: model grad of L_action + beta * L_aux, head grad of L_aux)')
        write_json(run / 'config.json', {**json.loads((run / 'config.json').read_text()), 'aux_src': aux_info})
    else:
        train_step = e1_train_step
    np_rng = np.random.default_rng(args.seed)

    @jax.jit
    def sample(params, sample_rng, observation):
        model = nnx.merge(state.model_def, params)
        model.eval()
        return model.sample_actions(sample_rng, observation, num_steps=10)

    def inference_params():
        return state.ema_params if state.ema_params is not None else state.params

    def eval_ids():
        ids = data.eval_ids('validation')
        return ids[:8] if TINY else ids

    def evaluate():
        ids = eval_ids()
        predictions, actions, states = [], [], []
        for offset in range(0, len(ids), 8):
            subset = ids[offset:offset + 8]
            observation, _ = make_batch(subset, train=False)
            predicted = np.asarray(sample(inference_params(), jax.random.key(100 + offset), jax.device_put(observation, ds)))[:, :, :18]
            predicted = predicted * data.q['action_scale'] + data.q['action_center']
            predicted[:, :, ~active] = data.norm['action_mean'][~active]
            predictions.append(predicted)
            actions.extend([data.items[e]['actions'][i:i + 16] for e, i in subset])
            states.extend([data.items[e]['state'][i] for e, i in subset])
        predicted, actions = np.concatenate(predictions), np.asarray(actions)
        assert np.isfinite(predicted).all()
        result = metrics(predicted, actions, np.asarray(states), data.norm)
        tr = np.ptp(actions[:, :, 15], axis=1) >= TRANSITION_M
        result['transition_gripper_mae'] = float(np.abs(predicted[tr][:, :, 15] - actions[tr][:, :, 15]).mean()) if tr.any() else None
        return result

    protected = set()

    def save_params(step, floor=DISK_FLOOR):
        if args.no_save:
            print('CHECKPOINT_SKIPPED_NO_SAVE', step, flush=True)
            return False
        target = run / 'checkpoints' / str(step) / 'params'
        if target.exists():
            return True
        if shutil.disk_usage(R).free < floor:
            print('CHECKPOINT_SKIPPED_LOW_DISK', step, flush=True)
            return False
        save_inference_params(target, inference_params(), model_config)
        return True

    best, best_step, losses, stopped_early, stop_reason = float('inf'), None, [], False, None
    loss = last_grad = float('nan')
    grad_key = 'grad_norm_total' if aux and aux_info['beta'] > 0 else 'grad_norm'
    aux_hist, clipped, over_control, step_checks, gate = [], 0, 0, {}, None
    compare_metrics = {}
    step = 0
    while step < args.steps:
        if time.time() >= deadline:
            stopped_early, stop_reason = True, 'deadline'
            print('DEADLINE_REACHED', step, flush=True)
            break
        step += 1
        ids = [train_ids[i] for i in (np_rng.choice(len(train_ids), size=args.batch_size, p=weights)
               if args.transition_weight != 1 else np_rng.integers(len(train_ids), size=args.batch_size))]
        batch = jax.device_put(make_batch(ids, train=True), ds)
        with sharding.set_mesh(mesh):
            if aux and split_beta0:
                ab, al = aux_batch_of(aux_np.integers(n_lab, size=args.aux_batch))
                # state.step is the step index train_step folds into rng; the head step uses the same index for aux_key.
                head, head_opt, hinfo = head_step_fn(state.params, aux_key, state.step, head, head_opt,
                                                     jax.device_put(ab, ds), jax.device_put(al, ds))
                state, info = e1_train_step(rng, state, batch)
                info = {**info, **hinfo}
            elif aux:
                ab, al = aux_batch_of(aux_np.integers(n_lab, size=args.aux_batch))
                state, head, head_opt, info = train_step(rng, aux_key, state, head, head_opt, batch,
                                                         jax.device_put(ab, ds), jax.device_put(al, ds))
            else:
                state, info = train_step(rng, state, batch)
        loss, last_grad = float(info['loss']), float(info['grad_norm'])
        assert np.isfinite(loss) and np.isfinite(last_grad)
        losses.append(loss)
        aux_step = None
        if aux:
            aux_step = {'aux_loss': float(info['aux_loss']), 'head_grad_norm': float(info['head_grad_norm'])}
            assert all(np.isfinite(v) for v in aux_step.values()), aux_step
            clipped += last_grad > 1.0
            aux_hist.append(aux_step['aux_loss'])
        if compare is not None and step in (1, 2) and step in compare['progress'] and (step == 1 or not aux or aux_info['beta'] == 0):
            ref = compare['progress'][step]['train_loss']
            rel = abs(loss - ref) / max(abs(ref), 1e-12)
            step_checks[step] = {'loss': loss, 'control_loss': ref, 'rel_diff': rel, 'bit_identical': loss == ref}
            print(f'STEP{step}_VS_CONTROL', json.dumps(step_checks[step]), flush=True)
            assert rel <= args.step1_rtol, f'step-{step} action loss differs from the control run (rel {rel}): batches/rng/initial parameters are not the same'
        if step <= 2 or step % 50 == 0:
            progress = {'step': step, 'train_loss': loss, grad_key: last_grad,
                        'learning_rate': float(schedule.create()(step - 1)), 'elapsed_seconds': time.monotonic() - start}
            if aux:
                progress.update({**aux_step, 'beta': aux_info['beta'], 'head_learning_rate': float(head_schedule(step - 1)),
                                 'clipped_steps': int(clipped)})
            with (run / 'progress.jsonl').open('a') as handle:
                handle.write(json.dumps(progress) + '\n')
            print('TRAIN', json.dumps(progress), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate()
            row = {'step': step, 'train_loss': float(np.mean(losses)), grad_key: last_grad,
                   'learning_rate': float(schedule.create()(step - 1)), **result,
                   'elapsed_seconds': time.monotonic() - start,
                   'device_memory': jax.devices()[0].memory_stats()}
            if aux:
                av = aux_validation(inference_params(), head)
                g = grad_norms(inference_params(), head, diag_sets[:1])
                diag = {'grad_action_shared': np.sqrt(g['action'][0][1]), 'grad_aux_shared_unweighted': np.sqrt(g['aux'][0][1]),
                        'grad_action_total': np.sqrt(g['action'][0][0])}
                diag['grad_ratio_beta_aux_over_action_shared'] = aux_info['beta'] * diag['grad_aux_shared_unweighted'] / max(diag['grad_action_shared'], 1e-30)
                row.update({'aux_train_loss': float(np.mean(aux_hist)) if aux_hist else None, 'clipped_steps': int(clipped),
                            **{k: av[k] for k in ('val_r2_y', 'val_r2_x', 'val_rmse_y_mm', 'val_slope_y', 'train_r2_y')}, **diag})
                aux_row(step, 'validation', {**av, **diag, 'aux_train_loss': row['aux_train_loss']})
                aux_hist = []
                if compare is not None:
                    compare_metrics.update({r['step']: r['normalized_active_mse'] for r in read_jsonl(compare['metrics_path'])})
                    ref = compare_metrics.get(step)
                    row['control_normalized_active_mse'] = ref
                    if step >= args.stop_from and ref is not None:
                        over_control = over_control + 1 if result['normalized_active_mse'] > args.stop_factor * ref else 0
                    row['consecutive_over_control'] = over_control
            with (run / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row, default=AC.json_default) + '\n')
            print('VALIDATION', json.dumps(row, default=AC.json_default), flush=True)
            losses = []
            if args.checkpoints == 'final':
                if result['normalized_active_mse'] < best:
                    best, best_step = result['normalized_active_mse'], step
            elif result['normalized_active_mse'] < best and save_params(step):
                if best_step is not None and best_step not in protected:
                    shutil.rmtree(run / 'checkpoints' / str(best_step))
                best, best_step = result['normalized_active_mse'], step
                write_json(run / 'best_metrics.json', row)
                if aux:
                    save_head('best', step)
            if aux and step == args.aux_gate_step:
                gate = AC.gate_decision(av['val_r2_y'], ridge_r2_y, gate_rule)
                gate.update({'step': step, 'head_validation': av['validation'], 'head_train_subset': av['train_subset'],
                             'ridge_baseline': str(AC.RIDGE), 'ridge_sha256': AC.sha256(AC.RIDGE), 'run': str(run)})
                write_json(run / f'gate_{step}.json', gate)
                save_head(f'step{step}', step)
                if args.aux_save_gate_params and save_params(step):
                    protected.add(step)
                    write_json(run / f'gate_{step}_metrics.json', row)
                print('AUX_GATE', json.dumps({k: gate[k] for k in ('passed', 'head_r2_y', 'ridge_r2_y', 'required_r2_y', 'step')}), flush=True)
                if not gate['passed'] and args.aux_gate_action == 'stop':
                    stopped_early, stop_reason = True, 'aux_gate_failed'
                    break
            if aux and compare is not None and over_control >= 2:
                stopped_early, stop_reason = True, 'stop_rule_vs_control'
                print('STOP_RULE', step, flush=True)
                break
    final = {'step': step, **evaluate(), 'elapsed_seconds': time.monotonic() - start}
    if aux:
        fa = aux_validation(inference_params(), head)
        final.update({k: fa[k] for k in ('val_r2_y', 'val_r2_x', 'val_rmse_y_mm', 'val_slope_y', 'train_r2_y')})
        save_head('final', step)
    final_saved = save_params(step, 20 * 1024**3) if args.checkpoints == 'final' else (step == best_step or save_params(step))
    if final_saved:
        write_json(run / 'final_metrics.json', final)
    write_json(run / 'complete.json', {'steps': step, 'planned_steps': args.steps, 'stopped_early': stopped_early,
        'stop_reason': stop_reason, 'final_checkpoint_saved': bool(final_saved), 'final_validation': final['normalized_active_mse'],
        'seconds': time.monotonic() - start, 'best_step': best_step, 'best_validation': best if np.isfinite(best) else None,
        'memory': jax.devices()[0].memory_stats(), 'final_loss': loss, f'final_{grad_key}': last_grad,
        'step_checks_vs_control': step_checks, 'aux_clipped_steps': int(clipped) if aux else None,
        'aux_gate': None if gate is None else {k: gate[k] for k in ('passed', 'head_r2_y', 'ridge_r2_y', 'required_r2_y', 'step')},
        'test_guard_checks': GUARD.checked})
    print('AUX_SRC_COMPLETE', args.name, flush=True)


if __name__ == '__main__':
    main()
