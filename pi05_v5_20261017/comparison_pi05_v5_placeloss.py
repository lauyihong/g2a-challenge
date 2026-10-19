"""Task3-2 full pi0.5 fine-tuning, experiment E4 (2026-10-17): placement-phase loss weighting.

A copy of comparison_pi05_v4_place.py (E2) plus one option, --place-loss-weight W with --place-loss-phases (default
'place,release'). Instead of drawing placement windows more often (E2's --place-weight, which also shrinks the
approach/grasp share of every batch), the windows are drawn exactly as in E1 and the flow-matching loss of each of
the 16 target steps is weighted: w[b, t] = W if target frame i+t of the demonstration lies in one of the listed
official phases (beyond the recording the last frame's phase, the command is held), else 1. The step loss is
mean_{b,t}(w[b, t] * chunked_loss[b, t]) / c, with c the expected weight of one (window, step) under the sampling
distribution, so the expected loss scale (and the meaning of the learning rate) is that of E1.
The phase is the same verified comparison/prepared/<episode>/phase.npy as in E2 (checked against the raw HDF5
sim/task_phase); it only weights the training loss and is never a model input, so the served policy is unchanged.
--place-weight and --place-loss-weight cannot both differ from 1. With --place-loss-weight 1 the run is exactly
comparison_pi05_v4_place.py (same sampler, same batches, the unmodified openpi train_step). With W != 1 the
sampled windows and batches are still exactly E1's; only the train step is weighted_train_step below, a line-for-line
copy of openpi scripts/train.py train_step with the weighted loss. The frozen files it imports are not modified.
No test-set evaluation, uploads, public endpoint changes or automatic retries.
"""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.90')
os.environ.setdefault('TOWER_DEADLINE', '2099-01-01T00:00:00+00:00')  # this script enforces its own --deadline-utc
from comparison_pi05 import (
    Data, R, PROMPT, C, M, pi0_config, optimizer, sharding,
    weight_loaders, official_train, metrics, jax, nnx, tokenizer,
)
import argparse
import dataclasses
from datetime import datetime, timezone
import functools
import hashlib
import json
from pathlib import Path
import shutil
import time
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from pi05_v2_state import MODES, transform
from pi05_v3_phase import FEATURES, episode_features, constants

DISK_FLOOR = 80 * 1024**3
TRANSITION_M = .020  # recorded gripper width range within a chunk, same definition as validation_actions_20261012
RAW_DATA = R.parent / 'data/data/task3-2_vertical_stacking_2'   # official HDF5 the prepared episodes came from


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def verified_phases(prepared_phase, episodes):
    """Official phase names and per-10 Hz-frame phase codes {episode: int array}.

    prepared_phase: {episode: comparison/prepared/<episode>/phase.npy}. Every episode must satisfy
    phase.npy == HDF5 sim/task_phase[source_indices] and carry the same sim.attrs phase_names.
    """
    import h5py
    names, codes = None, {}
    for e in episodes:
        prepared = np.asarray(prepared_phase[e])
        rows = np.load(R / 'prepared' / e / 'source_indices.npy')
        with h5py.File(RAW_DATA / f'{e}.hdf5', 'r') as f:
            ep_names = json.loads(f['sim'].attrs['phase_names'])
            raw = f['sim/task_phase'][:][rows]
        assert names is None or ep_names == names, f'phase_names differ in {e}'
        names = ep_names
        assert len(rows) == len(prepared) and np.array_equal(raw, prepared), f'phase.npy is not sim/task_phase in {e}'
        assert prepared.min() >= 0 and prepared.max() < len(names)
        codes[e] = prepared.astype(np.int64)
    return names, codes


def window_phase_codes(codes, i):
    """Phases of the 16 target frames i..i+15; beyond the recording the last frame's phase (the command is held)."""
    return codes[np.minimum(np.arange(i, i + 16), len(codes) - 1)]


def phase_membership(ids, codes, n_phases):
    """[len(ids), n_phases] bool: window (e, i) has a target frame in that phase; and the phase of its first frame."""
    contains = np.zeros((len(ids), n_phases), bool)
    first = np.empty(len(ids), np.int64)
    for row, (e, i) in enumerate(ids):
        w = window_phase_codes(codes[e], i)
        contains[row, w] = True
        first[row] = w[0]
    return contains, first


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def steps_in_phases(ids, codes, loss_codes):
    """[len(ids), 16] bool: target frame i+t of window (e, i) is in loss_codes."""
    return np.stack([np.isin(window_phase_codes(codes[e], i), loss_codes) for e, i in ids])


def weighted_mean(chunked_loss, weights):
    """The E4 step loss; weights are already divided by c (the expected weight of one window step)."""
    return jnp.mean(weights * chunked_loss)


def weighted_train_step(config, rng, state, batch, weights):
    """openpi scripts/train.py train_step (same lines, same order, same rng), with jnp.mean(chunked_loss) replaced by
    weighted_mean(chunked_loss, weights). Also returns the unweighted mean (same forward pass) for comparison with E1;
    param_norm, which this trainer never reads, is left out."""
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return weighted_mean(chunked_loss, weights), jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, unweighted), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(new_state, ema_params=jax.tree.map(
            lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params))
    return new_state, {'loss': loss, 'grad_norm': optax.global_norm(grads), 'unweighted_loss': unweighted}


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
    parser.add_argument('--phase-input', choices=['none', 'counters', 'events'], default='none',
                        help="'events' (gripper-event clock and release count) supersedes 'counters' (still count), "
                             'which cannot accumulate on model commands at inference')
    parser.add_argument('--checkpoints', choices=['best_and_final', 'final'], default='best_and_final',
                        help="'final' saves only the last parameters (12 GB instead of 24 GB), e.g. for a seed-noise run")
    parser.add_argument('--transition-weight', type=float, default=1.0)
    parser.add_argument('--place-weight', type=float, default=1.0,
                        help='sampling weight of a placement window relative to a normal window (1 = comparison_pi05_v3.py)')
    parser.add_argument('--place-phases', default='place,release',
                        help='comma-separated official sim/task_phase names; a window is a placement window if any of its '
                             '16 target frames is in one of them')
    parser.add_argument('--place-loss-weight', type=float, default=1.0,
                        help='loss weight of a target step whose frame is in --place-loss-phases, relative to other steps '
                             '(1 = comparison_pi05_v4_place.py)')
    parser.add_argument('--place-loss-phases', default='place,release',
                        help='comma-separated official sim/task_phase names whose target steps get --place-loss-weight')
    parser.add_argument('--pad-end', type=int, default=0,
                        help='append this many "stay" frames to every training demonstration (last image, state and command '
                             'repeated); the demonstrations end ~10 s after the second release, so the policy never saw what to do '
                             'after finishing')
    parser.add_argument('--pad-stride', type=int, default=5, help='training windows start every this many padded frames')
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--deadline-utc', required=True)
    parser.add_argument('--init-params', default=str(R / 'pi05_base/params'),
                        help='parameter directory to start from; default is the pi0.5 base model')
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline_utc).timestamp()
    assert time.time() < deadline, 'Deadline already passed'
    # Several visible GPUs = data parallel (batch split evenly, parameters replicated), as in openpi's own trainer.
    devices = jax.device_count()
    assert args.batch_size % devices == 0 and 8 % devices == 0, 'Batch and evaluation batch must split evenly across GPUs'
    assert args.state_noise == 0 or args.state_mode == 'robust'
    assert np.isfinite(args.place_weight) and args.place_weight > 0, '--place-weight must be positive'
    assert np.isfinite(args.place_loss_weight) and args.place_loss_weight > 0, '--place-loss-weight must be positive'
    assert args.place_weight == 1 or args.place_loss_weight == 1, 'Weight placement by sampling or by loss, not both'
    run = R / 'runs' / args.name
    run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    data = Data()
    active = data.norm['active']
    tok = tokenizer.PaligemmaTokenizer(max_len=128)
    noise_rng = np.random.default_rng(args.seed + 1)
    n_of = {e: len(item['state']) for e, item in data.items.items()}

    def frame(e, i):
        """Padded frames (i >= length) repeat the last recorded image and state."""
        return min(i, n_of[e] - 1)

    def window(e, i):
        """16 commands from frame i; beyond the recording the last recorded command is held."""
        if i + 16 <= n_of[e]:
            return data.items[e]['actions'][i:i + 16]
        return np.asarray(data.items[e]['actions'])[np.minimum(np.arange(i, i + 16), n_of[e] - 1)]

    def padded_actions(item):
        a = np.asarray(item['actions'])
        return np.concatenate([a, np.repeat(a[-1:], args.pad_end, axis=0)]) if args.pad_end else a

    # Row i of an episode's features = counters after the recorded commands 0..i-1 (what the server knows at step i).
    phase = ({e: episode_features(padded_actions(item), data.q['action_scale'], args.phase_input) for e, item in data.items.items()}
             if args.phase_input != 'none' else None)

    def make_batch(ids, train):
        images = np.stack([data.items[e]['images'][frame(e, i)] for e, i in ids])
        state = np.stack([data.items[e]['state'][frame(e, i)] for e, i in ids])
        actions = np.stack([window(e, i) for e, i in ids])
        st = np.clip((state - data.q['state_center']) / data.q['state_scale'], -1, 1)
        noise = None
        if train and args.state_noise > 0:
            noise = noise_rng.normal(0, args.state_noise, size=(len(ids), int(active.sum()))).astype(np.float32)
        st = transform(st, args.state_mode, active, noise)
        if phase is not None:
            st = np.concatenate([st, np.stack([phase[e][i] for e, i in ids])], axis=1).astype(np.float32)
        tokens, masks = zip(*(tok.tokenize(PROMPT, s) for s in st))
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

    # With the recorded state this must be exactly the frozen recipe's batch.
    probe_ids = data.ids['train'][:3] + data.ids['train'][-3:]
    if args.state_mode == 'recorded' and phase is None:
        old_ob, old_ac = data.batch(probe_ids)
        new_ob, new_ac = make_batch(probe_ids, train=True)
        assert np.array_equal(old_ac, new_ac) and np.array_equal(old_ob.state, new_ob.state)
        assert np.array_equal(old_ob.tokenized_prompt, new_ob.tokenized_prompt)
        assert np.array_equal(old_ob.tokenized_prompt_mask, new_ob.tokenized_prompt_mask)
    elif phase is not None:
        # Same batch as v2 except the two appended counters and the longer state text.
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
        assert args.state_mode != 'none' or len({tuple(t) for t in np.asarray(ob.tokenized_prompt)}) == 1

    train_ids = list(data.ids['train'])
    padded_ids = [(e, i) for e in data.protocol['split']['train'] for i in range(n_of[e] - 15, n_of[e] - 15 + args.pad_end, args.pad_stride)]
    if padded_ids:
        assert args.phase_input == 'events', 'Padding only makes sense with an input that tells "finished" from "start"'
        ob, ac = make_batch(padded_ids[-2:], train=False)
        held = np.asarray(data.items[padded_ids[-1][0]]['actions'][-1])
        assert np.allclose(np.asarray(ac)[-1, :, :18][:, active], ((held - data.q['action_center']) / data.q['action_scale'])[active])
        assert np.asarray(ob.state)[-1, 19] == 1.0, 'padded frames must carry the release count 2'
        train_ids += padded_ids
    is_transition = np.array([np.ptp(window(e, i)[:, 15]) >= TRANSITION_M for e, i in train_ids])
    weights = np.where(is_transition, args.transition_weight, 1.0)

    # Placement windows (the one change against comparison_pi05_v3.py). The phase only selects training windows.
    place_names = [p.strip() for p in args.place_phases.split(',') if p.strip()]
    phase_names, phase_codes = verified_phases(
        {e: data.items[e]['phase'] for e in data.items},
        data.protocol['split']['train'] + data.protocol['split']['validation'])
    assert place_names and all(p in phase_names for p in place_names), f'--place-phases must be among {phase_names}'
    place_codes = [phase_names.index(p) for p in place_names]
    assert all(len(phase_codes[e]) == n_of[e] for e in phase_codes)
    contains, first_phase = phase_membership(train_ids, phase_codes, len(phase_names))
    is_place = contains[:, place_codes].any(1)
    if args.place_weight != 1:
        weights = weights * np.where(is_place, args.place_weight, 1.0)
    weights = weights / weights.sum()
    weighted = args.transition_weight != 1 or args.place_weight != 1   # False: uniform integers draw, exactly as v3
    place_info = {
        'place_phase_codes': dict(zip(place_names, place_codes)),
        'place_phase_source': 'comparison/prepared/<episode>/phase.npy, checked equal to the raw HDF5 sim/task_phase at '
                              'source_indices for all training and validation episodes; names from sim.attrs phase_names',
        'place_window_rule': 'window = 16 target commands from frame i; placement window if any target frame i..i+15 '
                             '(held last frame beyond the recording) is in --place-phases',
        'place_windows': int(is_place.sum()),
        'place_window_fraction': float(is_place.mean()),
        'place_sampling_probability': float(weights[is_place].sum()),
        'place_window_relative_probability': float(args.place_weight),
        'expected_place_windows_per_batch': float(weights[is_place].sum() * args.batch_size),
        'place_and_transition_windows': int((is_place & is_transition).sum()),
        'sampling': 'numpy Generator.choice with p=weights' if weighted else 'numpy Generator.integers (uniform; v3 path)',
        'phase_window_counts': {name: {
            'windows_containing': int(contains[:, k].sum()),
            'windows_starting_in': int((first_phase == k).sum()),
            'sampling_probability_containing': float(weights[contains[:, k]].sum())}
            for k, name in enumerate(phase_names)},
    }
    print('PLACE_WEIGHTING', json.dumps({'train_windows': len(train_ids), 'transition_windows': int(is_transition.sum()),
          'transition_sampling_probability': float(weights[is_transition].sum()), **place_info}), flush=True)

    # Loss weights per target step (the one change against comparison_pi05_v4_place.py). Sampling is untouched.
    loss_names = [p.strip() for p in args.place_loss_phases.split(',') if p.strip()]
    assert loss_names and all(p in phase_names for p in loss_names), f'--place-loss-phases must be among {phase_names}'
    loss_codes = [phase_names.index(p) for p in loss_names]
    loss_weighted = args.place_loss_weight != 1
    in_loss_phase = steps_in_phases(train_ids, phase_codes, loss_codes)
    raw_step_w = np.where(in_loss_phase, args.place_loss_weight, 1.0)
    c = float(weights @ raw_step_w.mean(1))   # expected weight of one (window, step) under the sampling distribution
    step_w = (raw_step_w / c).astype(np.float32)
    step_share = float(weights @ in_loss_phase.mean(1))
    place_loss_info = {
        'place_loss_weight': float(args.place_loss_weight),
        'place_loss_phase_codes': dict(zip(loss_names, loss_codes)),
        'place_loss_rule': 'w[b, t] = W if target frame i+t (held last frame beyond the recording) is in --place-loss-phases, '
                           'else 1; step loss = mean(w * chunked_loss) / c',
        'place_loss_normalizer_c': c,
        'place_loss_step_share': step_share,   # expected share of (window, step) pairs in the listed phases
        'place_loss_weight_share': float(weights @ (raw_step_w * in_loss_phase).mean(1)) / c,
        'place_loss_windows_with_any_weighted_step': int(in_loss_phase.any(1).sum()),
        'train_step': 'weighted_train_step (comparison_pi05_v5_placeloss.py)' if loss_weighted
                      else 'openpi scripts/train.py train_step (unmodified)',
    }
    print('PLACE_LOSS_WEIGHTING', json.dumps(place_loss_info), flush=True)

    model_config = pi0_config.Pi0Config(
        pi05=True, action_horizon=16, action_dim=32, max_token_len=128,
        discrete_state_input=True, paligemma_variant='gemma_2b',
        action_expert_variant='gemma_300m')
    assert model_config.get_freeze_filter() is nnx.Nothing
    schedule = optimizer.CosineDecaySchedule(
        warmup_steps=args.warmup_steps, peak_lr=args.peak_lr,
        decay_steps=max(args.steps, args.warmup_steps + 1), decay_lr=args.peak_lr / 10)
    config = C.TrainConfig(
        name='tower_task3_2_full_v2', exp_name=args.name, model=model_config,
        weight_loader=weight_loaders.CheckpointWeightLoader(args.init_params),
        lr_schedule=schedule, freeze_filter=nnx.Nothing, ema_decay=args.ema or None,
        seed=args.seed, batch_size=args.batch_size, num_train_steps=args.steps,
        wandb_enabled=False, fsdp_devices=1)
    jax.config.update('jax_compilation_cache_dir', str(R / 'jax-cache'))
    mesh = sharding.make_mesh(1)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng, init_rng = jax.random.split(jax.random.key(args.seed))
    state, state_sharding = official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    total, trainable = count(state.params), count(state.params.filter(config.trainable_filter))
    assert total == trainable and total > 3_000_000_000
    print('MODEL_READY', json.dumps({'params': total, 'seconds': time.monotonic() - start}), flush=True)
    np.savez(run / 'pi_normalization.npz', **data.q)
    write_json(run / 'config.json', {
        **vars(args), 'gpus': devices, 'native_config': repr(config), 'prompt': PROMPT, 'params': total, 'frozen': 0,
        'protocol_sha': (R / 'data_protocol.sha256').read_text().strip(),
        'tokenizer_sha256': data.tokenizer_sha, 'jax': jax.__version__,
        'code_sha256': {p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                        for p in ['comparison_pi05_v5_placeloss.py', 'pi05_v2_state.py', 'pi05_v3_phase.py', 'comparison_pi05.py']},
        'parent_trainer_sha256': {p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                                  for p in ['comparison_pi05_v4_place.py', 'comparison_pi05_v3.py']},
        'phase_features': None if phase is None else f'pi05_v3_phase.episode_features(mode={args.phase_input!r}) with the run action_scale; '
                          'appended after the 18 normalized state values, tokenized with them; rows = counters after the recorded commands before the frame',
        'phase_constants': None if phase is None else constants(),
        'cameras': dict(zip(M.IMAGE_KEYS, data.protocol['cameras'])),
        'train_windows': len(train_ids), 'padded_windows': len(padded_ids), 'transition_windows': int(is_transition.sum()),
        'transition_sampling_probability': float(weights[is_transition].sum()),
        **place_info,
        **place_loss_info,
        'state_preprocessing': 'pi05_v2_state.transform; noise in normalized units, training only',
        'loss': ('Native flow matching per step (mean over all 32 dimensions), weighted mean over the 16 future steps '
                 '(place_loss_rule); native image augmentation.' if loss_weighted else
                 'Native flow matching, mean over 16 future steps and all 32 dimensions; native image augmentation.'),
        'selection': 'Lowest validation normalized active MSE, 7 episodes x 16 fixed windows; no test evaluation.',
        'checkpoint_policy': 'Inference parameters only (EMA if enabled): ' + ('final step only (best step recorded, not saved).'
                             if args.checkpoints == 'final' else 'best validation step and final step.'),
    })
    if loss_weighted:
        train_step = jax.jit(functools.partial(weighted_train_step, config),
            in_shardings=(rep, state_sharding, ds, ds), out_shardings=(state_sharding, rep), donate_argnums=(1,))
    else:
        train_step = jax.jit(functools.partial(official_train.train_step, config),
            in_shardings=(rep, state_sharding, ds), out_shardings=(state_sharding, rep), donate_argnums=(1,))
    np_rng = np.random.default_rng(args.seed)

    @jax.jit
    def sample(params, sample_rng, observation):
        model = nnx.merge(state.model_def, params)
        model.eval()
        return model.sample_actions(sample_rng, observation, num_steps=10)

    def inference_params():
        return state.ema_params if state.ema_params is not None else state.params

    def evaluate():
        ids = data.eval_ids('validation')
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
        result['transition_gripper_mae'] = float(np.abs(predicted[tr][:, :, 15] - actions[tr][:, :, 15]).mean())
        # Diagnostics added in v4 (not used for selection): the same metrics on the validation placement windows.
        pv = phase_membership(ids, phase_codes, len(phase_names))[0][:, place_codes].any(1)
        result['place_eval_windows'] = int(pv.sum())
        if pv.any():
            sub = metrics(predicted[pv], actions[pv], np.asarray(states)[pv], data.norm)
            result.update({f'place_{k}': sub[k] for k in ('normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae')})
        return result

    def save_params(step, floor=DISK_FLOOR):
        if shutil.disk_usage(R).free < floor:
            print('CHECKPOINT_SKIPPED_LOW_DISK', step, flush=True)
            return False
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(run / 'checkpoints' / str(step) / 'params', {'params': inference_params().to_pure_dict()})
        return True

    best, best_step, losses, stopped_early = float('inf'), None, [], False
    loss = last_grad = float('nan')
    step = 0
    while step < args.steps:
        if time.time() >= deadline:
            stopped_early = True
            print('DEADLINE_REACHED', step, flush=True)
            break
        step += 1
        drawn = (np_rng.choice(len(train_ids), size=args.batch_size, p=weights)
                 if weighted else np_rng.integers(len(train_ids), size=args.batch_size))
        ids = [train_ids[i] for i in drawn]
        batch = jax.device_put(make_batch(ids, train=True), ds)
        with sharding.set_mesh(mesh):
            if loss_weighted:
                state, info = train_step(rng, state, batch, jax.device_put(step_w[drawn], ds))
            else:
                state, info = train_step(rng, state, batch)
        loss, last_grad = float(info['loss']), float(info['grad_norm'])
        assert np.isfinite(loss) and np.isfinite(last_grad)
        losses.append(loss)
        if step <= 2 or step % 50 == 0:
            progress = {'step': step, 'train_loss': loss, 'grad_norm': last_grad,
                        'learning_rate': float(schedule.create()(step - 1)),
                        'elapsed_seconds': time.monotonic() - start}
            if loss_weighted:
                progress.update({'unweighted_train_loss': float(info['unweighted_loss']),
                                 'batch_mean_loss_weight': float(step_w[drawn].mean())})
            with (run / 'progress.jsonl').open('a') as handle:
                handle.write(json.dumps(progress) + '\n')
            print('TRAIN', json.dumps(progress), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate()
            row = {'step': step, 'train_loss': float(np.mean(losses)), 'grad_norm': last_grad,
                   'learning_rate': float(schedule.create()(step - 1)), **result,
                   'elapsed_seconds': time.monotonic() - start,
                   'device_memory': jax.devices()[0].memory_stats()}
            with (run / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row) + '\n')
            print('VALIDATION', json.dumps(row), flush=True)
            losses = []
            if args.checkpoints == 'final':
                if result['normalized_active_mse'] < best:  # recorded only; the final parameters are saved after the loop
                    best, best_step = result['normalized_active_mse'], step
            elif result['normalized_active_mse'] < best and save_params(step):
                if best_step is not None:
                    shutil.rmtree(run / 'checkpoints' / str(best_step))
                best, best_step = result['normalized_active_mse'], step
                write_json(run / 'best_metrics.json', row)
    # Final parameters are kept as well: the lowest validation loss is not assumed to be the best closed-loop policy.
    final = {'step': step, **evaluate(), 'elapsed_seconds': time.monotonic() - start}
    # A final-only run has nothing else to keep, so its single save uses a lower floor (20 GiB) than intermediate saves.
    final_saved = save_params(step, 20 * 1024**3) if args.checkpoints == 'final' else (step == best_step or save_params(step))
    if final_saved:
        write_json(run / 'final_metrics.json', final)
    write_json(run / 'complete.json', {'steps': step, 'planned_steps': args.steps, 'stopped_early': stopped_early,
        'final_checkpoint_saved': bool(final_saved), 'final_validation': final['normalized_active_mse'],
        'seconds': time.monotonic() - start, 'best_step': best_step, 'best_validation': best if np.isfinite(best) else None,
        'memory': jax.devices()[0].memory_stats(), 'final_loss': loss, 'final_grad_norm': last_grad})
    print('PI05_V2_COMPLETE', args.name, flush=True)


if __name__ == '__main__':
    main()
