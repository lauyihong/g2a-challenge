"""Task3-2 full pi0.5 fine-tuning, second recipe family (2026-10-13). Finite, local only; one or several GPUs per run.

Same split, images, normalization, loss and augmentation as comparison_pi05_full.py. New options:
state preprocessing, state noise, grasp-transition oversampling, EMA, parameter-only checkpoints and
a graceful deadline. The frozen files it imports are not modified. No test-set evaluation, uploads,
public endpoint changes or automatic retries.
"""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.90')
os.environ.setdefault('TOWER_DEADLINE', '2099-01-01T00:00:00+00:00')  # this script enforces its own --deadline-utc
from comparison_pi05 import (
    Data, R, PROMPT, C, M, pi0_config, optimizer, sharding,
    weight_loaders, official_train, metrics, jax, nnx, tokenizer,
)
import argparse
from datetime import datetime, timezone
import functools
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
import orbax.checkpoint as ocp
from pi05_v2_state import MODES, transform

DISK_FLOOR = 80 * 1024**3
TRANSITION_M = .020  # recorded gripper width range within a chunk, same definition as validation_actions_20261012


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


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
    parser.add_argument('--transition-weight', type=float, default=1.0)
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
    run = R / 'runs' / args.name
    run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    data = Data()
    active = data.norm['active']
    tok = tokenizer.PaligemmaTokenizer(max_len=128)
    noise_rng = np.random.default_rng(args.seed + 1)

    def make_batch(ids, train):
        images = np.stack([data.items[e]['images'][i] for e, i in ids])
        state = np.stack([data.items[e]['state'][i] for e, i in ids])
        actions = np.stack([data.items[e]['actions'][i:i + 16] for e, i in ids])
        st = np.clip((state - data.q['state_center']) / data.q['state_scale'], -1, 1)
        noise = None
        if train and args.state_noise > 0:
            noise = noise_rng.normal(0, args.state_noise, size=(len(ids), int(active.sum()))).astype(np.float32)
        st = transform(st, args.state_mode, active, noise)
        tokens, masks = zip(*(tok.tokenize(PROMPT, s) for s in st))
        assert max(np.count_nonzero(m) for m in masks) < 128, 'Prompt/state truncation'
        ac = (actions - data.q['action_center']) / data.q['action_scale']
        ac[:, :, ~active] = 0
        ob = M.Observation.from_dict({
            'image': {k: images[:, i] for i, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(len(ids), bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, 14))),
            'tokenized_prompt': np.array(tokens, dtype=np.int32),
            'tokenized_prompt_mask': np.array(masks, dtype=bool)})
        return ob, np.pad(ac, ((0, 0), (0, 0), (0, 14))).astype('float32')

    # With the recorded state this must be exactly the frozen recipe's batch.
    probe_ids = data.ids['train'][:3] + data.ids['train'][-3:]
    if args.state_mode == 'recorded':
        old_ob, old_ac = data.batch(probe_ids)
        new_ob, new_ac = make_batch(probe_ids, train=True)
        assert np.array_equal(old_ac, new_ac) and np.array_equal(old_ob.state, new_ob.state)
        assert np.array_equal(old_ob.tokenized_prompt, new_ob.tokenized_prompt)
        assert np.array_equal(old_ob.tokenized_prompt_mask, new_ob.tokenized_prompt_mask)
    else:
        ob, _ = make_batch(probe_ids, train=False)
        assert np.all(np.asarray(ob.state)[:, :18][:, ~active] == 0)
        assert args.state_mode != 'none' or len({tuple(t) for t in np.asarray(ob.tokenized_prompt)}) == 1

    train_ids = data.ids['train']
    is_transition = np.array([np.ptp(data.items[e]['actions'][i:i + 16, 15]) >= TRANSITION_M for e, i in train_ids])
    weights = np.where(is_transition, args.transition_weight, 1.0)
    weights = weights / weights.sum()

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
                        for p in ['comparison_pi05_v2.py', 'pi05_v2_state.py', 'comparison_pi05.py']},
        'cameras': dict(zip(M.IMAGE_KEYS, data.protocol['cameras'])),
        'train_windows': len(train_ids), 'transition_windows': int(is_transition.sum()),
        'transition_sampling_probability': float(weights[is_transition].sum()),
        'state_preprocessing': 'pi05_v2_state.transform; noise in normalized units, training only',
        'loss': 'Native flow matching, mean over 16 future steps and all 32 dimensions; native image augmentation.',
        'selection': 'Lowest validation normalized active MSE, 7 episodes x 16 fixed windows; no test evaluation.',
        'checkpoint_policy': 'Inference parameters only (EMA if enabled): best validation step and final step.',
    })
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
        return result

    def save_params(step):
        if shutil.disk_usage(R).free < DISK_FLOOR:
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
        ids = [train_ids[i] for i in (np_rng.choice(len(train_ids), size=args.batch_size, p=weights)
               if args.transition_weight != 1 else np_rng.integers(len(train_ids), size=args.batch_size))]
        batch = jax.device_put(make_batch(ids, train=True), ds)
        with sharding.set_mesh(mesh):
            state, info = train_step(rng, state, batch)
        loss, last_grad = float(info['loss']), float(info['grad_norm'])
        assert np.isfinite(loss) and np.isfinite(last_grad)
        losses.append(loss)
        if step <= 2 or step % 50 == 0:
            progress = {'step': step, 'train_loss': loss, 'grad_norm': last_grad,
                        'learning_rate': float(schedule.create()(step - 1)),
                        'elapsed_seconds': time.monotonic() - start}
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
            if result['normalized_active_mse'] < best and save_params(step):
                if best_step is not None:
                    shutil.rmtree(run / 'checkpoints' / str(best_step))
                best, best_step = result['normalized_active_mse'], step
                write_json(run / 'best_metrics.json', row)
    # Final parameters are kept as well: the lowest validation loss is not assumed to be the best closed-loop policy.
    final = {'step': step, **evaluate(), 'elapsed_seconds': time.monotonic() - start}
    final_saved = step == best_step or save_params(step)
    if final_saved:
        write_json(run / 'final_metrics.json', final)
    write_json(run / 'complete.json', {'steps': step, 'planned_steps': args.steps, 'stopped_early': stopped_early,
        'final_checkpoint_saved': bool(final_saved), 'final_validation': final['normalized_active_mse'],
        'seconds': time.monotonic() - start, 'best_step': best_step, 'best_validation': best if np.isfinite(best) else None,
        'memory': jax.devices()[0].memory_stats(), 'final_loss': loss, 'final_grad_norm': last_grad})
    print('PI05_V2_COMPLETE', args.name, flush=True)


if __name__ == '__main__':
    main()
