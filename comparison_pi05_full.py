"""Independent, finite, single-GPU full-parameter pi0.5 experiment.

Reuses the recorded Task3-2 input pipeline, not the LoRA model configuration.
No test-set evaluation, uploads, public endpoint changes, or automatic retries.
"""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.90')
from comparison_pi05 import (
    Data, R, PROMPT, DEADLINE, C, M, pi0_config, optimizer, sharding,
    weight_loaders, checkpoints, official_train, metrics, jax, nnx,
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


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


@jax.jit
def parameter_probes(params):
    # Small samples from every leaf; avoids copying the full 13-GB model to host.
    return jax.tree.map(lambda x: x.reshape(-1)[:32], params)


def probe_numpy(params):
    return {jax.tree_util.keystr(path): np.asarray(value).copy()
            for path, value in jax.tree_util.tree_flatten_with_path(parameter_probes(params))[0]}


def audit_updates(before, params, info, total, trainable, frozen):
    after = probe_numpy(params)
    groups = {key: {'sampled_leaves': 0, 'changed_leaves': 0, 'max_abs_change': 0.0}
              for key in ('language_backbone', 'action_expert', 'vision', 'other')}
    for key, old in before.items():
        group = ('vision' if 'img' in key else
                 'action_expert' if 'llm' in key and '_1' in key else
                 'language_backbone' if 'llm' in key else 'other')
        delta = float(np.max(np.abs(after[key].astype(np.float64) - old.astype(np.float64))))
        assert np.isfinite(delta)
        groups[group]['sampled_leaves'] += 1
        groups[group]['changed_leaves'] += int(delta > 0)
        groups[group]['max_abs_change'] = max(groups[group]['max_abs_change'], delta)
    assert total == trainable and frozen == 0
    assert all(groups[key]['max_abs_change'] > 0
               for key in ('language_backbone', 'action_expert', 'vision'))
    assert float(info['grad_norm']) > 0 and np.isfinite(float(info['grad_norm']))
    return {'passed': True, 'total_parameters': total, 'trainable_parameters': trainable,
            'frozen_parameters': frozen, 'grad_norm': float(info['grad_norm']),
            'loss': float(info['loss']), 'groups': groups,
            'scope': 'All parameters trainable; nonzero global gradient and sampled actual updates in language, action expert, and vision.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--peak-lr', type=float, default=1e-5)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    assert time.time() < DEADLINE, 'Finite experiment deadline already passed'
    assert jax.device_count() == 1, 'One independent GPU only'
    run = R / 'runs' / args.name
    run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    print('DATA_INITIALIZATION', flush=True)
    data = Data()
    model_config = pi0_config.Pi0Config(
        pi05=True, action_horizon=16, action_dim=32, max_token_len=128,
        discrete_state_input=True, paligemma_variant='gemma_2b',
        action_expert_variant='gemma_300m')
    assert model_config.get_freeze_filter() is nnx.Nothing
    # The full-FT pilot uses a conservative 1e-5 peak rather than copying LoRA's 5e-5.
    schedule = optimizer.CosineDecaySchedule(
        warmup_steps=args.warmup_steps, peak_lr=args.peak_lr,
        decay_steps=max(args.steps, args.warmup_steps + 1), decay_lr=args.peak_lr / 10)
    config = C.TrainConfig(
        name='tower_task3_2_full', exp_name=args.name, model=model_config,
        weight_loader=weight_loaders.CheckpointWeightLoader(str(R / 'pi05_base/params')),
        lr_schedule=schedule, freeze_filter=nnx.Nothing, ema_decay=None,
        seed=args.seed, batch_size=args.batch_size, num_train_steps=args.steps,
        wandb_enabled=False, fsdp_devices=1)
    jax.config.update('jax_compilation_cache_dir', str(R / 'jax-cache'))
    mesh = sharding.make_mesh(1)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng, init_rng = jax.random.split(jax.random.key(args.seed))
    print('INITIALIZING_FULL_PI05', flush=True)
    state, state_sharding = official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    total, trainable, frozen = count(state.params), count(state.params.filter(config.trainable_filter)), count(state.params.filter(config.freeze_filter))
    assert total == trainable and frozen == 0 and total > 3_000_000_000
    print('MODEL_READY', json.dumps({'params': total, 'trainable': trainable, 'frozen': frozen,
          'seconds': time.monotonic() - start}), flush=True)
    np.savez(run / 'pi_normalization.npz', **data.q)
    metadata = {
        **vars(args), 'native_config': repr(config), 'prompt': PROMPT,
        'params': total, 'trainable': trainable, 'frozen': frozen,
        'sources': json.loads((R / 'sources.json').read_text()),
        'protocol_sha': (R / 'data_protocol.sha256').read_text().strip(),
        'tokenizer_sha256': data.tokenizer_sha, 'jax': jax.__version__,
        'deadline_utc': datetime.fromtimestamp(DEADLINE, timezone.utc).isoformat(),
        'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'data_code_sha256': hashlib.sha256(Path(__file__).with_name('comparison_pi05.py').read_bytes()).hexdigest(),
        'cameras': dict(zip(M.IMAGE_KEYS, data.protocol['cameras'])),
        'normalization': 'Same train-only q01/q99 as LoRA; state clip; 18 action dimensions padded to 32; static actions zero.',
        'loss': 'Native flow matching, mean over 16 future steps and all 32 dimensions; native image augmentation.',
        'selection': 'Lowest validation normalized active MSE, 7 episodes x 16 fixed windows; no test evaluation.',
        'comparison_limits': 'Full FT pilot peak LR 1e-5/warmup100; prior LoRA used 5e-5/warmup50 and staged cosine continuation. Not a one-variable or equal-compute comparison.',
        'checkpoint_policy': 'Save only improving validation checkpoints, keep one complete optimizer+parameter checkpoint; preflight saves none.',
    }
    write_json(run / 'config.json', metadata)
    train_step = jax.jit(functools.partial(official_train.train_step, config),
        in_shardings=(rep, state_sharding, ds), out_shardings=(state_sharding, rep), donate_argnums=(1,))
    np_rng = np.random.default_rng(args.seed)
    before = probe_numpy(state.params)

    @jax.jit
    def sample(params, sample_rng, observation):
        model = nnx.merge(state.model_def, params)
        model.eval()
        return model.sample_actions(sample_rng, observation, num_steps=10)

    def evaluate():
        ids = data.eval_ids('validation')
        predictions, actions, states = [], [], []
        for offset in range(0, len(ids), 8):
            subset = ids[offset:offset + 8]
            observation, _ = data.batch(subset)
            predicted = np.asarray(sample(state.params, jax.random.key(100 + offset), jax.device_put(observation, ds)))[:, :, :18]
            predicted = predicted * data.q['action_scale'] + data.q['action_center']
            predicted[:, :, ~data.norm['active']] = data.norm['action_mean'][~data.norm['active']]
            predictions.append(predicted)
            actions.extend([data.items[e]['actions'][i:i + 16] for e, i in subset])
            states.extend([data.items[e]['state'][i] for e, i in subset])
        predicted = np.concatenate(predictions)
        assert np.isfinite(predicted).all()
        return metrics(predicted, np.asarray(actions), np.asarray(states), data.norm)

    manager = None
    if not args.preflight:
        manager, _ = checkpoints.initialize_checkpoint_dir(run / 'checkpoints', keep_period=None, overwrite=False, resume=False)
    best, losses, last_grad = float('inf'), [], None
    for step in range(1, args.steps + 1):
        assert time.time() < DEADLINE, 'Experiment deadline reached before next update'
        ids = [data.ids['train'][i] for i in np_rng.integers(len(data.ids['train']), size=args.batch_size)]
        batch = jax.device_put(data.batch(ids), ds)
        with sharding.set_mesh(mesh):
            state, info = train_step(rng, state, batch)
        loss, last_grad = float(info['loss']), float(info['grad_norm'])
        assert np.isfinite(loss) and np.isfinite(last_grad)
        losses.append(loss)
        if step == 1:
            update_audit = audit_updates(before, state.params, info, total, trainable, frozen)
            update_audit['memory'] = jax.devices()[0].memory_stats()
            write_json(run / 'parameter_update_audit.json', update_audit)
            print('FULL_PARAMETER_UPDATE_VERIFIED', json.dumps(update_audit), flush=True)
            del before
        if step <= 2 or step % 25 == 0:
            progress = {'step': step, 'train_loss': loss, 'grad_norm': last_grad,
                        'learning_rate': float(schedule.create()(step - 1)),
                        'elapsed_seconds': time.monotonic() - start}
            with (run / 'progress.jsonl').open('a') as handle:
                handle.write(json.dumps(progress) + '\n')
            print('TRAIN', json.dumps(progress), flush=True)
        if not args.preflight and (step in (1, 100) or step % 250 == 0 or step == args.steps):
            result = evaluate()
            row = {'step': step, 'train_loss': float(np.mean(losses)), 'grad_norm': last_grad,
                   'learning_rate': float(schedule.create()(step - 1)), **result,
                   'elapsed_seconds': time.monotonic() - start,
                   'device_memory': jax.devices()[0].memory_stats()}
            with (run / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row) + '\n')
            print('VALIDATION', json.dumps(row), flush=True)
            losses = []
            if result['normalized_active_mse'] < best:
                assert shutil.disk_usage(R).free > 75 * 1024**3, 'Keep disk headroom for full checkpoint'
                checkpoints.save_state(manager, state, data, step)
                manager.wait_until_finished()
                best = result['normalized_active_mse']
                write_json(run / 'best_metrics.json', row)
    if manager is not None:
        manager.wait_until_finished()
        manager.close()
    write_json(run / 'complete.json', {'steps': int(state.step), 'seconds': time.monotonic() - start,
        'preflight': args.preflight, 'best_validation': best if np.isfinite(best) else None,
        'memory': jax.devices()[0].memory_stats(), 'final_loss': loss, 'final_grad_norm': last_grad})
    print('FULL_PI05_COMPLETE', args.name, flush=True)


if __name__ == '__main__':
    main()
