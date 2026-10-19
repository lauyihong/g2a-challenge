"""Task3-2 full pi0.5 fine-tuning, experiment E3 (2026-10-15): Spatial Forcing auxiliary alignment loss.

A copy of comparison_pi05_v3.py plus one option, --sf-weight W (with --sf-layer and the projector settings below;
design: evaluation/pi05_v4_20261015/E3_SPATIAL_FORCING_DESIGN.md). During training only, the PaliGemma residual
stream after --sf-layer of its 18 blocks at the 768 image tokens goes through a projector (LayerNorm + 2-layer MLP)
and is aligned by cosine similarity with frozen VGGT-1B features of the same frame (precomputed by
evaluation/pi05_v4_20261015/sf_vggt_features.py; the base-camera target grid follows that step's openpi
crop/resize/rotate augmentation). Loss = action loss + W * alignment loss. The projector is held next to the openpi
train state with its own AdamW (projector lr schedule, optional projector-only pre-fit on frozen features with its own
RNG): batches, augmentation, noise and time samples are exactly those of comparison_pi05_v3.py for the same seed, the
model optimizer (including its gradient clipping) sees only the model gradient, and the saved checkpoints are the
inference parameters in the v3 format WITHOUT the projector, so existing servers load them unchanged (the projector is
saved separately under sf_projector/ for analysis). With --sf-weight 0 the run is exactly comparison_pi05_v3.py
(the same openpi train step, no features read). The frozen files it imports are not modified. No test-set
evaluation, uploads, public endpoint changes or automatic retries.
With --sf-weight > 0 the per-step gradient norm is written as 'grad_norm_total' (model gradient of action + W * align,
the quantity openpi's clip_by_global_norm sees), never as 'grad_norm', which in E1/E2/G42 is the action-only norm;
the action-only norm of an SF run is the diagnostics field 'grad_action_norm' (fixed batch, every validation).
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
import sys
import time
import numpy as np
import orbax.checkpoint as ocp
from pi05_v2_state import MODES, transform
from pi05_v3_phase import FEATURES, episode_features, constants

SF_DIR = Path(__file__).resolve().parent / 'evaluation' / 'pi05_v4_20261015'
sys.path.insert(0, str(SF_DIR))

DISK_FLOOR = 80 * 1024**3
TRANSITION_M = .020  # recorded gripper width range within a chunk, same definition as validation_actions_20261012
# CPU smoke test only (test_sf_cpu.py): openpi 'dummy' Gemma sizes, random init, short validation, synthetic features.
TINY = os.environ.get('SF_TINY_TEST') == '1'
# Hyperparameters that must equal the control run (--sf-compare-run) so that SF is the only difference.
CONTROL_KEYS = ['seed', 'steps', 'batch_size', 'peak_lr', 'warmup_steps', 'ema', 'state_mode', 'state_noise', 'phase_input',
                'checkpoints', 'transition_weight', 'pad_end', 'pad_stride', 'eval_every', 'init_params']


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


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
    parser.add_argument('--pad-end', type=int, default=0,
                        help='append this many "stay" frames to every training demonstration (last image, state and command '
                             'repeated); the demonstrations end ~10 s after the second release, so the policy never saw what to do '
                             'after finishing')
    parser.add_argument('--pad-stride', type=int, default=5, help='training windows start every this many padded frames')
    parser.add_argument('--eval-every', type=int, default=500)
    parser.add_argument('--deadline-utc', required=True)
    parser.add_argument('--init-params', default=str(R / 'pi05_base/params'),
                        help='parameter directory to start from; default is the pi0.5 base model')
    # ---- E3 Spatial Forcing ----
    parser.add_argument('--sf-weight', '--sf-alpha', dest='sf_weight', type=float, default=0.0,
                        help='weight of the alignment loss; 0 = comparison_pi05_v3.py exactly')
    parser.add_argument('--sf-layer', type=int, default=12, help='align the residual stream after this many PaliGemma blocks')
    parser.add_argument('--sf-features', default=str(SF_DIR / 'vggt_features'), help='complete store from sf_vggt_features.py')
    parser.add_argument('--sf-tap', choices=['auto', 'split', 'separate'], default='auto',
                        help="'split': two scans, no extra compute; 'separate': extra prefix pass; 'auto': split if the "
                             'startup equivalence check passes, else separate')
    parser.add_argument('--sf-proj-lr', type=float, default=2.5e-5, help='projector peak lr (cosine to 1/10, own AdamW, no clip)')
    parser.add_argument('--sf-proj-warmup', type=int, default=100)
    parser.add_argument('--sf-prefit-steps', type=int, default=1000, help='projector-only steps on frozen features before training')
    parser.add_argument('--sf-prefit-lr', type=float, default=1e-4)
    parser.add_argument('--sf-prefit-warmup', type=int, default=50)
    parser.add_argument('--sf-prefit-seed', type=int, default=4242, help='RNG of the pre-fit batches and projector init')
    parser.add_argument('--sf-diag-seed', type=int, default=4343, help='RNG of the fixed gradient-diagnostic batch')
    parser.add_argument('--sf-compare-run', default=None,
                        help='control run name (E1): its hyperparameters must match, its step-1 loss must be reproduced, '
                             'and its validation curve is the reference of the stop rule')
    parser.add_argument('--sf-compare-ignore', default='', help='comma-separated CONTROL_KEYS allowed to differ (preflight)')
    parser.add_argument('--sf-step1-rtol', type=float, default=0.05)
    parser.add_argument('--sf-stop-factor', type=float, default=2.0)
    parser.add_argument('--sf-stop-from', type=int, default=1000)
    parser.add_argument('--runs-dir', default=str(R / 'runs'))
    parser.add_argument('--no-save', action='store_true', help='tests only: never write parameter checkpoints')
    args = parser.parse_args()
    deadline = datetime.fromisoformat(args.deadline_utc).timestamp()
    assert time.time() < deadline, 'Deadline already passed'
    # Several visible GPUs = data parallel (batch split evenly, parameters replicated), as in openpi's own trainer.
    devices = jax.device_count()
    assert args.batch_size % devices == 0 and 8 % devices == 0, 'Batch and evaluation batch must split evenly across GPUs'
    assert args.state_noise == 0 or args.state_mode == 'robust'
    sf = args.sf_weight > 0
    assert args.sf_weight >= 0
    if sf:
        assert devices == 1, 'E3 is a single-GPU run'
    run = Path(args.runs_dir) / args.name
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
    weights = weights / weights.sum()

    model_config = pi0_config.Pi0Config(
        pi05=True, action_horizon=16, action_dim=32, max_token_len=128,
        discrete_state_input=True, paligemma_variant='dummy' if TINY else 'gemma_2b',
        action_expert_variant='dummy' if TINY else 'gemma_300m')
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
    jax.config.update('jax_compilation_cache_dir', str((SF_DIR / 'tmp' / 'jax-cache-cpu-test') if TINY else (R / 'jax-cache')))
    mesh = sharding.make_mesh(1)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    rng, init_rng = jax.random.split(jax.random.key(args.seed))
    state, state_sharding = official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    total, trainable = count(state.params), count(state.params.filter(config.trainable_filter))
    assert total == trainable and (TINY or total > 3_000_000_000)
    print('MODEL_READY', json.dumps({'params': total, 'seconds': time.monotonic() - start}), flush=True)

    # ---------------- E3: features, control run, projector, startup checks ----------------
    sf_info = None
    if sf:
        import jax.numpy as jnp
        import optax
        from openpi.models import gemma as _gemma
        import sf_jax
        from sf_store import FeatureStore
        compare = None
        if args.sf_compare_run:
            compare_dir = Path(args.runs_dir) / args.sf_compare_run
            compare = {'config': json.loads((compare_dir / 'config.json').read_text()),
                       'progress': {r['step']: r for r in read_jsonl(compare_dir / 'progress.jsonl')},
                       'metrics_path': compare_dir / 'metrics.jsonl'}
            ignore = {k for k in args.sf_compare_ignore.split(',') if k}
            assert ignore <= set(CONTROL_KEYS), ignore
            differ = {k: [getattr(args, k), compare['config'].get(k)] for k in CONTROL_KEYS
                      if k not in ignore and getattr(args, k) != compare['config'].get(k)}
            assert not differ, f'hyperparameters differ from the control run {args.sf_compare_run}: {differ}'
            assert compare['config']['protocol_sha'] == (R / 'data_protocol.sha256').read_text().strip()
        episodes = data.protocol['split']['train'] + data.protocol['split']['validation']
        store = FeatureStore(args.sf_features, {e: n_of[e] for e in episodes}, (R / 'data_protocol.sha256').read_text().strip(),
                             verify=True, images_root=R / 'prepared', allow_synthetic=TINY)
        print('SF_FEATURES_READY', json.dumps({'root': args.sf_features, 'dim': store.dim, 'episodes': len(episodes),
                                               'pe_max_abs_diff': store.pe_max_abs_diff,
                                               'seconds': time.monotonic() - start}), flush=True)
        assert list(M.IMAGE_KEYS) == ['base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb']
        assert data.protocol['cameras'] == ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']
        assert store.manifest['cameras'] == data.protocol['cameras']
        tap = sf_jax.Tap(model_config, args.sf_layer)
        width = _gemma.get_config(model_config.paligemma_variant).width
        pe16 = jax.device_put(store.pe16, rep)

        def features_of(ids):
            return store.batch([(e, frame(e, i)) for e, i in ids])

        # Fixed diagnostic batch and rng (own RNG streams; nothing drawn from the training streams).
        diag_rng_np = np.random.default_rng(args.sf_diag_seed)
        diag_ids = [train_ids[i] for i in diag_rng_np.integers(len(train_ids), size=args.batch_size)]
        diag_batch = jax.device_put(make_batch(diag_ids, train=False), ds)
        diag_feats = jax.device_put(features_of(diag_ids), ds)
        diag_rng = jax.random.key(args.sf_diag_seed)

        # Startup check 1: the DENSE-coordinate copy of openpi's augmentation reproduces its base-camera image.
        @jax.jit
        def augmentation_check(train_rng, observation):
            preprocess_rng = jax.random.split(train_rng, 3)[0]
            ref = M.preprocess_observation(preprocess_rng, observation, train=True).images[sf_jax.BASE_KEY]
            image, coords = sf_jax.augment_with_coords(preprocess_rng, observation.images[sf_jax.BASE_KEY])
            _, ok = sf_jax.token_sources(coords)
            return jnp.max(jnp.abs(ref - image)), jnp.mean(ok.astype(jnp.float32))

        aug_diff, aug_valid = (float(x) for x in augmentation_check(jax.random.fold_in(rng, 0), diag_batch[0]))
        assert aug_diff <= 1e-4, f'augmentation copy differs from preprocess_observation: {aug_diff}'

        # Startup check 2: the split llm reproduces model.compute_loss (step-1 rng), and the prefix-only tap (pre-fit,
        # validation, 'separate' mode) equals the prefix part of the joint pass.
        @jax.jit
        def tap_check(params, train_rng, batch):
            model = nnx.merge(state.model_def, params)
            model.train()
            observation, actions = batch
            ref = model.compute_loss(train_rng, observation, actions, train=True)
            split, hidden = sf_jax.tapped_compute_loss(tap, model, train_rng, observation, actions, train=True)
            obs = M.preprocess_observation(jax.random.split(train_rng, 3)[0], observation, train=True)
            alone = tap.prefix_hidden(model, obs).astype(jnp.float32)
            h = hidden[:, :alone.shape[1]].astype(jnp.float32)
            diff = jnp.abs(h - alone)
            return (jnp.mean(ref, axis=-1), jnp.mean(split, axis=-1),
                    jnp.sqrt(jnp.sum(jnp.square(diff)) / jnp.sum(jnp.square(h))), jnp.median(diff) / jnp.median(jnp.abs(h)))

        with sharding.set_mesh(mesh):
            ref_loss, split_loss, prefix_rel, prefix_median = (np.asarray(x) for x in tap_check(state.params, jax.random.fold_in(rng, 0), diag_batch))
        loss_rel = float(np.max(np.abs(ref_loss - split_loss) / np.maximum(np.abs(ref_loss), 1e-12)))
        prefix_rel, prefix_median = float(prefix_rel), float(prefix_median)
        split_ok = bool(np.isfinite(split_loss).all() and loss_rel <= 1e-3)
        mode = args.sf_tap if args.sf_tap != 'auto' else ('split' if split_ok else 'separate')
        assert mode != 'split' or split_ok, f'split llm differs from compute_loss (rel {loss_rel})'
        # bf16 rounding (attention over the prefix only vs prefix + suffix keys) gives ~0.5-2 %; a structural error
        # (mask, positions, layer count) gives O(1).
        assert prefix_rel <= 0.1 and prefix_median <= 0.1, \
            f'prefix-only hidden differs from the joint pass (relative norm {prefix_rel}, median ratio {prefix_median})'
        checks = {'augmentation_max_abs_diff': aug_diff, 'base_valid_token_fraction': aug_valid,
                  'split_vs_compute_loss_max_rel': loss_rel, 'split_ok': split_ok, 'tap_mode': mode,
                  'prefix_vs_joint_hidden_rel_norm': prefix_rel, 'prefix_vs_joint_hidden_median_ratio': prefix_median,
                  'reference_losses': ref_loss.tolist(), 'split_losses': split_loss.tolist()}
        print('SF_STARTUP_CHECKS', json.dumps(checks), flush=True)

        proj = sf_jax.projector_init(jax.random.key(args.sf_prefit_seed + 1), width, store.dim)
        proj_schedule = optimizer.CosineDecaySchedule(
            warmup_steps=args.sf_proj_warmup, peak_lr=args.sf_proj_lr,
            decay_steps=max(args.steps, args.sf_proj_warmup + 1), decay_lr=args.sf_proj_lr / 10).create()
        prefit_schedule = optimizer.CosineDecaySchedule(
            warmup_steps=args.sf_prefit_warmup, peak_lr=args.sf_prefit_lr,
            decay_steps=max(args.sf_prefit_steps, args.sf_prefit_warmup + 1), decay_lr=args.sf_prefit_lr / 10).create()

        def adamw(lr):  # openpi AdamW settings, without gradient clipping (the projector is not part of the clipped model)
            return optax.adamw(lr, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
        proj_tx, prefit_tx = adamw(proj_schedule), adamw(prefit_schedule)
        sf_info = {'weight': args.sf_weight, 'layer': args.sf_layer, 'tap_mode': mode, 'features': args.sf_features,
                   'feature_manifest_sha256': hashlib.sha256((Path(args.sf_features) / 'manifest.json').read_bytes()).hexdigest(),
                   'feature_dim': store.dim, 'vggt': {k: store.manifest.get(k) for k in ('vggt_code_commit', 'weights_sha256', 'weights_revision', 'backend')},
                   'projector': f'LayerNorm({width}) -> Linear({width}, {store.dim}) -> GELU(erf) -> Linear({store.dim}, {store.dim}); '
                                'separate pytree, own AdamW(b1 .9, b2 .95, eps 1e-8, wd 1e-10), no clipping',
                   'projector_params': count(proj), 'proj_lr': args.sf_proj_lr, 'proj_warmup': args.sf_proj_warmup,
                   'prefit_steps': args.sf_prefit_steps, 'prefit_lr': args.sf_prefit_lr, 'prefit_warmup': args.sf_prefit_warmup,
                   'prefit_seed': args.sf_prefit_seed, 'diag_seed': args.sf_diag_seed, 'startup_checks': checks,
                   'compare_run': args.sf_compare_run,
                   'compare_config': None if compare is None else {k: compare['config'].get(k) for k in CONTROL_KEYS + ['code_sha256']},
                   'targets': 'VGGT-1B aggregator last layer (frame+global 2048), 3 views jointly (base first), 37x37 -> 16x16 bilinear '
                              'align_corners, + 0.1 sin-cos UV PE; base camera resampled at the augmented token sources '
                              '(tokens in rotation corners masked); wrist cameras unchanged',
                   'loss': 'action + weight * mean_batch(1 - mean_valid_tokens cos(projector(h_layer[:768]), target))',
                   'grad_norm_fields': "progress/metrics 'grad_norm_total' and complete 'final_grad_norm_total' = global norm "
                                       'of the model gradient of action + weight * align (what clip_by_global_norm(1.0) sees; '
                                       "'clipped_steps' counts steps above 1.0). Not comparable with 'grad_norm' of E1/E2/G42 "
                                       "(action loss only); compare those with the diagnostics 'grad_action_norm' (fixed batch, "
                                       'every validation).',
                   'stop_rule': f'from step {args.sf_stop_from}: two consecutive validations with normalized_active_mse > '
                                f'{args.sf_stop_factor} x the control run at the same step -> stop and keep checkpoints'}

    np.savez(run / 'pi_normalization.npz', **data.q)
    code_files = ['comparison_pi05_v5_sf.py', 'pi05_v2_state.py', 'pi05_v3_phase.py', 'comparison_pi05.py']
    code_sha = {p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest() for p in code_files}
    code_sha.update({f'evaluation/pi05_v4_20261015/{p}': hashlib.sha256((SF_DIR / p).read_bytes()).hexdigest()
                     for p in ['sf_jax.py', 'sf_store.py']})
    write_json(run / 'config.json', {
        **vars(args), 'gpus': devices, 'native_config': repr(config), 'prompt': PROMPT, 'params': total, 'frozen': 0,
        'protocol_sha': (R / 'data_protocol.sha256').read_text().strip(),
        'tokenizer_sha256': data.tokenizer_sha, 'jax': jax.__version__,
        'code_sha256': code_sha,
        'phase_features': None if phase is None else f'pi05_v3_phase.episode_features(mode={args.phase_input!r}) with the run action_scale; '
                          'appended after the 18 normalized state values, tokenized with them; rows = counters after the recorded commands before the frame',
        'phase_constants': None if phase is None else constants(),
        'cameras': dict(zip(M.IMAGE_KEYS, data.protocol['cameras'])),
        'train_windows': len(train_ids), 'padded_windows': len(padded_ids), 'transition_windows': int(is_transition.sum()),
        'transition_sampling_probability': float(weights[is_transition].sum()),
        'state_preprocessing': 'pi05_v2_state.transform; noise in normalized units, training only',
        'loss': 'Native flow matching, mean over 16 future steps and all 32 dimensions; native image augmentation.'
                + ('' if sf_info is None else ' Plus Spatial Forcing alignment loss (training only), see spatial_forcing.'),
        'selection': 'Lowest validation normalized active MSE, 7 episodes x 16 fixed windows; no test evaluation.',
        'checkpoint_policy': 'Inference parameters only (EMA if enabled): ' + ('final step only (best step recorded, not saved).'
                             if args.checkpoints == 'final' else 'best validation step and final step.')
                             + ('' if sf_info is None else ' The SF projector is not part of them (sf_projector/*.npz).'),
        'spatial_forcing': sf_info,
        'tiny_cpu_test': TINY,
    })
    if sf:
        train_step = jax.jit(functools.partial(sf_jax.sf_train_step, config, tap, mode, args.sf_weight, proj_tx),
            in_shardings=(rep, state_sharding, rep, rep, ds, ds, rep), out_shardings=(state_sharding, rep, rep, rep),
            donate_argnums=(1, 2, 3))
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
        result['transition_gripper_mae'] = float(np.abs(predicted[tr][:, :, 15] - actions[tr][:, :, 15]).mean())
        return result

    def save_params(step, floor=DISK_FLOOR):
        if args.no_save:
            print('CHECKPOINT_SKIPPED_NO_SAVE', step, flush=True)
            return False
        if shutil.disk_usage(R).free < floor:
            print('CHECKPOINT_SKIPPED_LOW_DISK', step, flush=True)
            return False
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(run / 'checkpoints' / str(step) / 'params', {'params': inference_params().to_pure_dict()})
        return True

    if sf:
        val_cos_fn = jax.jit(functools.partial(sf_jax.validation_cos, tap, state.model_def))
        diag_fns = {w: jax.jit(functools.partial(sf_jax.gradient_parts, config, tap, mode, args.sf_weight, w))
                    for w in ('action', 'align')}
        prefit_fn = jax.jit(functools.partial(sf_jax.prefit_step, tap, prefit_tx, state.model_def), donate_argnums=(2, 3))
        cameras = data.protocol['cameras']
        compare_metrics = {}

        def sf_validation():
            ids = eval_ids()
            cos = []
            for offset in range(0, len(ids), 8):
                subset = ids[offset:offset + 8]
                observation, _ = make_batch(subset, train=False)
                cos.append(np.asarray(val_cos_fn(inference_params(), proj, jax.device_put(observation, ds),
                                                 jax.device_put(features_of(subset), ds), pe16)))
            c = np.concatenate(cos)
            assert np.isfinite(c).all()
            return {'val_align_cos': float(c.mean()), **{f'val_align_cos_{cam}': float(c[:, j].mean()) for j, cam in enumerate(cameras)}}

        def diagnostics():
            out = {}
            for which, fn in diag_fns.items():
                with sharding.set_mesh(mesh):
                    full, shared = fn(diag_rng, state, proj, diag_batch, diag_feats, pe16)
                out[f'grad_{which}_norm'], out[f'grad_{which}_shared_norm'] = float(full), float(shared)
            out['grad_align_over_action_shared'] = out['grad_align_shared_norm'] / max(out['grad_action_shared_norm'], 1e-30)
            return out

        def save_projector(tag, step):
            directory = run / 'sf_projector'
            directory.mkdir(exist_ok=True)
            np.savez(directory / f'{tag}.npz', step=np.int64(step), **{k: np.asarray(v) for k, v in jax.device_get(proj).items()})

        def sf_row(step, stage, extra):
            row = {'step': step, 'stage': stage, **extra, 'elapsed_seconds': time.monotonic() - start}
            with (run / 'sf_metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(row) + '\n')
            print('SF', json.dumps(row), flush=True)

        # Stage 0: projector pre-fit on frozen features (own RNG streams; the model parameters are not changed).
        sf_row(0, 'before_prefit', sf_validation())
        prefit_np = np.random.default_rng(args.sf_prefit_seed)
        prefit_key = jax.random.key(args.sf_prefit_seed)
        prefit_opt = prefit_tx.init(proj)
        prefit_hist = []
        for k in range(1, args.sf_prefit_steps + 1):
            ids = [train_ids[i] for i in prefit_np.integers(len(train_ids), size=args.batch_size)]
            batch = jax.device_put(make_batch(ids, train=False), ds)
            with sharding.set_mesh(mesh):
                proj, prefit_opt, pinfo = prefit_fn(state.params, jax.random.fold_in(prefit_key, k), proj, prefit_opt, batch,
                                                    jax.device_put(features_of(ids), ds), pe16)
            pinfo = {key: float(v) for key, v in pinfo.items()}
            assert all(np.isfinite(v) for v in pinfo.values()), pinfo
            prefit_hist.append(pinfo['align_cos'])
            if k <= 2 or k % 100 == 0 or k == args.sf_prefit_steps:
                sf_row(k, 'prefit', {**pinfo, 'learning_rate': float(prefit_schedule(k - 1))})
        proj_opt = proj_tx.init(proj)
        save_projector('prefit', 0)
        start_row = {**sf_validation(), **diagnostics()}
        sf_row(0, 'after_prefit', start_row)
        sf_info['after_prefit'] = start_row
        write_json(run / 'sf_start.json', {'startup_checks': checks, 'after_prefit': start_row,
                                           'prefit_last100_cos': float(np.mean(prefit_hist[-100:])) if prefit_hist else None})

    best, best_step, losses, stopped_early = float('inf'), None, [], False
    loss = last_grad = float('nan')
    grad_key = 'grad_norm_total' if sf else 'grad_norm'  # an SF gradient norm includes the alignment term (see docstring)
    sf_hist, clipped, over_control, stop_reason, step1_check = [], 0, 0, None, None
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
            if sf:
                state, proj, proj_opt, info = train_step(rng, state, proj, proj_opt, batch,
                                                         jax.device_put(features_of(ids), ds), pe16)
            else:
                state, info = train_step(rng, state, batch)
        loss, last_grad = float(info['loss']), float(info['grad_norm'])
        assert np.isfinite(loss) and np.isfinite(last_grad)
        losses.append(loss)
        sf_step = None
        if sf:
            sf_step = {k: float(info[k]) for k in ('align_loss', 'align_cos', 'proj_grad_norm', 'base_valid_fraction')}
            assert all(np.isfinite(v) for v in sf_step.values()), sf_step
            clipped += last_grad > 1.0  # openpi AdamW clip_by_global_norm(1.0) acts on this step
            sf_hist.append(sf_step)
            if step == 1 and compare is not None and 1 in compare['progress']:
                ref = compare['progress'][1]['train_loss']
                step1_check = {'loss': loss, 'control_loss': ref, 'rel_diff': abs(loss - ref) / max(abs(ref), 1e-12)}
                print('SF_STEP1_VS_CONTROL', json.dumps(step1_check), flush=True)
                assert step1_check['rel_diff'] <= args.sf_step1_rtol, \
                    'step-1 action loss differs from the control run: batches/rng/initial parameters are not the same'
        if step <= 2 or step % 50 == 0:
            progress = {'step': step, 'train_loss': loss, grad_key: last_grad,
                        'learning_rate': float(schedule.create()(step - 1)),
                        'elapsed_seconds': time.monotonic() - start}
            if sf:
                progress.update({**sf_step, 'proj_learning_rate': float(proj_schedule(step - 1)), 'clipped_steps': int(clipped)})
            with (run / 'progress.jsonl').open('a') as handle:
                handle.write(json.dumps(progress) + '\n')
            print('TRAIN', json.dumps(progress), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            result = evaluate()
            row = {'step': step, 'train_loss': float(np.mean(losses)), grad_key: last_grad,
                   'learning_rate': float(schedule.create()(step - 1)), **result,
                   'elapsed_seconds': time.monotonic() - start,
                   'device_memory': jax.devices()[0].memory_stats()}
            if sf:
                row.update(sf_validation())
                row.update({'train_align_loss': float(np.mean([h['align_loss'] for h in sf_hist])),
                            'train_align_cos': float(np.mean([h['align_cos'] for h in sf_hist])),
                            'clipped_steps': int(clipped), **diagnostics()})
                if compare is not None:
                    compare_metrics.update({r['step']: r['normalized_active_mse'] for r in read_jsonl(compare['metrics_path'])})
                    ref = compare_metrics.get(step)
                    row['control_normalized_active_mse'] = ref
                    if step >= args.sf_stop_from and ref is not None:
                        over_control = over_control + 1 if result['normalized_active_mse'] > args.sf_stop_factor * ref else 0
                    row['consecutive_over_control'] = over_control
                sf_hist = []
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
                if sf:
                    save_projector('best', step)
            if sf and over_control >= 2:
                stopped_early, stop_reason = True, 'sf_stop_rule'
                print('SF_STOP_RULE', step, json.dumps({'normalized_active_mse': result['normalized_active_mse'],
                                                         'control': row.get('control_normalized_active_mse')}), flush=True)
                break
    # Final parameters are kept as well: the lowest validation loss is not assumed to be the best closed-loop policy.
    final = {'step': step, **evaluate(), 'elapsed_seconds': time.monotonic() - start}
    if sf:
        final.update(sf_validation())
    # A final-only run has nothing else to keep, so its single save uses a lower floor (20 GiB) than intermediate saves.
    final_saved = save_params(step, 20 * 1024**3) if args.checkpoints == 'final' else (step == best_step or save_params(step))
    if final_saved:
        write_json(run / 'final_metrics.json', final)
    if sf:
        save_projector('final', step)
    write_json(run / 'complete.json', {'steps': step, 'planned_steps': args.steps, 'stopped_early': stopped_early,
        'final_checkpoint_saved': bool(final_saved), 'final_validation': final['normalized_active_mse'],
        'seconds': time.monotonic() - start, 'best_step': best_step, 'best_validation': best if np.isfinite(best) else None,
        'memory': jax.devices()[0].memory_stats(), 'final_loss': loss, f'final_{grad_key}': last_grad,
        'stop_reason': stop_reason, 'sf_step1_vs_control': step1_check, 'sf_clipped_steps': int(clipped) if sf else None,
        'sf_final_val_align_cos': final.get('val_align_cos')})
    print('PI05_V2_COMPLETE', args.name, flush=True)


if __name__ == '__main__':
    main()
