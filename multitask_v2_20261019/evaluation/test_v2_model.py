"""CPU test (e) of train_mt_v2.py's training math on a small pi0.5 (openpi 'dummy' Gemma for PaliGemma and the action
expert, SigLIP So400m unchanged, random init, 429M parameters) and REAL batches of the protocol (events, proportional;
8 training windows, every task present), for both compute dtypes (float32 shows exactness, bfloat16 = production),
on ONE XLA host device:
  e1  compute_loss_with_draws(flow_draws(rng)) == openpi Pi0.compute_loss(rng, train=True) ([B, 16] loss), bitwise;
  e2  accumulated loss/gradient (K = 2, 4) == openpi's loss/gradient of the concatenated batch
      (official_loss_and_grads = the verbatim first half of train_step); negative control: another rng differs;
  e3  official_loss_and_grads + apply_update == openpi train_step bitwise (the halves are verbatim), and
      accum_train_step (K = 2, 4) == openpi train_step on the concatenated batch (update over all entries and over the
      entries |g| >= 1e-6 that carry the gradient norm, AdamW state, step, info);
  e5  resumable checkpoint (bf16): save_train_state + restore_train_state (abstract shapes, the run's shardings)
      reproduce every leaf bitwise with the same shardings, the next train step from the restored state equals the
      next step from the original state bitwise, a wrong leaf record is refused.
Data parallel over several devices is NOT tested on CPU: with jax 0.5.3, XLA:CPU's thunk runtime deadlocked or
mismatched the in-process AllReduce rendezvous of collectives inside while loops with 4 host devices
(logs/debug_e5.log: replicas inconsistent, next-step loss off by 3 %, then a deadlock), and the classic runtime
(--xla_cpu_use_thunk_runtime=false) crashed compiling (hlo_evaluator on threefry fold_in). It is checked on the GPUs
by the preflight (data_parallel_check: N-device loss/gradient vs device 0 alone).
Usage: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= MT2_CPU_DEVICES=1 .../python -B test_v2_model.py
"""
import os
import sys
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['MT2_CPU_DEVICES'] = '1'
import functools
import hashlib
import importlib.util
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path('/nvme4/tower-challenge-training')
MT = ROOT / 'comparison_mt'
V2DIR = ROOT / 'evaluation/mt_v2_20261019'
OUT = V2DIR / 'results'
TMP = V2DIR / 'tmp' / f'test_model_{os.getpid()}'
t_start = time.time()

spec = importlib.util.spec_from_file_location('train_mt_v2', MT / 'train_mt_v2.py')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
jax, nnx, jnp = v2.jax, v2.nnx, v2.jnp
P, NS = jax.sharding.PartitionSpec, jax.sharding.NamedSharding
DEVS = jax.devices()
assert jax.default_backend() == 'cpu' and len(DEVS) == 1, (jax.default_backend(), DEVS)

results, details = {}, {}


def check(name, cond, info=None):
    results[name] = bool(cond)
    if info is not None:
        details[name] = info
    print(('PASS ' if cond else 'FAIL ') + name + ('' if info is None else ' ' + json.dumps(info, default=str)[:1500]),
          flush=True)


def leaves(tree):
    return [np.asarray(x) for x in jax.device_get(jax.tree.leaves(tree))]


def compare(a, b, tree=True):
    """Max abs diff, global-norm relative diff, bitwise flag, same tree structure (tree=False: same leaf count and
    shapes only, e.g. for states whose static optax `tx` objects come from different init calls, or leaf lists)."""
    la, lb = leaves(a), leaves(b)
    same_tree = ((jax.tree.structure(a) == jax.tree.structure(b)) if tree else True) and len(la) == len(lb) \
        and all(x.shape == y.shape for x, y in zip(la, lb))
    if not same_tree:
        return {'same_tree': False}
    diffs = [np.abs(x.astype(np.float64) - y.astype(np.float64)) for x, y in zip(la, lb)]
    num = np.sqrt(sum(float((d ** 2).sum()) for d in diffs))
    den = np.sqrt(sum(float((y.astype(np.float64) ** 2).sum()) for y in lb))
    return {'same_tree': True, 'leaves': len(la), 'bitwise_equal': all(np.array_equal(x, y) for x, y in zip(la, lb)),
            'max_abs_diff': float(max(float(d.max()) if d.size else 0.0 for d in diffs)),
            'rel_diff': float(num / den) if den else float(num)}


def mesh_of(n):
    return jax.sharding.Mesh(np.array(DEVS[:n]).reshape(n, 1), (v2.sharding.BATCH_AXIS, v2.sharding.FSDP_AXIS))


# Tolerances per compute dtype. float32 compute shows that the algorithms are exact (differences = float32 rounding of
# differently ordered sums); bfloat16 is the production dtype (Pi0Config default): there the micro-batch split and the
# cross-device reduction change bf16 partial sums, so gradients differ at the bf16 rounding level (~1e-3 relative)
# and AdamW's first update (~lr * sign(g)) amplifies that for near-zero gradient entries, while a wrong pairing of
# random draws and samples (negative control: another rng) differs at O(1). The AdamW first update is
# -lr * (g / (|g| + 1e-8) + wd * param), ~ -lr * sign(g) for |g| >> 1e-8: the update weights EVERY entry about
# equally, whereas the gradient's global norm is carried by a few large entries. Entries whose gradient is a tiny
# cancellation residue of larger terms have a large relative float error under any change of summation order, so the
# update over all entries differs far more than the gradient norm suggests. Measured 2026-10-19 (float32, dummy model,
# random init): update 1.3e-4 relative over ALL entries while the gradients and the AdamW moments agree to 2e-7 /
# 1.5e-8. Hence two update checks: all entries ('update', float32 1e-3) and the entries with |g_ref| >= 1e-6
# ('update_substantial', float32 1e-5), which must carry >= 99.9 % of the gradient's squared norm (reported with the
# share of entries they are).
TOL = {'float32': {'loss': 1e-6, 'grad': 1e-5, 'update': 1e-3, 'update_substantial': 1e-5, 'opt': 1e-5},
       'bfloat16': {'loss': 1e-5, 'grad': 1e-2, 'update': 5e-2, 'update_substantial': 5e-2, 'opt': 1e-2}}
NEG_MIN = 0.1
SUBSTANTIAL = 1e-6
SUBSTANTIAL_NORM_SHARE_MIN = 0.999


def substantial_update(u_acc, u_ref, g_ref):
    """Global-norm relative difference of two updates over the entries with |g_ref| >= SUBSTANTIAL, the share of the
    gradient's squared norm those entries carry, and the share of entries they are."""
    mask = [np.abs(g) >= SUBSTANTIAL for g in g_ref]
    num = sum(float(np.square(a.astype(np.float64)[m] - b.astype(np.float64)[m]).sum()) for a, b, m in zip(u_acc, u_ref, mask))
    den = sum(float(np.square(b.astype(np.float64)[m]).sum()) for b, m in zip(u_ref, mask))
    g2_in = sum(float(np.square(g.astype(np.float64)[m]).sum()) for g, m in zip(g_ref, mask))
    g2_all = sum(float(np.square(g.astype(np.float64)).sum()) for g in g_ref)
    n_all = sum(m.size for m in mask)
    rest = [np.abs(a.astype(np.float64)[~m] - b.astype(np.float64)[~m]) for a, b, m in zip(u_acc, u_ref, mask)]
    return {'aligned': True, 'rel_diff': (num / den) ** 0.5 if den else float('inf'),
            'gradient_sq_norm_share': g2_in / g2_all if g2_all else 0.0,
            'entries': n_all, 'entries_share': sum(int(m.sum()) for m in mask) / n_all,
            'other_entries_max_abs_update_diff': max((float(x.max()) for x in rest if x.size), default=0.0)}
schedule = v2.optimizer.CosineDecaySchedule(warmup_steps=1, peak_lr=1e-4, decay_steps=10, decay_lr=1e-5)
rng, init_rng = jax.random.split(jax.random.key(42))

tok = v2.tokenizer.PaligemmaTokenizer(max_len=v2.MAX_TOKENS)
data = v2.MTData(str(MT / 'data_protocol_mt.json'), str(MT / 'norms_mt.npz'), tok, phase_input='events',
                 sampling='proportional')
np_rng = np.random.default_rng(42)
ids = [data.ids['train'][t][np_rng.integers(len(data.ids['train'][t]))] for t in (data.tasks + data.tasks)[:8]]
host = data.batch(ids)
B = 8


def make_config(dtype):
    mc = v2.pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128,
                                 discrete_state_input=True, paligemma_variant='dummy', action_expert_variant='dummy',
                                 dtype=dtype)
    return v2.C.TrainConfig(name='mt2_cpu_test', exp_name='mt2_cpu_test', model=mc,
                            weight_loader=v2.weight_loaders.NoOpWeightLoader(), lr_schedule=schedule,
                            freeze_filter=nnx.Nothing, ema_decay=None, seed=42, batch_size=8, num_train_steps=10,
                            wandb_enabled=False, fsdp_devices=1)


def setup(config, n):
    mesh = mesh_of(n)
    rep, ds, dsm = NS(mesh, P()), NS(mesh, P(v2.sharding.DATA_AXIS)), NS(mesh, P(None, v2.sharding.DATA_AXIS))
    state, ssh = v2.official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    return {'mesh': mesh, 'rep': rep, 'ds': ds, 'dsm': dsm, 'state': state, 'ssh': ssh}


def info_of(i):
    return {k: float(v) for k, v in i.items()}


def rel(a, b):
    return abs(a - b) / abs(b)


def single(dtype):
    tol, config = TOL[dtype], make_config(dtype)
    t0 = time.time()
    one = setup(config, 1)
    print('SETUP', dtype, round(time.time() - t0, 1), 'params', v2.count(one['state'].params), flush=True)
    batch1 = jax.device_put(host, one['ds'])

    # e1
    with v2.sharding.set_mesh(one['mesh']):
        def off_loss(params, r, obs, act):
            m = nnx.merge(one['state'].model_def, params)
            m.train()
            return m.compute_loss(r, obs, act, train=True)

        def draw_loss(params, r, obs, act):
            m = nnx.merge(one['state'].model_def, params)
            m.train()
            return v2.compute_loss_with_draws(m, obs, act, *v2.flow_draws(r, act.shape[0], act.shape[1:]))

        t0 = time.time()
        l_off = np.asarray(jax.jit(off_loss)(one['state'].params, rng, *batch1))
        l_draw = np.asarray(jax.jit(draw_loss)(one['state'].params, rng, *batch1))
    check(f'e1_{dtype}_loss_with_draws_equals_openpi_compute_loss',
          l_off.shape == (B, 16) and np.array_equal(l_off, l_draw),
          {'shape': list(l_off.shape), 'bitwise_equal': bool(np.array_equal(l_off, l_draw)),
           'max_abs_diff': float(np.abs(l_off - l_draw).max()), 'mean_loss': float(l_off.mean()),
           'seconds': round(time.time() - t0, 1)})

    # e2
    with v2.sharding.set_mesh(one['mesh']):
        t0 = time.time()
        ref_loss, ref_grads = jax.jit(functools.partial(v2.official_loss_and_grads, config))(rng, one['state'], batch1)
        e2 = {'ref_loss': float(ref_loss), 'ref_grad_norm': float(v2.optax.global_norm(ref_grads)), 'tolerance': tol}
        ok2 = True
        for K in (2, 4):
            mb = jax.device_put(v2.split_micro(host, K), one['dsm'])
            acc_loss, acc_grads = jax.jit(functools.partial(v2.accum_loss_and_grads, config))(rng, one['state'], mb)
            c = compare(acc_grads, ref_grads)
            e2[f'K{K}'] = {'loss': float(acc_loss), 'loss_rel_diff': rel(float(acc_loss), float(ref_loss)), 'grads': c}
            ok2 &= c['same_tree'] and e2[f'K{K}']['loss_rel_diff'] < tol['loss'] and c['rel_diff'] < tol['grad']
            del acc_grads
        mb = jax.device_put(v2.split_micro(host, 2), one['dsm'])
        neg_loss, neg_grads = jax.jit(functools.partial(v2.accum_loss_and_grads, config))(
            jax.random.fold_in(rng, 12345), one['state'], mb)
        e2['negative_control_other_rng'] = {'loss_rel_diff': rel(float(neg_loss), float(ref_loss)),
                                            'grads': compare(neg_grads, ref_grads)}
        e2['seconds'] = round(time.time() - t0, 1)
        g_ref_host = leaves(ref_grads)          # for e3's well-conditioned update comparison
        del neg_grads, ref_grads
    check(f'e2_{dtype}_accumulated_grads_equal_concatenated_batch',
          ok2 and e2['negative_control_other_rng']['grads']['rel_diff'] > NEG_MIN, e2)

    # e3
    with v2.sharding.set_mesh(one['mesh']):
        t0 = time.time()
        s_off, i_off = jax.jit(functools.partial(v2.official_train.train_step, config))(rng, one['state'], batch1)
        s_half, i_half = jax.jit(lambda r, s, b: v2.apply_update(config, s, *v2.official_loss_and_grads(config, r, s, b)))(
            rng, one['state'], batch1)
        e3 = {'tolerance': tol, 'halves_vs_openpi_train_step': {'state': compare(s_half, s_off),
                                                                'info': [info_of(i_half), info_of(i_off)]}}
        ok3 = bool(e3['halves_vs_openpi_train_step']['state']['bitwise_equal'] and info_of(i_half) == info_of(i_off))
        del s_half
        upd_ref = jax.tree.map(lambda a, b: a - b, s_off.params, one['state'].params)
        u_ref_host = leaves(upd_ref)
        aligned = len(u_ref_host) == len(g_ref_host) and all(u.shape == g.shape for u, g in zip(u_ref_host, g_ref_host))
        for K in (2, 4):
            mb = jax.device_put(v2.split_micro(host, K), one['dsm'])
            s_acc, i_acc = jax.jit(functools.partial(v2.accum_train_step, config))(rng, one['state'], mb)
            c_opt = compare(s_acc.opt_state, s_off.opt_state)
            u_acc = jax.tree.map(lambda a, b: a - b, s_acc.params, one['state'].params)
            upd = compare(u_acc, upd_ref)
            sub = substantial_update(leaves(u_acc), u_ref_host, g_ref_host) if aligned else {'aligned': False}
            e3[f'K{K}'] = {'update_rel_diff': upd['rel_diff'], 'update_same_tree': upd['same_tree'],
                           'update_substantial': sub, 'opt_state': c_opt,
                           'step': [int(s_acc.step), int(s_off.step)], 'info': [info_of(i_acc), info_of(i_off)]}
            ok3 &= (upd['same_tree'] and c_opt['same_tree'] and int(s_acc.step) == int(s_off.step) == 1
                    and upd['rel_diff'] < tol['update'] and c_opt['rel_diff'] < tol['opt']
                    and aligned and sub['rel_diff'] < tol['update_substantial']
                    and sub['gradient_sq_norm_share'] >= SUBSTANTIAL_NORM_SHARE_MIN
                    and rel(float(i_acc['loss']), float(i_off['loss'])) < tol['loss']
                    and rel(float(i_acc['grad_norm']), float(i_off['grad_norm'])) < tol['grad']
                    and rel(float(i_acc['param_norm']), float(i_off['param_norm'])) < 1e-5)
            del s_acc, u_acc
        e3['seconds'] = round(time.time() - t0, 1)
    check(f'e3_{dtype}_full_update_accum_equals_openpi_train_step', ok3, e3)

    return config, one, s_off


def resume_roundtrip(config, four, s_dp):     # four = the setup() dict of the mesh the state lives on
    t0 = time.time()
    TMP.mkdir(parents=True)
    try:
        rec = v2.save_train_state(TMP / 'train_state', s_dp)
        abstract, ssh = v2.official_train.init_train_state(config, init_rng, four['mesh'], resume=True)
        restored = v2.restore_train_state(TMP / 'train_state', abstract, ssh, rec)
        c_rt = compare(restored, s_dp, tree=False)
        paths_equal = v2.state_leaf_paths(restored) == v2.state_leaf_paths(s_dp)
        shard_ok = all(x.sharding == y.sharding for x, y in zip(jax.tree.leaves(restored), jax.tree.leaves(s_dp)))
        batch4b = jax.device_put(data.batch(ids[::-1]), four['ds'])

        def step_fn(state_sharding):     # as _main jits it: the state sharding tree of the same init call as the state
            return jax.jit(functools.partial(v2.official_train.train_step, config),
                           in_shardings=(four['rep'], state_sharding, four['ds']),
                           out_shardings=(state_sharding, four['rep']))

        with v2.sharding.set_mesh(four['mesh']):
            n_a, i_a = step_fn(four['ssh'])(rng, s_dp, batch4b)
            n_b, i_b = step_fn(ssh)(rng, restored, batch4b)
        c_next = compare(n_b, n_a, tree=False)
        c_rt['leaf_paths_equal'] = paths_equal
        bad = [dict(r) for r in rec]                       # a wrong leaf record must be refused
        bad[3]['shape'] = [1] + bad[3]['shape']
        try:
            v2.restore_train_state(TMP / 'train_state', abstract, ssh, bad)
            refused = False
        except AssertionError:
            refused = True
        e5 = {'roundtrip': c_rt, 'shardings_equal': shard_ok, 'next_step_from_restored': c_next,
              'info_next': [float(i_a['loss']), float(i_b['loss'])], 'mismatched_record_refused': refused,
              'leaves': len(rec), 'step': int(restored.step), 'seconds': round(time.time() - t0, 1),
              'checkpoint_mib': round(sum(p.stat().st_size for p in (TMP / 'train_state').rglob('*') if p.is_file()) / 2**20, 1)}
        check('e5_resume_roundtrip_bitwise', c_rt.get('bitwise_equal') and paths_equal and shard_ok
              and c_next.get('bitwise_equal') and refused and int(restored.step) == 1, e5)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


single('float32')
resume_roundtrip(*single('bfloat16'))

summary = {'test': 'test_v2_model',
           'train_mt_v2_sha256': hashlib.sha256((MT / 'train_mt_v2.py').read_bytes()).hexdigest(),
           'model': 'pi0.5, paligemma_variant=dummy, action_expert_variant=dummy (SigLIP So400m), random init',
           'devices': [str(x) for x in DEVS], 'xla_flags': os.environ.get('XLA_FLAGS'),
           'batch': [list(map(str, w)) for w in ids], 'tolerances': TOL,
           'seconds': round(time.time() - t_start, 1), 'results': results, 'details': details,
           'all_passed': all(results.values())}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'test_v2_model.json').write_text(json.dumps(summary, indent=1, default=str))
print('SUMMARY', json.dumps({k: summary[k] for k in ('seconds', 'all_passed')}), flush=True)
sys.exit(0 if summary['all_passed'] else 1)
