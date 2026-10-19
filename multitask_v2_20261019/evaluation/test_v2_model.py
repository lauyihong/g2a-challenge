"""CPU test (e) of train_mt_v2.py's training math on a small pi0.5 (openpi 'dummy' Gemma for PaliGemma and the action
expert, SigLIP So400m unchanged, random init) and REAL batches of the protocol (events + proportional), on 4 XLA host
devices (no GPU).

  e1  compute_loss_with_draws(flow_draws(rng)) == openpi Pi0.compute_loss(rng, train=True) (per-sample [B, 16] loss);
  e2  accumulated loss/gradient (K = 2, 4) == openpi's loss/gradient of the concatenated batch (official_loss_and_grads,
      the verbatim first half of train_step); negative control: the same accumulation with another rng differs;
  e3  full update: official_loss_and_grads + apply_update == openpi train_step (the halves are verbatim), and
      accum_train_step (K = 2, 4) == openpi train_step on the concatenated batch (params, AdamW state, step, info);
  e4  data parallel: openpi train_step with the batch sharded over 4 devices == 1 device; accum K = 2 on 4 devices
      (1 window per device per micro-batch) == 1-device single step; initial states identical on both meshes;
  e5  resumable checkpoint: save_train_state + restore_train_state (abstract shapes, the run's 4-device shardings)
      reproduce every leaf bitwise with the right shardings, and the next train step from the restored state equals
      the next step from the original state bitwise.
Usage: JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= MT2_CPU_DEVICES=4 comparison/vendor/openpi/.venv/bin/python -B \
           evaluation/mt_v2_20261019/test_v2_model.py
"""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('MT2_CPU_DEVICES', '4')
import functools
import hashlib
import importlib.util
import json
import shutil
import sys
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
assert jax.default_backend() == 'cpu' and len(DEVS) == 4, (jax.default_backend(), DEVS)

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
    shapes only, for states whose static optax `tx` objects come from different init calls)."""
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


model_config = v2.pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128,
                                       discrete_state_input=True, paligemma_variant='dummy', action_expert_variant='dummy')
schedule = v2.optimizer.CosineDecaySchedule(warmup_steps=1, peak_lr=1e-4, decay_steps=10, decay_lr=1e-5)
config = v2.C.TrainConfig(name='mt2_cpu_test', exp_name='mt2_cpu_test', model=model_config,
                          weight_loader=v2.weight_loaders.NoOpWeightLoader(), lr_schedule=schedule,
                          freeze_filter=nnx.Nothing, ema_decay=None, seed=42, batch_size=8, num_train_steps=10,
                          wandb_enabled=False, fsdp_devices=1)
rng, init_rng = jax.random.split(jax.random.key(42))

# Real batch: 8 training windows, every task present, events features, as the preflight builds it (clean).
tok = v2.tokenizer.PaligemmaTokenizer(max_len=v2.MAX_TOKENS)
data = v2.MTData(str(MT / 'data_protocol_mt.json'), str(MT / 'norms_mt.npz'), tok, phase_input='events',
                 sampling='proportional')
np_rng = np.random.default_rng(42)
ids = [data.ids['train'][t][np_rng.integers(len(data.ids['train'][t]))] for t in (data.tasks + data.tasks)[:8]]
host = data.batch(ids)
B = 8


def setup(n):
    mesh = mesh_of(n)
    rep, ds, dsm = NS(mesh, P()), NS(mesh, P(v2.sharding.DATA_AXIS)), NS(mesh, P(None, v2.sharding.DATA_AXIS))
    state, ssh = v2.official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    return {'mesh': mesh, 'rep': rep, 'ds': ds, 'dsm': dsm, 'state': state, 'ssh': ssh}


t0 = time.time()
one = setup(1)
print('SETUP_1', round(time.time() - t0, 1), 'params', v2.count(one['state'].params), flush=True)
batch1 = jax.device_put(host, one['ds'])

# ---------------------------------------------------------------- e1: loss with explicit draws == openpi compute_loss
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
check('e1_loss_with_draws_equals_openpi_compute_loss', l_off.shape == (B, 16) and np.allclose(l_draw, l_off, rtol=1e-5, atol=1e-7),
      {'shape': list(l_off.shape), 'bitwise_equal': bool(np.array_equal(l_off, l_draw)),
       'max_abs_diff': float(np.abs(l_off - l_draw).max()), 'mean_loss': float(l_off.mean()),
       'seconds': round(time.time() - t0, 1)})

# ---------------------------------------------------------------- e2: accumulated loss/grads == single batch
with v2.sharding.set_mesh(one['mesh']):
    t0 = time.time()
    ref_loss, ref_grads = jax.jit(functools.partial(v2.official_loss_and_grads, config))(rng, one['state'], batch1)
    e2 = {'ref_loss': float(ref_loss), 'ref_grad_norm': float(v2.optax.global_norm(ref_grads))}
    ok2 = True
    for K in (2, 4):
        mb = jax.device_put(v2.split_micro(host, K), one['dsm'])
        acc_loss, acc_grads = jax.jit(functools.partial(v2.accum_loss_and_grads, config))(rng, one['state'], mb)
        c = compare(acc_grads, ref_grads)
        e2[f'K{K}'] = {'loss': float(acc_loss), 'loss_rel_diff': abs(float(acc_loss) - float(ref_loss)) / float(ref_loss),
                       'grads': c}
        ok2 &= c['same_tree'] and e2[f'K{K}']['loss_rel_diff'] < 1e-5 and c['rel_diff'] < 1e-4
    mb = jax.device_put(v2.split_micro(host, 2), one['dsm'])
    neg_loss, neg_grads = jax.jit(functools.partial(v2.accum_loss_and_grads, config))(jax.random.fold_in(rng, 12345),
                                                                                       one['state'], mb)
    e2['negative_control_other_rng'] = {'loss_rel_diff': abs(float(neg_loss) - float(ref_loss)) / float(ref_loss),
                                        'grads': compare(neg_grads, ref_grads)}
    e2['seconds'] = round(time.time() - t0, 1)
    del neg_grads
check('e2_accumulated_grads_equal_concatenated_batch', ok2 and e2['negative_control_other_rng']['grads']['rel_diff'] > 1e-2, e2)

# ---------------------------------------------------------------- e3: full update
with v2.sharding.set_mesh(one['mesh']):
    t0 = time.time()
    s_off, i_off = jax.jit(functools.partial(v2.official_train.train_step, config))(rng, one['state'], batch1)
    s_half, i_half = jax.jit(lambda r, s, b: v2.apply_update(config, s, *v2.official_loss_and_grads(config, r, s, b)))(
        rng, one['state'], batch1)
    e3 = {'halves_vs_openpi_train_step': {'state': compare(s_half, s_off),
                                          'info': {k: [float(i_half[k]), float(i_off[k])] for k in i_off}}}
    ok3 = e3['halves_vs_openpi_train_step']['state']['rel_diff'] < 1e-6 and all(
        abs(float(i_half[k]) - float(i_off[k])) <= 1e-6 * abs(float(i_off[k])) for k in i_off)
    for K in (2, 4):
        mb = jax.device_put(v2.split_micro(host, K), one['dsm'])
        s_acc, i_acc = jax.jit(functools.partial(v2.accum_train_step, config))(rng, one['state'], mb)
        c_params = compare(s_acc.params, s_off.params)
        c_opt = compare(s_acc.opt_state, s_off.opt_state)
        upd = compare(jax.tree.map(lambda a, b: a - b, s_acc.params, one['state'].params),
                      jax.tree.map(lambda a, b: a - b, s_off.params, one['state'].params))
        e3[f'K{K}'] = {'params': c_params, 'update_rel_diff': upd['rel_diff'], 'opt_state': c_opt,
                       'step': [int(s_acc.step), int(s_off.step)],
                       'info': {k: [float(i_acc[k]), float(i_off[k])] for k in i_off}}
        ok3 &= (c_params['same_tree'] and c_opt['same_tree'] and int(s_acc.step) == int(s_off.step) == 1
                and upd['rel_diff'] < 1e-3 and c_opt['rel_diff'] < 1e-4
                and abs(float(i_acc['loss']) - float(i_off['loss'])) < 1e-5 * float(i_off['loss'])
                and abs(float(i_acc['grad_norm']) - float(i_off['grad_norm'])) < 1e-4 * float(i_off['grad_norm']))
        del s_acc
    e3['seconds'] = round(time.time() - t0, 1)
check('e3_full_update_accum_equals_openpi_train_step', ok3, e3)

# ---------------------------------------------------------------- e4: data parallel over 4 devices
t0 = time.time()
four = setup(4)
init_same = compare(four['state'], one['state'], tree=False)
batch4 = jax.device_put(host, four['ds'])
with v2.sharding.set_mesh(four['mesh']):
    s_dp, i_dp = jax.jit(functools.partial(v2.official_train.train_step, config),
                         in_shardings=(four['rep'], four['ssh'], four['ds']),
                         out_shardings=(four['ssh'], four['rep']))(rng, four['state'], batch4)
    mb4 = jax.device_put(v2.split_micro(host, 2), four['dsm'])
    s_dpa, i_dpa = jax.jit(functools.partial(v2.accum_train_step, config),
                           in_shardings=(four['rep'], four['ssh'], four['dsm']),
                           out_shardings=(four['ssh'], four['rep']))(rng, four['state'], mb4)
upd_ref = jax.tree.map(lambda a, b: a - b, s_off.params, one['state'].params)
e4 = {'initial_state_4dev_vs_1dev': init_same,
      'dp_vs_1dev': {'update_rel_diff': compare(jax.tree.map(lambda a, b: a - b, s_dp.params, four['state'].params), upd_ref)['rel_diff'],
                     'opt_state': compare(s_dp.opt_state, s_off.opt_state),
                     'info': {k: [float(i_dp[k]), float(i_off[k])] for k in i_off}},
      'dp_accum2_vs_1dev': {'update_rel_diff': compare(jax.tree.map(lambda a, b: a - b, s_dpa.params, four['state'].params), upd_ref)['rel_diff'],
                            'opt_state': compare(s_dpa.opt_state, s_off.opt_state),
                            'info': {k: [float(i_dpa[k]), float(i_off[k])] for k in i_off}},
      'state_shardings_replicated_on_4': all(x.sharding.is_fully_replicated and len(x.sharding.device_set) == 4
                                             for x in jax.tree.leaves(s_dp)),
      'seconds': round(time.time() - t0, 1)}
ok4 = init_same.get('bitwise_equal') and e4['state_shardings_replicated_on_4']
for k in ('dp_vs_1dev', 'dp_accum2_vs_1dev'):
    ok4 &= e4[k]['update_rel_diff'] < 1e-3 and e4[k]['opt_state']['rel_diff'] < 1e-4 and \
        abs(e4[k]['info']['loss'][0] - e4[k]['info']['loss'][1]) < 1e-5 * e4[k]['info']['loss'][1]
check('e4_data_parallel_4_devices_equals_1_device', ok4, e4)
del s_dpa, one

# ---------------------------------------------------------------- e5: resumable checkpoint round trip (4 devices)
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
                       in_shardings=(four['rep'], state_sharding, four['ds']), out_shardings=(state_sharding, four['rep']))

    with v2.sharding.set_mesh(four['mesh']):
        n_a, i_a = step_fn(four['ssh'])(rng, s_dp, batch4b)
        n_b, i_b = step_fn(ssh)(rng, restored, batch4b)
    c_next = compare(n_b, n_a, tree=False)
    c_rt['leaf_paths_equal'] = paths_equal
    # a wrong leaf record must be refused
    bad = [dict(r) for r in rec]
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

summary = {'test': 'test_v2_model', 'train_mt_v2_sha256': hashlib.sha256((MT / 'train_mt_v2.py').read_bytes()).hexdigest(),
           'model': 'pi0.5, paligemma_variant=dummy, action_expert_variant=dummy (SigLIP So400m), random init',
           'params': None, 'devices': [str(d) for d in DEVS], 'batch': [list(map(str, w)) for w in ids],
           'seconds': round(time.time() - t_start, 1), 'results': results, 'details': details,
           'all_passed': all(results.values())}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'test_v2_model.json').write_text(json.dumps(summary, indent=1, default=str))
print('SUMMARY', json.dumps({k: summary[k] for k in ('seconds', 'all_passed')}), flush=True)
sys.exit(0 if summary['all_passed'] else 1)
