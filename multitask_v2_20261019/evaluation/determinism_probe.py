"""Cross-process determinism probe (CPU, 1 host device, dummy pi0.5; part of run_cpu_tests.sh): prints checksums of the initial params, of a
fixed host batch, of openpi's per-sample loss and of one train step. Run twice and compare the printed lines."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['MT2_CPU_DEVICES'] = '1'
import functools
import hashlib
import importlib.util
import sys
from pathlib import Path
import numpy as np

MT = Path('/nvme4/tower-challenge-training/comparison_mt')
spec = importlib.util.spec_from_file_location('train_mt_v2', MT / 'train_mt_v2.py')
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
jax, nnx = v2.jax, v2.nnx
DTYPE = sys.argv[1] if len(sys.argv) > 1 else 'bfloat16'


def h(tree):
    m = hashlib.sha256()
    for x in jax.device_get(jax.tree.leaves(tree)):
        m.update(np.ascontiguousarray(np.asarray(x)).tobytes())
    return m.hexdigest()[:16]


tok = v2.tokenizer.PaligemmaTokenizer(max_len=128)
data = v2.MTData(str(MT / 'data_protocol_mt.json'), str(MT / 'norms_mt.npz'), tok, phase_input='events', sampling='proportional')
ids = [data.ids['train'][t][7] for t in (data.tasks + data.tasks)[:8]]
host = data.batch(ids)
print('HOST_BATCH', h(host), flush=True)
mc = v2.pi0_config.Pi0Config(pi05=True, action_horizon=16, action_dim=32, max_token_len=128, discrete_state_input=True,
                             paligemma_variant='dummy', action_expert_variant='dummy', dtype=DTYPE)
config = v2.C.TrainConfig(name='p', exp_name='p', model=mc, weight_loader=v2.weight_loaders.NoOpWeightLoader(),
                          lr_schedule=v2.optimizer.CosineDecaySchedule(warmup_steps=1, peak_lr=1e-4, decay_steps=10, decay_lr=1e-5),
                          freeze_filter=nnx.Nothing, ema_decay=None, seed=42, batch_size=8, num_train_steps=10,
                          wandb_enabled=False, fsdp_devices=1)
rng, init_rng = jax.random.split(jax.random.key(42))
mesh = v2.sharding.make_mesh(1)
state, _ = v2.official_train.init_train_state(config, init_rng, mesh, resume=False)
print('INIT_PARAMS', h(state.params), flush=True)
batch = jax.device_put(host, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(v2.sharding.DATA_AXIS)))


@jax.jit
def fwd(params, obs, act):
    m = nnx.merge(state.model_def, params)
    m.eval()
    return m.compute_loss(jax.random.key(7), obs, act, train=False)


with v2.sharding.set_mesh(mesh):
    for k in range(3):
        l = np.asarray(fwd(state.params, *batch))
        print('FWD_EVAL', k, hashlib.sha256(l.tobytes()).hexdigest()[:16], repr(float(l.mean())), flush=True)
    s1, i1 = jax.jit(functools.partial(v2.official_train.train_step, config))(rng, state, batch)
    print('STEP1', repr(float(i1['loss'])), repr(float(i1['grad_norm'])), h(s1.params), flush=True)
    for K in (2,):
        dsm = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, v2.sharding.DATA_AXIS))
        mb = jax.device_put(v2.split_micro(host, K), dsm)
        fn = jax.jit(functools.partial(v2.accum_train_step, config))
        for k in range(2):
            sa, ia = fn(rng, state, mb)
            print('ACCUM', K, k, repr(float(ia['loss'])), repr(float(ia['grad_norm'])), h(sa.params), flush=True)
        la, ga = jax.jit(functools.partial(v2.accum_loss_and_grads, config))(rng, state, mb)
        print('ACCUM_GRADS', K, repr(float(la)), h(ga), flush=True)
print('CACHE_DIR', jax.config.jax_compilation_cache_dir, flush=True)
