"""Does an executable loaded from JAX's persistent compilation cache compute the same as a fresh compile? (CPU)
Run twice with the same JAX_COMPILATION_CACHE_DIR (first run writes, second loads) and compare the printed hashes."""
import hashlib
import os
import sys
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_compilation_cache_dir', sys.argv[1])
jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
jax.config.update('jax_persistent_cache_min_entry_size_bytes', 0)


@jax.jit
def draws(key):
    a, b, c = jax.random.split(key, 3)
    keys = jax.random.split(a, 8)
    return (jax.random.normal(b, (8, 16, 32)), jax.random.beta(c, 1.5, 1, (8,)),
            jax.vmap(lambda k: jax.random.uniform(k, (4,)))(keys))


@jax.jit
def matmul(x, w):
    return jnp.tanh(x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32).sum()


out = draws(jax.random.key(7))
x = np.random.default_rng(0).normal(size=(256, 1152)).astype(np.float32)
w = np.random.default_rng(1).normal(size=(1152, 1152)).astype(np.float32) / 30
print('DRAWS', [hashlib.sha256(np.asarray(o).tobytes()).hexdigest()[:12] for o in out], flush=True)
print('MATMUL', repr(float(matmul(x, w))), flush=True)
print('threefry_partitionable', jax.config.jax_threefry_partitionable, 'jax', jax.__version__, flush=True)


@jax.jit
def beta_stats(key):
    t = jax.random.beta(key, 1.5, 1, (1_000_000,))
    return t.mean(), t.var(), t.min(), t.max(), (t < 0.5).mean()


print('BETA_STATS', [round(float(v), 5) for v in beta_stats(jax.random.key(11))],
      'expected mean 0.6 var 0.06857 P(t<0.5) 0.35355', 'backend', jax.default_backend(), flush=True)
