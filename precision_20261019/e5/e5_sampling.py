"""E5 inference modes for round-3 pi0.5 policies (2026-10-19, PLACEMENT_PRECISION_PLAN_20261019.md item 1).

One place that defines how an action chunk is drawn, imported by serve_v6.py (online) and by the offline gate
(e5_offline_dump.py), so both use the same code:

  sample10  10 Euler steps from noise = jax.random.normal(key, (B,16,32)), key from the official sample seed.
            This is the unchanged V2Predictor.sample jit (what serve_v4 serves).
  zero1     1 Euler step from t=1 with noise = zeros (B,16,32): x0 = 0 - 1 * v(0, t=1) ~ E[a|o] for an
            L2-optimal velocity field. Does not use the seed (deterministic).
  steps1    1 Euler step from t=1 with the same seeded noise sample10 would use (noise=None path of
            pi0.sample_actions, i.e. jax.random.normal(key, (B,16,32))).
  mean8     V3Candidate(samples=8, selection='mean') over sample10 draws (existing code, not redefined here).

Nothing here reads simulator state, demonstration files or scene identity. The model, params, observation
encoding and post-processing are the predictor's own; only the jitted sampler differs for zero1/steps1.
"""
import copy
import json
import hashlib

MODES = {
    'sample10': dict(num_steps=10, noise='jax.random.normal(key, (B,16,32)), key = fold_in(key(seed low32), seed high32)',
                     samples=1, selection='none', seed_mode='sample_seed'),
    'zero1': dict(num_steps=1, noise='zeros (B,16,32) float32; the sample seed is not used',
                  samples=1, selection='none', seed_mode='deterministic'),
    'steps1': dict(num_steps=1, noise='jax.random.normal(key, (B,16,32)), same draw as sample10',
                   samples=1, selection='none', seed_mode='sample_seed'),
    'mean8': dict(num_steps=10, noise='8 sample10 draws: key (B=1) and fold_in(key, 1) (B=7)',
                  samples=8, selection='mean', seed_mode='sample_seed'),
}
ZERO1_SEED_MAPPING = 'deterministic: noise=zeros(B,16,32), one Euler step from t=1 (pi0 sample_actions num_steps=1); seed echoed, not used'


def mode_spec_digest(mode):
    """sha256 of the canonical JSON mode description (enters the artifact identity)."""
    spec = dict(MODES[mode], mode=mode)
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def redirect_jax_cache(jax, path):
    """Keep this process's persistent XLA compilation cache in `path` (V2Predictor would otherwise point it at the
    shared comparison/jax-cache). Must be called before the predictor is built."""
    path.mkdir(parents=True, exist_ok=True)
    if getattr(jax.config, '_e5_redirect', None) is None:
        orig = jax.config.update

        def update(name, value):
            if name == 'jax_compilation_cache_dir':
                value = str(jax.config._e5_redirect)
            return orig(name, value)
        jax.config.update = update
    jax.config._e5_redirect = path
    jax.config.update('jax_compilation_cache_dir', str(path))


def one_step_sampler(predictor, zero_noise):
    """A new jit with the signature of V2Predictor.sample(params, rng, observation): one Euler step from t=1."""
    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx
    graph = predictor.graph

    @jax.jit
    def sample(params, rng, observation):
        model = nnx.merge(graph, params)
        model.eval()
        noise = None
        if zero_noise:
            noise = jnp.zeros((observation.state.shape[0], model.action_horizon, model.action_dim), jnp.float32)
        return model.sample_actions(rng, observation, num_steps=1, noise=noise)
    return sample


def predictor_for(predictor, mode):
    """The predictor a candidate in `mode` uses. sample10/mean8: the predictor itself (unchanged 10-step jit).
    zero1/steps1: a shallow copy sharing params, normalization and tokenizer, whose `sample` is the one-step jit,
    so V3Predictor.predict / V3Candidate.raw run unchanged around it."""
    assert mode in MODES, mode
    if mode in ('sample10', 'mean8'):
        return predictor
    proxy = copy.copy(predictor)
    proxy.sample = one_step_sampler(predictor, zero_noise=(mode == 'zero1'))
    proxy.inference_mode = mode
    return proxy
