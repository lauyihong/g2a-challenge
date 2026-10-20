"""Attention-mass instrumentation for openpi pi0.5 (ATT-census, 2026-10-19). Diagnostic processes ONLY.

openpi.models.gemma.Block builds `Attention(configs=..., name="attn")` by looking the module global up at call
(trace) time (gemma.py:297). patched() temporarily rebinds that global to CensusAttention, a subclass whose
__call__ is a line-for-line copy of gemma.Attention.__call__ (gemma.py sha256 pinned below) except that
  * the float32 softmax is kept in a named variable before the cast that the original applies, and
  * in a call that READS a kv-cache (the suffix / action-expert pass of sample_actions), the second return value
    (normally the concatenated (k, v), which sample_actions discards) is (k, probs_f32) with probs rearranged to
    [B, T, heads, S]. nn.scan stacks it over the 18 layers, so the llm call returns [L, B, T, heads, S].
The prefix pass (no kv-cache input) returns (k, v) unchanged, so the cache the suffix pass reads is untouched.
Parameter names/paths do not change (same submodule names, same 'attn' scope). The served code never imports this.

zero1_census() is pi0.Pi0.sample_actions(num_steps=1, noise=0) written out without the while_loop (one Euler step
from t=1 with x_1 = 0: x_0 = -v(x=0, t=1)), returning x_0 and the per-layer attention probabilities of the 16
action (suffix) queries. Bit-equality against the unpatched official sample_actions is checked by run_census.py.
"""
import contextlib
import hashlib
import inspect
import pathlib

import einops
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.gemma as G
import openpi.models.model as _model
import openpi.models.pi0 as _pi0

GEMMA_SHA256 = '7e42ada4ae7e9995f0ef3e33a0c224758323c2015e2d9d72ec15726a8a001d2a'
PI0_SHA256 = '24b32d7c6ed5e409459afa8ca5af96a4dae09c2dcdf48e828907e411f4f12342'
_ORIGINAL = G.Attention
assert hashlib.sha256(pathlib.Path(G.__file__).read_bytes()).hexdigest() == GEMMA_SHA256, 'gemma.py changed; re-review'
assert hashlib.sha256(pathlib.Path(_pi0.__file__).read_bytes()).hexdigest() == PI0_SHA256, 'pi0.py changed; re-review'
ORIGINAL_CALL_SHA256 = hashlib.sha256(inspect.getsource(_ORIGINAL.__call__).encode()).hexdigest()

# Key groups of the action queries (codes used in the census arrays).
GROUPS = ('cam_base_0_rgb', 'cam_left_wrist_0_rgb', 'cam_right_wrist_0_rgb', 'text', 'state', 'pad', 'action')
CAMERA_GROUPS = (0, 1, 2)


class CensusAttention(_ORIGINAL):
    """gemma.Attention with the suffix-pass attention probabilities exported through the kv slot."""

    @nn.compact
    def __call__(self, xs, positions, attn_mask, kv_cache):
        # --- verbatim from gemma.Attention.__call__ (gemma.py sha256 GEMMA_SHA256) ---
        assert all(config.head_dim == self.configs[0].head_dim for config in self.configs)
        assert all(config.num_heads == self.configs[0].num_heads for config in self.configs)
        assert all(config.num_kv_heads == self.configs[0].num_kv_heads for config in self.configs)

        dtype = next(x.dtype for x in xs if x is not None)  # original dtype, could be half-precision

        qkvs = []
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is None:
                continue
            if config.num_kv_heads == config.num_heads:
                qkv_einsum = G.lora.Einsum(
                    shape=(3, config.num_heads, config.width, config.head_dim),
                    name=G._name("qkv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                qkvs.append(qkv_einsum("BSD,3KDH->3BSKH", x))
            else:
                q_einsum = G.lora.Einsum(
                    shape=(config.num_heads, config.width, config.head_dim),
                    name=G._name("q_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                    lora_config=config.lora_configs.get("attn"),
                )
                q = q_einsum("BTD,NDH->BTNH", x)
                kv_einsum = G.lora.Einsum(
                    shape=(2, config.num_kv_heads, config.width, config.head_dim),
                    name=G._name("kv_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0, 1)),
                    lora_config=config.lora_configs.get("attn"),
                )
                k, v = kv_einsum("BSD,2KDH->2BSKH", x)
                qkvs.append((q, k, v))

        q, k, v = (jnp.concatenate(y, axis=1) for y in zip(*qkvs, strict=True))

        q = G._apply_rope(q, positions=positions)
        q *= self.configs[0].head_dim ** -0.5

        k = G._apply_rope(k, positions=positions)

        # should still be half-precision here (if input was half-precision)
        assert q.dtype == k.dtype == v.dtype == dtype

        reads_cache = kv_cache is not None
        if kv_cache is not None:
            cache_k, cache_v = kv_cache
            k = jnp.concatenate([cache_k, k], axis=1)
            v = jnp.concatenate([cache_v, v], axis=1)

        q = einops.rearrange(q, "B T (K G) H -> B T K G H", K=self.configs[0].num_kv_heads)
        logits = jnp.einsum("BTKGH,BSKH->BKGTS", q, k, preferred_element_type=jnp.float32)

        if attn_mask.shape != (q.shape[0], 1, q.shape[1], k.shape[1]):
            raise ValueError(
                f"Attention mask with shape {attn_mask.shape} but shapes for q and k are: {q.shape} and {k.shape}"
            )

        # big_neg = jnp.finfo(logits.dtype).min
        big_neg = -2.3819763e38  # See gemma/modules.py
        masked_logits = jnp.where(attn_mask[:, :, None, :, :], logits, big_neg)

        probs_f32 = jax.nn.softmax(masked_logits, axis=-1)          # census: same op, kept before the cast
        probs = probs_f32.astype(dtype)

        encoded = jnp.einsum("BKGTS,BSKH->BTKGH", probs, v)
        encoded = einops.rearrange(encoded, "B T K G H -> B T (K G) H")

        out = []
        start = 0
        for i, (x, config) in enumerate(zip(xs, self.configs, strict=True)):
            if x is not None:
                end = start + x.shape[1]
                out_einsum = G.lora.Einsum(
                    shape=(config.num_heads, config.head_dim, config.width),
                    name=G._name("attn_vec_einsum", i),
                    init_fn=nn.initializers.lecun_normal(in_axis=(-3, -2), out_axis=-1),
                    lora_config=config.lora_configs.get("attn"),
                )
                out.append(out_einsum("BTNH,NHD->BTD", encoded[:, start:end]))
                start = end
            else:
                out.append(None)

        # --- census export (only in a pass that read a kv-cache; its returned cache is discarded by pi0) ---
        if reads_cache:
            return out, (k, einops.rearrange(probs_f32, "B K G T S -> B T (K G) S"))
        return out, (k, v)


@contextlib.contextmanager
def patched():
    """Rebind openpi.models.gemma.Attention to CensusAttention for the duration (affects functions TRACED inside)."""
    assert G.Attention is _ORIGINAL, 'nested or leaked patch'
    G.Attention = CensusAttention
    try:
        yield
    finally:
        G.Attention = _ORIGINAL


def is_patched():
    return G.Attention is not _ORIGINAL


def zero1_core(model, observation):
    """pi0 sample_actions(num_steps=1, noise=zeros) without the while_loop. Returns (x_0, second output of the
    suffix-pass llm call, prefix_mask). Unpatched, the second output is the discarded (k, v); inside patched() it is
    (k, probs [L, B, 16, heads, S])."""
    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0
    batch_size = observation.state.shape[0]
    noise = jnp.zeros((batch_size, model.action_horizon, model.action_dim))

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    x_t, time = noise, 1.0
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
        observation, x_t, jnp.broadcast_to(time, batch_size))
    suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
    prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
    full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (prefix_out, suffix_out), census = model.PaliGemma.llm(
        [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache,
        adarms_cond=[None, adarms_cond])
    assert prefix_out is None
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon:])
    x_0 = x_t + dt * v_t
    return x_0, census, prefix_mask


def zero1_census(model, observation, group_onehot):
    """zero1_core plus the attention census. Must be TRACED inside patched().

    group_onehot: float32 [B, S_prefix + 16, len(GROUPS)] one-hot key groups.
    Returns (x_0 [B, 16, 32], mass [L, B, heads, groups] = attention mass of the action queries on each key group,
    averaged over the 16 action queries, prefix_mask).
    """
    assert is_patched(), 'zero1_census must be traced inside patched()'
    x_0, census, prefix_mask = zero1_core(model, observation)
    probs = census[1]                                   # [L, B, T=16, heads, S]
    assert probs.ndim == 5 and probs.shape[-1] == group_onehot.shape[1], (probs.shape, group_onehot.shape)
    # HIGHEST: the default f32 GPU matmul precision (TF32 on Hopper) made the group masses sum to 1 only within 4e-4
    mass = jnp.einsum('lbtns,bsg->lbng', probs, group_onehot, precision=jax.lax.Precision.HIGHEST) / probs.shape[2]
    return x_0, mass, prefix_mask


def key_groups(tokenizer, tokenized_prompt, tokenized_prompt_mask, n_image_tokens, image_keys, action_horizon):
    """Per-sample key-group codes [B, S] for the prefix (images in image_keys order, then 128 language slots) and
    the action suffix. Language slots are split into the discretized-state tokens (between 'State:' and ';') and
    the remaining text tokens; masked (padding) slots get 'pad'."""
    sp = tokenizer._tokenizer
    out = []
    for toks, mask in zip(np.asarray(tokenized_prompt), np.asarray(tokenized_prompt_mask)):
        n = int(mask.sum())
        assert mask[:n].all() and not mask[n:].any()
        pieces = [sp.id_to_piece(int(t)) for t in toks[:n]]
        joined = ''.join(pieces)
        st = [i for i, p in enumerate(pieces) if 'State' in p]
        assert st, joined
        i0 = st[-1] + 1
        while i0 < n and pieces[i0].strip('▁') in (':', ''):
            i0 += 1
        semi = [i for i in range(i0, n) if ';' in pieces[i]]
        assert semi, joined
        i1 = semi[0]
        state_text = ''.join(pieces[i0:i1]).replace('▁', ' ').strip()
        nums = state_text.split()
        assert nums and all(x.isdigit() for x in nums), state_text
        lang = np.full(len(toks), GROUPS.index('pad'), np.int32)
        lang[:n] = GROUPS.index('text')
        lang[i0:i1] = GROUPS.index('state')
        cams = [np.full(n_image_tokens, GROUPS.index(f'cam_{k}'), np.int32) for k in image_keys]
        out.append(np.concatenate(cams + [lang, np.full(action_horizon, GROUPS.index('action'), np.int32)]))
    return np.stack(out), len(nums)
