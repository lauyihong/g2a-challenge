"""AUX-src JAX pieces (2026-10-19, PLACEMENT_PRECISION_PLAN_20261019.md rank 3). Nothing in openpi or in the frozen
trainers is modified.

Pattern copied (not imported) from evaluation/pi05_v4_20261015/sf_jax.py (E3 Spatial Forcing): the head is a separate
pytree with its own AdamW and is never part of the openpi TrainState, so checkpoints, weight loading, gradient clipping
and the served model are exactly those of comparison_pi05_v3.py (E1); a head-only pre-fit on the frozen model; the train
step is a line-for-line copy of openpi scripts/train.py train_step. Differences to SF:
  * the head reads the ACTION EXPERT output: suffix_out[:, -16:] (pi0.py:209-212), 16 tokens x 1024 after the action
    expert's final adaRMS norm, i.e. exactly the input of action_out_proj;
  * the shared-parameter set of the beta calibration is EVERY model parameter except action_out_proj (sf_jax.shared_mask
    only counts SigLIP, the embedder and PaliGemma blocks [0, k), which does not fit a head on the action expert).

Head input pass (no x_t label leakage): the aux batch goes through exactly the computation of the first denoising step of
pi0.sample_actions(noise=0, num_steps=1) - prefix pass -> KV cache, then the 16 suffix tokens at time t = 1 with
x_t = 0 - i.e. the E5 'zero1' operating point. The training x_t = t*noise + (1-t)*actions (which contains the future
grasp commands) is never seen by the head.

Head: per token, LayerNorm(1024) -> Dense(1024, 256) -> GELU(erf) -> Dense(256, 3); all 16 tokens are supervised with the
same label (dx, dy, dyaw of the source block, normalised), Huber(delta) averaged over tokens, dimensions and rows; the
evaluation prediction is the mean over the 16 tokens.

Loss of a training step:
  L_action = mean(pi0.compute_loss(rng_E1, main batch))           [unmodified; E1's batch and E1's rng]
  L_aux    = Huber(head(zero-noise suffix_out(aux batch)) - label)  [aux batch: own numpy + jax RNG streams]
  model gradient = grad(L_action + beta * L_aux); head gradient = grad_head(L_aux) (unweighted, see aux_train_step)
so E1's sampler and E1's model rng are untouched: at any beta the step-1 action loss is E1's, and at beta = 0 every
parameter update is E1's while the head still learns (probe-only control).
The trainer runs beta == 0 as two programs per step (head_step on the pre-update parameters, then openpi's own
train_step): on GPU a different compiled program can move the bfloat16 action loss in its last bits (GPU5 smoke
2026-10-19: forward-only compute_loss 8.8e-7 relative, a restricted value_and_grad 1.4e-3 relative vs E1's step 1), so
the split path is what can reproduce E1's step losses bit-for-bit. aux_train_step(beta=0) stays equivalent (CPU test).
"""
import dataclasses

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

from openpi.models import model as _model
from openpi.models import pi0 as _pi0

N_OUT = 3
HIDDEN = 256
NOT_SHARED = 'action_out_proj'


# ---------------------------------------------------------------- head
def head_init(key, d_in, d_hidden=HIDDEN, d_out=N_OUT):
    """LayerNorm(d_in) -> Linear(d_in, d_hidden) -> GELU -> Linear(d_hidden, d_out); xavier-uniform kernels, zero biases."""
    k1, k2 = jax.random.split(key)
    xavier = jax.nn.initializers.xavier_uniform()
    return {'ln_scale': jnp.ones((d_in,), jnp.float32), 'ln_bias': jnp.zeros((d_in,), jnp.float32),
            'w1': xavier(k1, (d_in, d_hidden), jnp.float32), 'b1': jnp.zeros((d_hidden,), jnp.float32),
            'w2': xavier(k2, (d_hidden, d_out), jnp.float32), 'b2': jnp.zeros((d_out,), jnp.float32)}


def head_apply(p, h, eps=1e-5):
    """h [..., d_in] (any float dtype) -> [..., d_out] float32."""
    h = h.astype(jnp.float32)
    mu = jnp.mean(h, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(h - mu), axis=-1, keepdims=True)
    h = (h - mu) * jax.lax.rsqrt(var + eps) * p['ln_scale'] + p['ln_bias']
    h = jax.nn.gelu(h @ p['w1'] + p['b1'], approximate=False)
    return h @ p['w2'] + p['b2']


def huber(x, delta):
    a = jnp.abs(x)
    return jnp.where(a <= delta, 0.5 * jnp.square(x), delta * (a - 0.5 * delta))


def aux_loss_value(pred_tokens, labels, delta):
    """pred_tokens [B, H, 3], labels [B, 3] (normalised) -> mean Huber over rows, tokens and dimensions."""
    return jnp.mean(huber(pred_tokens - labels[:, None, :].astype(jnp.float32), delta))


# ---------------------------------------------------------------- zero-noise suffix pass (= sample_actions step 1, noise 0)
def zero_noise_suffix(model, observation):
    """pi0.Pi0.sample_actions(noise=zeros, num_steps=1) up to suffix_out (pi0.py:225-267), for an already
    preprocessed observation. Returns suffix_out[:, -action_horizon:] [B, H, width]; action_out_proj of it is v at t=1."""
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
    batch_size = observation.state.shape[0]
    x_t = jnp.zeros((batch_size, model.action_horizon, model.action_dim), jnp.float32)
    time = jnp.broadcast_to(jnp.asarray(1.0, jnp.float32), (batch_size,))
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, x_t, time)
    suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
    prefix_to_suffix = einops.repeat(prefix_mask, 'b p -> b s p', s=suffix_tokens.shape[1])
    full_attn_mask = jnp.concatenate([prefix_to_suffix, suffix_attn_mask], axis=-1)
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
    (prefix_out, suffix_out), _ = model.PaliGemma.llm(
        [None, suffix_tokens], mask=full_attn_mask, positions=positions, kv_cache=kv_cache, adarms_cond=[None, adarms_cond])
    assert prefix_out is None
    return suffix_out[:, -model.action_horizon:]


def aux_predict(model, head, rng, observation, *, train):
    """Head output per token [B, H, 3] (normalised units). train=True: openpi's training augmentation with `rng`."""
    obs = _model.preprocess_observation(rng if train else None, observation, train=train)
    return head_apply(head, zero_noise_suffix(model, obs))


# ---------------------------------------------------------------- losses and steps
def loss_parts(model, head, train_rng, aux_rng, batch, aux_batch, aux_labels, delta):
    """(action, aux). action = mean(model.compute_loss(train_rng, main batch, train=True)) - exactly openpi train_step's
    loss; aux = Huber of the head on the aux batch (preprocess rng aux_rng, training augmentation)."""
    observation, actions = batch
    action = jnp.mean(model.compute_loss(train_rng, observation, actions, train=True))
    aux = aux_loss_value(aux_predict(model, head, aux_rng, aux_batch, train=True), aux_labels, delta)
    return action, aux


def split_aux_losses(model, head, aux_rng, aux_batch, aux_labels, delta):
    """(aux_model, aux_head): the same Huber value computed twice from one zero-noise suffix pass,
    aux_model = L(stop_gradient(head), features)  -> gradient only into the model,
    aux_head  = L(head, stop_gradient(features))  -> gradient only into the head (UNWEIGHTED by beta)."""
    feats = zero_noise_suffix(model, _model.preprocess_observation(aux_rng, aux_batch, train=True))
    aux_model = aux_loss_value(head_apply(jax.lax.stop_gradient(head), feats), aux_labels, delta)
    aux_head = aux_loss_value(head_apply(head, jax.lax.stop_gradient(feats)), aux_labels, delta)
    return aux_model, aux_head


def aux_train_step(config, beta, delta, head_tx, rng, aux_key, state, head, head_opt, batch, aux_batch, aux_labels):
    """openpi scripts/train.py train_step (same lines, same order, same rng use) with
        model gradient = grad_model(L_action + beta * L_aux),   head gradient = grad_head(L_aux)  (unweighted).
    sf_jax.sf_train_step gives its projector weight * grad(L_align); with Adam that is the same update up to eps, but it
    leaves the head untrained at beta = 0. Here the head always learns L_aux, so a beta = 0 run is E1 plus a probe that
    follows E1's features (a control for the gate), and the head's step size does not depend on beta.
    beta is a static Python float; at beta == 0 the aux term is not added to the model loss at all (the features enter
    the head only through stop_gradient), so every model update is exactly openpi's train_step on E1's batch.
    The head has its own optimizer; config.optimizer (incl. clip_by_global_norm) sees only the model gradient.
    info['loss'] is the action loss (E1's 'loss'); info['grad_norm'] the norm of the model gradient of the total."""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    train_rng = jax.random.fold_in(rng, state.step)
    aux_rng = jax.random.fold_in(aux_key, state.step)
    observation, actions = batch

    def loss_fn(model, head, rng, observation, actions):
        action = jnp.mean(model.compute_loss(rng, observation, actions, train=True))
        aux_model, aux_head = split_aux_losses(model, head, aux_rng, aux_batch, aux_labels, delta)
        total = action + aux_head if beta == 0 else action + beta * aux_model + aux_head
        return total, (action, aux_head)

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (_, (loss, aux)), (grads, head_grads) = nnx.value_and_grad(loss_fn, argnums=(diff_state, 1), has_aux=True)(
        model, head, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(new_state, ema_params=jax.tree.map(
            lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params))

    head_updates, new_head_opt = head_tx.update(head_grads, head_opt, head)
    new_head = optax.apply_updates(head, head_updates)
    info = {'loss': loss, 'grad_norm': optax.global_norm(grads), 'aux_loss': aux,
            'head_grad_norm': optax.global_norm(head_grads)}
    return new_state, new_head, new_head_opt, info


def head_step(head_tx, delta, model_def, params, aux_key, step, head, head_opt, aux_batch, aux_labels):
    """The head half of aux_train_step(beta=0) as its own program (the trainer's beta == 0 path):
    features = stop_gradient(zero-noise suffix pass of the CURRENT, pre-update model in train mode) on the aux batch with
    the augmentation rng fold_in(aux_key, step); head update with grad_head(L_aux) through head_tx. The model step of
    that training step is then the unmodified openpi train_step (separate jit, = comparison_pi05_v3.py / E1), so the
    model trajectory of a beta = 0 run is E1's by construction, not only up to XLA fusion differences."""
    model = nnx.merge(model_def, params)
    model.train()
    aux_rng = jax.random.fold_in(aux_key, step)
    feats = jax.lax.stop_gradient(zero_noise_suffix(model, _model.preprocess_observation(aux_rng, aux_batch, train=True)))

    def loss_fn(head):
        return aux_loss_value(head_apply(head, feats), aux_labels, delta)
    loss, grads = jax.value_and_grad(loss_fn)(head)
    updates, head_opt = head_tx.update(grads, head_opt, head)
    return optax.apply_updates(head, updates), head_opt, {'aux_loss': loss, 'head_grad_norm': optax.global_norm(grads)}


def prefit_step(head_tx, delta, model_def, params, rng, head, head_opt, aux_batch, aux_labels):
    """Head-only step on the frozen model (stage 0). rng = preprocess rng of the aux batch (training augmentation)."""
    model = nnx.merge(model_def, params)
    model.eval()
    obs = _model.preprocess_observation(rng, aux_batch, train=True)
    feats = jax.lax.stop_gradient(zero_noise_suffix(model, obs))

    def loss_fn(head):
        return aux_loss_value(head_apply(head, feats), aux_labels, delta)
    loss, grads = jax.value_and_grad(loss_fn)(head)
    updates, head_opt = head_tx.update(grads, head_opt, head)
    return optax.apply_updates(head, updates), head_opt, {'aux_loss': loss, 'head_grad_norm': optax.global_norm(grads)}


def predict_eval(model_def, params, head, observation):
    """No augmentation (train=False), zero-noise t=1 pass: token-mean head prediction [B, 3] (normalised units)."""
    model = nnx.merge(model_def, params)
    model.eval()
    return jnp.mean(aux_predict(model, head, None, observation, train=False), axis=1)


# ---------------------------------------------------------------- gradient diagnostics / beta calibration
def path_names(path):
    return [str(getattr(k, 'key', getattr(k, 'name', k))) for k in path]


def is_shared(path):
    """AUX shared set: every model parameter except action_out_proj (the only parameter the aux loss cannot reach)."""
    return path_names(path)[0] != NOT_SHARED


def gradient_sq_norms(trainable_filter, which, delta, group, model_def, params, head, train_rng, aux_rng,
                      batch, aux_batch, aux_labels):
    """Diagnostic on fixed batches and rngs (changes nothing): squared global norms (total, shared) of the model gradient
    of L_action ('action') or of the UNWEIGHTED L_aux ('aux'), restricted to the parameters matching `group` (an nnx
    filter; None = all trainable). Summing the squares over a partition of the parameters gives the full norms (the
    low-memory path); the run itself uses group=None."""
    model = nnx.merge(model_def, params)
    model.train()

    def loss_fn(model):
        if which == 'action':
            observation, actions = batch
            return jnp.mean(model.compute_loss(train_rng, observation, actions, train=True))
        assert which == 'aux', which
        return aux_loss_value(aux_predict(model, head, aux_rng, aux_batch, train=True), aux_labels, delta)

    flt = trainable_filter if group is None else nnx.All(trainable_filter, group)
    grads = nnx.grad(loss_fn, argnums=nnx.DiffState(0, flt))(model)
    leaves = jax.tree_util.tree_flatten_with_path(grads)[0]
    total = sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for _, x in leaves)
    shared = sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for p, x in leaves if is_shared(p))
    return total, shared


def lowmem_groups():
    """A partition of the model parameters for the low-memory (grouped) gradient-norm path. Largest group: the PaliGemma
    MLP gating kernel, 1.21 B parameters (4.8 GB fp32); the run itself uses one group (all parameters)."""
    from openpi.shared import nnx_utils
    g1 = nnx_utils.PathRegex('PaliGemma/llm/layers/mlp/gating_einsum')
    g2 = nnx_utils.PathRegex('PaliGemma/llm/(layers/mlp/linear|embedder/.*)')
    return {'paligemma_mlp_gating': g1, 'paligemma_mlp_linear_and_embedder': g2, 'rest': nnx.Not(nnx.Any(g1, g2))}


def beta_from_norms(act_shared_sq, aux_shared_sq, target):
    """One beta: target = beta * ||g_aux|| / ||g_action|| on the shared parameters (root-mean-square over the calibration
    batches)."""
    import numpy as np
    act, aux = float(np.sqrt(np.mean(act_shared_sq))), float(np.sqrt(np.mean(aux_shared_sq)))
    assert act > 0 and aux > 0, (act, aux)
    return target * act / aux, act, aux
