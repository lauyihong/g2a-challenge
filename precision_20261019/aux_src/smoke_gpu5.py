"""AUX-src GPU5 smoke on the REAL model (2026-10-19). Run only through `run_aux.sh smoke5` (flock gpu5.lock,
CUDA_VISIBLE_DEVICES=5, XLA_PYTHON_CLIENT_PREALLOCATE=false, XLA_PYTHON_CLIENT_MEM_FRACTION=0.25, triton gemm off).

A full training step (parameters + AdamW state + gradients ~ 53 GB) does not fit in 0.25 x 96 GB, so the update steps
here run the REAL aux_jax.aux_train_step with the trainable set restricted to a parameter subset (optimizer state only
for that subset); the full step is first exercised by `run_aux.sh preflight GPU` on a free GPU0-3 card.
  1. E1's batches and rng exactly as comparison_pi05_v3.py draws them (numpy default_rng(42).integers over the train
     windows; make_batch(train=True) with the events counters; rng = split(key(42))[0]; train_rng = fold_in(rng, step)).
     Initial parameters = G42@15000 through openpi's CheckpointWeightLoader (the values init_train_state merges).
  2a. step-1 action loss, forward only, unmodified model.compute_loss, vs E1's logged step-1 loss;
  2b. the real step's loss function (compute_loss + aux_jax.split_aux_losses) under nnx.value_and_grad, gradient
      restricted to {action_in_proj, action_out_proj, time MLP} + head, beta 0 and 1: action loss vs E1 step 1, aux finite,
      the aux term reaches the model (time MLP gradient differs between beta 0 and 1), head gradient > 0 at beta 0.
  3. head pre-fit (500 steps, run seeds and settings) on the frozen G42@15000 -> validation / train R^2 at the init.
  5. a real-size checkpoint saved through train_aux.save_inference_params (the G42@15000 values) + the config fields
     the servers read + the pre-fitted head apart, for check_ckpt_compat.py (`run_aux.sh compat5`).
  4. indicative beta: full-model gradient norms of L_action and of the unweighted L_aux on the run's 4 calibration
     batches, summed over the aux_jax.lowmem_groups partition (fp32; bf16-cast parameters only if fp32 does not fit).
  6. three REAL aux_train_step updates (E1's batches 1..3, E1's rng, the run's aux sampler/key, pre-fitted head, head
     AdamW) with the trainable set restricted to the action expert (fallback: the projection/time-MLP group):
     6a beta 0 (step-1 loss vs E1 bit-for-bit, head trains), 6b reloaded G42@15000 and beta = the indicative beta
     (step-1 loss vs E1, aux finite, model update differs from 6a).
Writes results/smoke_gpu5.json (+ the scratch checkpoint scratch/smoke_ckpt_g42_resaved/).
"""
import os
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_aux as T  # noqa: E402  (installs the test-split guard, imports comparison_pi05 / openpi)
import aux_common as AC  # noqa: E402
import aux_jax as AJ  # noqa: E402
from train_aux import R, M, nnx, jax, weight_loaders, sharding, PROMPT, C, optimizer  # noqa: E402,F401
import functools  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import types  # noqa: E402
import numpy as np  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402
from flax import traverse_util  # noqa: E402
from openpi.shared import nnx_utils  # noqa: E402
from openpi.models import gemma as _gemma  # noqa: E402
from openpi.training import optimizer as _optimizer  # noqa: E402
from openpi.training import utils as training_utils  # noqa: E402
from pi05_v3_phase import constants  # noqa: E402

E1_RUN = R / 'runs' / T.E1
G42_INIT = R / 'runs' / 'pi05v3_G_events_s42_20261014' / 'checkpoints' / '15000' / 'params'
OUT = HERE / 'results' / 'smoke_gpu5.json'
CKPT_RUN = HERE / 'scratch' / 'smoke_ckpt_g42_resaved'
REPORT = {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'env': {k: os.environ.get(k) for k in (
    'CUDA_VISIBLE_DEVICES', 'XLA_PYTHON_CLIENT_PREALLOCATE', 'XLA_PYTHON_CLIENT_MEM_FRACTION', 'XLA_FLAGS')}, 'checks': {}}
GROUPS = {
    'proj_time': nnx_utils.PathRegex('(action_out_proj|action_in_proj|time_mlp_in|time_mlp_out)/.*'),
    # every gemma_300m expert parameter (gemma._name(..., 1): q_einsum_1, kv_einsum_1, attn_vec_einsum_1, mlp_1,
    # pre_attention_norm_1, pre_ffw_norm_1 under layers/, final_norm_1) + the action/time projections
    'action_expert': nnx_utils.PathRegex('(action_out_proj|action_in_proj|time_mlp_in|time_mlp_out)/.*'
                                         '|PaliGemma/llm/(layers/(.*/)?[^/]*_1(/.*)?|final_norm_1(/.*)?)'),
}


def check(name, ok, **info):
    REPORT['checks'][name] = {'ok': bool(ok), **info}
    print(('PASS ' if ok else 'FAIL ') + name, json.dumps(info, default=AC.json_default)[:1200], flush=True)


def save_report():
    OUT.parent.mkdir(exist_ok=True)
    REPORT['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    REPORT['passed'] = all(c['ok'] for c in REPORT['checks'].values())
    REPORT['code_sha256'] = {n: AC.sha256(HERE / n) for n in ('smoke_gpu5.py', 'train_aux.py', 'aux_jax.py', 'aux_common.py')}
    REPORT['test_guard_checks'] = T.GUARD.checked
    OUT.write_text(json.dumps(REPORT, indent=1, default=AC.json_default))


def memory():
    s = jax.devices()[0].memory_stats() or {}
    return {k: round(s.get(k, 0) / 2**30, 2) for k in ('bytes_in_use', 'peak_bytes_in_use', 'bytes_limit')}


def leaf(params, path):
    return np.asarray(traverse_util.flatten_dict(params.to_pure_dict())[path])


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '5' and os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION') == '0.25', 'GPU5 smoke env only'
    assert jax.device_count() == 1
    assert not OUT.exists(), f'{OUT} exists; refusing to overwrite'
    t0 = time.monotonic()
    jax.config.update('jax_compilation_cache_dir', str(HERE / 'jax-cache'))
    e1cfg = json.loads((E1_RUN / 'config.json').read_text())
    e1prog = {r['step']: r for r in T.read_jsonl(E1_RUN / 'progress.jsonl')}
    E1_STEP1 = e1prog[1]['train_loss']
    REPORT['e1_step1_loss'] = E1_STEP1
    assert e1cfg['init_params'] == str(G42_INIT) and e1cfg['seed'] == 42 and e1cfg['phase_input'] == 'events'
    assert e1cfg['transition_weight'] == 1.0 and e1cfg['batch_size'] == 8 and e1cfg['state_mode'] == 'recorded'

    data = T.TrainValData()
    e1q = dict(np.load(E1_RUN / 'pi_normalization.npz'))
    check('TrainValData normalization == E1 pi_normalization.npz (bitwise)', all(np.array_equal(e1q[k], data.q[k]) for k in e1q))
    batcher = T.Batcher(data, 'events', 'recorded', 0.0, 42, 0)
    train_ids = list(data.ids['train'])
    np_rng = np.random.default_rng(42)          # E1's sampler: steps 1..3
    e1_ids = [[train_ids[i] for i in np_rng.integers(len(train_ids), size=8)] for _ in range(3)]
    e1_batches = [jax.device_put(batcher(ids, train=True)) for ids in e1_ids]
    rng, _ = jax.random.split(jax.random.key(42))
    train_rng = jax.random.fold_in(rng, 0)
    REPORT['e1_step1_batch'] = e1_ids[0]

    mc = T.model_config_for(tiny=False)
    abstract = nnx.eval_shape(mc.create, jax.random.key(0))
    graphdef, abstract_state = nnx.split(abstract)

    def load_params():
        """G42@15000 as init_train_state builds it (CheckpointWeightLoader -> _merge_params casts to the model dtypes)."""
        st = nnx.split(nnx.eval_shape(mc.create, jax.random.key(0)))[1]
        loaded = weight_loaders.CheckpointWeightLoader(str(G42_INIT)).load(st.to_pure_dict())
        st.replace_by_pure_dict(loaded)
        return jax.device_put(st)
    params = load_params()
    n_params = sum(x.size for x in jax.tree.leaves(params))
    REPORT['params'] = n_params
    check('G42@15000 loaded: fp32 parameters, count == E1 config', n_params == e1cfg['params'] and
          {str(x.dtype) for x in jax.tree.leaves(params)} == {'float32'}, params=n_params, memory=memory())
    p0_probe = leaf(params, ('time_mlp_in', 'kernel'))

    trainable = nnx.Param
    labels, meta = AC.load_labels()
    lab = T.labelled_sets(data, batcher, labels)
    n_lab = len(lab['train']['ids'])
    width = _gemma.get_config(mc.action_expert_variant).width
    head0 = AJ.head_init(jax.random.key(4242 + 1), width)
    aux_np = np.random.default_rng(4242)        # the run's aux sampler (--aux-seed 4242, --aux-batch 4): steps 1..3
    aux_sets = []
    for _ in range(3):
        idx = aux_np.integers(n_lab, size=4)
        ob, _ = batcher([lab['train']['ids'][i] for i in idx], train=True)
        aux_sets.append((jax.device_put(ob), jnp.asarray(lab['train']['norm'][idx])))
    aux_key = jax.random.key(4242)
    aux_rng = jax.random.fold_in(aux_key, 0)

    # ---- 2a: forward only, unmodified compute_loss
    @jax.jit
    def forward_loss(p, r, b):
        model = nnx.merge(graphdef, p)
        model.train()
        return jnp.mean(model.compute_loss(r, b[0], b[1], train=True))
    t = time.monotonic()
    fwd = float(forward_loss(params, train_rng, e1_batches[0]))
    check('2a step-1 action loss, forward-only compute_loss == E1 step 1 (bit-for-bit)', fwd == E1_STEP1, loss=repr(fwd),
          e1=repr(E1_STEP1), rel_diff=abs(fwd - E1_STEP1) / E1_STEP1, seconds=round(time.monotonic() - t, 1), memory=memory())

    # ---- 2b: the real step's loss function, gradient restricted to the projection / time-MLP group + head
    def restricted(beta):
        flt = nnx.All(trainable, GROUPS['proj_time'])

        @jax.jit
        def fn(p, head, r, ar, b, ab, al):
            model = nnx.merge(graphdef, p)
            model.train()

            def loss_fn(model, head):
                action = jnp.mean(model.compute_loss(r, b[0], b[1], train=True))
                am, ah = AJ.split_aux_losses(model, head, ar, ab, al, 1.0)
                total = action + ah if beta == 0 else action + beta * am + ah
                return total, (action, ah)
            (_, (action, aux)), (g, hg) = nnx.value_and_grad(loss_fn, argnums=(nnx.DiffState(0, flt), 1), has_aux=True)(model, head)
            flat = traverse_util.flatten_dict(g.to_pure_dict())
            return action, aux, optax.global_norm(g), optax.global_norm(hg), flat[('time_mlp_in', 'kernel')]
        return fn
    tm = {}
    for beta in (0.0, 1.0):
        t = time.monotonic()
        try:
            a, x, gn, hn, tmk = restricted(beta)(params, head0, train_rng, aux_rng, e1_batches[0], *aux_sets[0])
            a, x, gn, hn = (float(v) for v in (a, x, gn, hn))
            tm[beta] = np.asarray(tmk)
            check(f'2b value_and_grad[proj_time + head] beta={beta}: action loss == E1 step 1, aux finite, model and head grads > 0',
                  a == E1_STEP1 and np.isfinite(x) and gn > 0 and hn > 0, action=repr(a), e1=repr(E1_STEP1),
                  rel_diff=abs(a - E1_STEP1) / E1_STEP1, aux=x, model_grad_norm=gn, head_grad_norm=hn,
                  seconds=round(time.monotonic() - t, 1), memory=memory())
        except Exception as error:
            check(f'2b value_and_grad[proj_time] beta={beta} ran', False, error=repr(error)[:800])
    if len(tm) == 2:
        d = float(np.abs(tm[1.0] - tm[0.0]).max())
        check('2b the aux term reaches the model: time_mlp_in gradient differs between beta 1 and beta 0', d > 0, max_abs_diff=d)

    # ---- 3: head pre-fit on the frozen initial model (run settings and seeds)
    prefit_schedule = optimizer.CosineDecaySchedule(warmup_steps=50, peak_lr=1e-4, decay_steps=500, decay_lr=1e-5).create()
    prefit_tx = optax.adamw(prefit_schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    prefit_fn = jax.jit(functools.partial(AJ.prefit_step, prefit_tx, 1.0, graphdef), donate_argnums=(2, 3))
    predict_fn = jax.jit(functools.partial(AJ.predict_eval, graphdef))
    norm_mean, norm_std = labels['norm_mean'], labels['norm_std']

    def scores(head, split, rows=None):
        idl = lab[split]['ids'] if rows is None else [lab[split]['ids'][i] for i in rows]
        preds = []
        for off in range(0, len(idl), 8):
            sub = idl[off:off + 8]
            ob, _ = batcher(sub + [sub[-1]] * (8 - len(sub)), train=False)
            preds.append(np.asarray(predict_fn(params, head, jax.device_put(ob)))[:len(sub)])
        pr = np.concatenate(preds).astype(np.float64) * norm_std + norm_mean
        raw = lab[split]['raw'] if rows is None else lab[split]['raw'][rows]
        order = lab[split]['order'] if rows is None else lab[split]['order'][rows]
        y = raw[:, AC.Y]
        return {'r2': AC.r2_table(raw, pr, order), 'slope_y': float(np.cov(pr[:, AC.Y], y)[0, 1] / np.var(y, ddof=1)),
                'rmse_y_mm': float(np.sqrt(np.mean((pr[:, AC.Y] - y) ** 2))), 'pred_sd_y_mm': float(pr[:, AC.Y].std())}
    train_rows = np.sort(np.random.default_rng(4242 + 2).choice(n_lab, size=256, replace=False))
    t = time.monotonic()
    before = {'validation': scores(head0, 'validation'), 'train_subset': scores(head0, 'train', train_rows)}
    REPORT['eval_seconds_val_plus_train256'] = round(time.monotonic() - t, 1)
    head = jax.tree.map(jnp.array, head0)
    prefit_opt = prefit_tx.init(head)
    prefit_np, prefit_key = np.random.default_rng(4242 + 3), jax.random.key(4242 + 3)
    hist, t = [], time.monotonic()
    for k in range(1, 501):
        idx = prefit_np.integers(n_lab, size=8)
        ab, _ = batcher([lab['train']['ids'][i] for i in idx], train=True)
        head, prefit_opt, info = prefit_fn(params, jax.random.fold_in(prefit_key, k), head, prefit_opt,
                                           jax.device_put(ab), jnp.asarray(lab['train']['norm'][idx]))
        hist.append(float(info['aux_loss']))
    prefit_seconds = time.monotonic() - t
    after = {'validation': scores(head, 'validation'), 'train_subset': scores(head, 'train', train_rows)}
    REPORT['prefit'] = {'steps': 500, 'seconds': round(prefit_seconds, 1), 'loss_first10': float(np.mean(hist[:10])),
                        'loss_last100': float(np.mean(hist[-100:])), 'before': before, 'after': after, 'memory': memory()}
    ridge = json.loads(AC.RIDGE.read_text())
    REPORT['prefit']['gate_rule_applied_at_init_for_reference'] = AC.gate_decision(
        after['validation']['r2']['dy_mm']['pooled'], ridge['gate_reference']['ridge_validation_r2_y_pooled'])
    check('3 head pre-fit on frozen G42@15000 ran (500 steps), loss finite and decreasing',
          np.isfinite(hist).all() and np.mean(hist[-100:]) < np.mean(hist[:10]), seconds=round(prefit_seconds, 1),
          val_r2_y=after['validation']['r2']['dy_mm']['pooled'], train_r2_y=after['train_subset']['r2']['dy_mm']['pooled'],
          val_r2_x=after['validation']['r2']['dx_mm']['pooled'])
    save_report()

    # ---- 5: real-size checkpoint through the trainer's save path
    try:
        CKPT_RUN.mkdir(parents=True, exist_ok=False)
        t = time.monotonic()
        T.save_inference_params(CKPT_RUN / 'checkpoints' / '0' / 'params', params, mc)
        np.savez(CKPT_RUN / 'pi_normalization.npz', **data.q)
        T.write_json(CKPT_RUN / 'config.json', {
            'name': CKPT_RUN.name, 'params': n_params, 'protocol_sha': (R / 'data_protocol.sha256').read_text().strip(),
            'state_mode': 'recorded', 'phase_input': 'events', 'phase_constants': constants(), 'prompt': PROMPT,
            'note': 'GPU5 smoke: G42@15000 parameters re-saved through train_aux.save_inference_params (no training step)'})
        T.write_json(CKPT_RUN / 'final_metrics.json', {'step': 0, 'note': 'smoke checkpoint'})
        (CKPT_RUN / 'aux_head').mkdir()
        np.savez(CKPT_RUN / 'aux_head' / 'step0.npz', step=np.int64(0), **{k: np.asarray(v) for k, v in jax.device_get(head).items()})
        T.write_json(CKPT_RUN / 'smoke_head_scores.json', after)
        check('5 real-size checkpoint saved through save_inference_params (key set == model keys asserted)', True,
              path=str(CKPT_RUN), seconds=round(time.monotonic() - t, 1))
    except Exception as error:
        check('5 real-size checkpoint saved', False, error=repr(error)[:800], tb=traceback.format_exc()[-1500:])
    save_report()

    # ---- 4: indicative beta from grouped full-model gradient norms on the run's calibration batches
    diag_np = np.random.default_rng(4343)
    sets = []
    for j in range(4):   # = train_aux.py's diag_sets (main batch 8 built with train=False, aux batch 4)
        mids = [train_ids[i] for i in diag_np.integers(len(train_ids), size=8)]
        aidx = diag_np.integers(n_lab, size=4)
        ab, _ = batcher([lab['train']['ids'][i] for i in aidx], train=True)
        sets.append((jax.device_put(batcher(mids, train=False)), jax.device_put(ab), jnp.asarray(lab['train']['norm'][aidx]),
                     jax.random.fold_in(jax.random.key(4343), 2 * j), jax.random.fold_in(jax.random.key(4343), 2 * j + 1)))
    lg = AJ.lowmem_groups()
    REPORT['lowmem_group_params'] = {k: int(sum(x.size for x in jax.tree.leaves(params.filter(g)))) for k, g in lg.items()}
    assert sum(REPORT['lowmem_group_params'].values()) == n_params

    def grouped(p, dtype_note):
        out = {'action': [[0.0, 0.0] for _ in sets], 'aux': [[0.0, 0.0] for _ in sets]}
        for gname, g in lg.items():
            for w in ('action', 'aux'):
                fn = jax.jit(functools.partial(AJ.gradient_sq_norms, trainable, w, 1.0, g, graphdef))
                t = time.monotonic()
                for j, (b_, ab_, al_, r1, r2) in enumerate(sets):
                    tot, sh = fn(p, head, r1, r2, b_, ab_, al_)
                    out[w][j][0] += float(tot)
                    out[w][j][1] += float(sh)
                REPORT.setdefault('grouped_timing', []).append({'group': gname, 'which': w, 'dtype': dtype_note,
                                                                'seconds_incl_compile': round(time.monotonic() - t, 1), 'memory': memory()})
                print('GROUP_DONE', gname, w, dtype_note, memory(), flush=True)
        return out
    beta_ind = None
    try:
        try:
            norms, note = grouped(params, 'float32'), 'float32 parameters (exact)'
        except Exception as error:
            REPORT['grouped_fp32_error'] = repr(error)[:600]
            print('FP32_GROUPED_FAILED', repr(error)[:300], flush=True)
            p16 = jax.tree.map(lambda x: x.astype(jnp.bfloat16), params)
            params = None                # section 6 reloads G42@15000
            gc.collect()
            norms, note = grouped(p16, 'bfloat16'), 'bfloat16-cast parameters (fp32 did not fit in the 0.25 fraction; indicative)'
            p16 = None
        beta_ind, g_act, g_aux = AJ.beta_from_norms([s for _, s in norms['action']], [s for _, s in norms['aux']], 0.35)
        REPORT['indicative_beta'] = {'beta_for_ratio_0.35': beta_ind, 'beta_range_ratio_0.2_0.5': [beta_ind * 0.2 / 0.35, beta_ind * 0.5 / 0.35],
                                     'rms_grad_action_shared': g_act, 'rms_grad_aux_shared_unweighted': g_aux, 'per_batch': norms,
                                     'precision': note, 'head': 'after the 500-step pre-fit above (run seeds)',
                                     'batches': '4 calibration batches drawn exactly as train_aux.py (diag seed 4343, batch 8 + aux 4)',
                                     'note': 'the run recalibrates once after its own pre-fit (--aux-beta auto); this is a preview'}
        aux_total_eq_shared = all(abs(t_ - s_) <= 1e-6 * max(t_, 1e-30) for t_, s_ in norms['aux'])
        check('4 grouped full-model gradient norms: aux gradient lives only on shared params (all but action_out_proj); beta finite',
              np.isfinite(beta_ind) and beta_ind > 0 and aux_total_eq_shared, beta=beta_ind, g_act=g_act, g_aux=g_aux, precision=note)
    except Exception as error:
        check('4 grouped gradient norms ran', False, error=repr(error)[:800], tb=traceback.format_exc()[-1500:])
    save_report()

    # ---- 6: real aux_train_step updates with a restricted trainable set (donates the parameters; runs last)
    base = C.TrainConfig(name='aux_smoke', exp_name='aux_smoke', model=mc, weight_loader=weight_loaders.NoOpWeightLoader(),
                         lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=5e-6, decay_steps=7500, decay_lr=5e-7),
                         freeze_filter=nnx.Nothing, ema_decay=None, seed=42, batch_size=8, num_train_steps=7500,
                         wandb_enabled=False, fsdp_devices=1)
    head_schedule = optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=1e-4, decay_steps=7500, decay_lr=1e-5).create()
    head_tx = optax.adamw(head_schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=1e-10)
    probe_path = ('time_mlp_in', 'kernel')
    head_pref = jax.device_get(head)

    def run_steps(p, beta, group):
        flt = nnx.All(trainable, GROUPS[group])
        cfg = types.SimpleNamespace(trainable_filter=flt)
        tx = _optimizer.create_optimizer(base.optimizer, base.lr_schedule, weight_decay_mask=None)
        state = training_utils.TrainState(step=0, params=p, model_def=graphdef, tx=tx, opt_state=tx.init(p.filter(flt)),
                                          ema_decay=None, ema_params=None)
        h = jax.tree.map(jnp.asarray, head_pref)
        step = jax.jit(functools.partial(AJ.aux_train_step, cfg, beta, 1.0, head_tx), donate_argnums=(2, 3, 4))
        hopt = head_tx.init(h)
        out = []
        for k in range(3):
            t = time.monotonic()
            state, h, hopt, info = step(rng, aux_key, state, h, hopt, e1_batches[k], *aux_sets[k])
            out.append({kk: float(v) for kk, v in info.items()} | {'seconds': round(time.monotonic() - t, 1)})
            print('STEP', group, beta, k + 1, json.dumps(out[-1]), memory(), flush=True)
        head_moved = max(float(np.abs(np.asarray(h[kk]) - np.asarray(head_pref[kk])).max()) for kk in head_pref)
        return state, out, head_moved, leaf(state.params, probe_path)
    results6 = {}
    for tag, beta in (('6a', 0.0), ('6b', beta_ind if beta_ind else 1.0)):
        for group in ('action_expert', 'proj_time'):
            if params is None:
                params = load_params()   # G42@15000 again (the previous state was donated / freed)
            try:
                n_g = int(sum(x.size for x in jax.tree.leaves(params.filter(nnx.All(trainable, GROUPS[group])))))
                st, out, moved, probe = run_steps(params, beta, group)
                params = st = None       # donated into the step; the updated state is not needed any more
                results6[tag] = {'beta': beta, 'group': group, 'group_params': n_g, 'steps': out, 'head_moved': moved,
                                 'time_mlp_in_kernel_change_after_3_steps': float(np.abs(probe - p0_probe).max()), 'probe': probe,
                                 'memory': memory()}
                break
            except Exception as error:
                REPORT.setdefault('step_errors', []).append({'tag': tag, 'group': group, 'error': repr(error)[:600]})
                print('STEP_FAILED', tag, group, repr(error)[:300], flush=True)
                params = st = None
            finally:
                gc.collect()
        if tag not in results6:
            check(f'{tag} real aux_train_step updates ran', False)
            break
        r6 = results6[tag]
        s1 = r6['steps'][0]['loss']
        check(f'{tag} 3 real aux_train_step updates (trainable = {r6["group"]}, beta {beta:.6g}): step-1 action loss == E1 step 1, '
              'losses/aux finite, head trains', s1 == E1_STEP1 and all(np.isfinite(list(x.values())).all() for x in r6['steps'])
              and r6['head_moved'] > 0 and r6['time_mlp_in_kernel_change_after_3_steps'] > 0,
              step1_loss=repr(s1), e1=repr(E1_STEP1), rel_diff=abs(s1 - E1_STEP1) / E1_STEP1,
              losses=[x['loss'] for x in r6['steps']], aux=[x['aux_loss'] for x in r6['steps']],
              grad_norm=[x['grad_norm'] for x in r6['steps']], head_moved=r6['head_moved'], group_params=r6['group_params'])
    if '6a' in results6 and '6b' in results6 and results6['6a']['group'] == results6['6b']['group']:
        d = float(np.abs(results6['6a']['probe'] - results6['6b']['probe']).max())
        check('6 beta > 0 changes the model update (time_mlp_in kernel after 3 steps differs from beta 0)', d > 0, max_abs_diff=d)
    REPORT['real_steps'] = {k: {kk: vv for kk, vv in v.items() if kk != 'probe'} for k, v in results6.items()}
    REPORT['total_seconds'] = round(time.monotonic() - t0, 1)
    save_report()
    print('SMOKE_GPU5_DONE', json.dumps({'passed': REPORT['passed'], 'seconds': REPORT['total_seconds']}), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        check('smoke: no exception', False, error=repr(error)[:800], tb=traceback.format_exc()[-3000:])
        save_report()
        sys.exit(1)
