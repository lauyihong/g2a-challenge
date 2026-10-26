"""PyTorch trainer for the Task4 / Task5 families on the NATIVE 30 Hz data (2026-10-24, user decision ~06:53Z: train
T4/T5 with openpi's PyTorch implementation, 2 GPUs each). Run with torchrun in the PyTorch venv
(venv_openpi_torch_20261024 = copy of the openpi JAX venv + openpi's transformers_replace patch):
  CUDA_VISIBLE_DEVICES=2,3 JAX_PLATFORMS=cpu torchrun --standalone --nproc_per_node=2 \
      t45_20261023/pytorch/train_t45_torch.py --name NAME --tasks t5 --protocol P --norms N --phase-input events3 ...
Semantics = train_t45.py --rate 30 (the JAX trainer), reusing its code for everything except the model step:
  * data, windows, prompts, phase input, normalisation, per-sample inactive-dim masking, lighting augmentation: the
    batches come from train_t45.MTData.batch (imported from t45_20261023/train_t45.py, read only) on the prepared30
    protocols, i.e. byte-identical tokens / state / action labels to the JAX trainer. Phase features (T5 events3 =
    mt_phase-3) enter the model ONLY through the tokenised state text (pi0.5 discrete state input), exactly as in JAX:
    MTData appends the 3 counters after the 18 clipped normalised state values and tokenises them with the prompt.
    2026-10-26 (T4 push strokes, PREREG_T4S.md): --phase-input strokes = mt_phase-t4s1 (t45_20261023/mt_phase_t4.py),
    the same three-feature layout; none / events3 are unchanged.
  * sampling: one numpy window sampler (default_rng(seed)) and one LightingAug(p, seed) stream for the GLOBAL batch,
    identical on every rank; rank r uses rows [r*B/W, (r+1)*B/W) (DDP: mean of the per-rank mean losses = the global
    mean loss of the JAX trainer).
  * model: openpi PI0Pytorch (pi0.5, gemma_2b + gemma_300m, horizon 16, action_dim 32, max_token_len 128), initialised
    from the converted MT2 stage-2 final weights (convert_mt2.py; strict load). Parameters that receive no gradient
    (the action expert's unused lm_head) are frozen before DDP (listed in config.json).
  * precision (--precision): fp32_autocast (default) = float32 parameters, gradients and AdamW state (as JAX) with
    torch.autocast(bfloat16) compute (JAX computes in bfloat16); bf16 = openpi's default full-bf16 PyTorch training;
    fp32 = float32 / TF32. Gradient checkpointing on (openpi's gradient_checkpointing_enable).
  * image augmentation: openpi's preprocess_observation_pytorch(train=True) applied PER SAMPLE (openpi's PyTorch code
    draws one crop/rotation/colour factor per batch; the JAX trainer draws per sample).
  * optimiser: AdamW b1 0.9, b2 0.95, eps 1e-8, weight decay 1e-10, global-norm clip 1.0 (openpi AdamW defaults);
    LR = optax warmup_cosine_decay_schedule(peak/(warmup+1) -> peak over warmup, cosine to decay_lr at --steps), the
    step-indexed formula of openpi's train_pytorch.py.
  * validation every --eval-every steps on rank 0: per variant, --eval-windows fixed windows per validation episode,
    10 flow steps, fixed noise per (task, batch offset) (numpy default_rng(100 + offset)), comparison_metrics.metrics
    with the task's train statistics, inactive dims = action_mean_<task> (train_t45 evaluate()); selection = lowest
    mean over variants of normalized_active_mse. End: --final-windows evaluation of final and best.
  * checkpoints under the run dir (comparison_mt/runs/NAME): params-only best and final (checkpoints/<step>/
    model.safetensors, float32), and one resumable checkpoint (resume/<step>/: model + optimizer + host / rng state)
    every --resume-every steps; the previous resumable checkpoint is deleted BEFORE the new one is written (keeps /nvme4
    above the 150 GiB floor with two runs); a resume save is skipped when /nvme4 would drop below 150 GiB, a params
    save when below 20 GiB. --resume continues from the latest resumable checkpoint.
  * run dir files as train_t45: config.json, progress.jsonl, metrics.jsonl, best_metrics.json, complete.json,
    norms_mt.npz (copy of the protocol's norms), pi_normalization.npz (q01/q99), metric_norms.npz.
  * --preflight N: N training steps + one 1-window validation + params save/reload check, timing and memory, then the
    run dir is deleted and a report written to evaluation/t45_20261023/pytorch/reports/.
  * --cpu-test: openpi 'dummy' Gemma variants, CPU (gloo). NOT usable: openpi's PyTorch PaliGemma hard-codes the
    2048-wide image projection, so the dummy variant fails; the smoke tests run on the GPUs with the real model
    (--preflight, or a run name starting with test_ -> evaluation/t45_20261023/pytorch/test_runs).
"""
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
assert os.environ['JAX_PLATFORMS'] == 'cpu', 'JAX must stay off the GPUs in the PyTorch trainer (JAX_PLATFORMS=cpu)'
import argparse  # noqa: E402
import contextlib  # noqa: E402
import datetime  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
TRAINER_JAX = HERE.parent / 'train_t45.py'
_spec = importlib.util.spec_from_file_location('train_t45', TRAINER_JAX)
tr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tr)
np = tr.np

import safetensors.torch  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

import openpi.models.model as M  # noqa: E402
import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.models_pytorch.pi0_pytorch as pi0_pytorch  # noqa: E402
import openpi.models_pytorch.preprocessing_pytorch as prep  # noqa: E402

ROOT = Path('/nvme4/tower-challenge-training')
RUNS_ROOT = ROOT / 'comparison_mt/runs'
OUT = ROOT / 'evaluation/t45_20261023/pytorch'
TEST_RUNS = OUT / 'test_runs'
HORIZON, DIMS, EVAL_BATCH = 16, 18, 8
RESUME_FLOOR_GIB, PARAMS_FLOOR_GIB = 150, 20
ADAMW = dict(betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
CLIP = 1.0
SUMMARY_KEYS = ['normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae_mm']
FAMILY_TASKS = tr.FAMILY_TASKS


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def free_gib(path='/nvme4'):
    return shutil.disk_usage(path).free / 2**30


def lr_at(step, args):
    """optax.warmup_cosine_decay_schedule (openpi CosineDecaySchedule) at a 0-based step."""
    w, peak, end, total = args.warmup_steps, args.peak_lr, args.decay_lr, max(args.steps, args.warmup_steps + 1)
    if step < w:
        init = peak / (w + 1)
        return init + (peak - init) * step / w
    progress = min(1.0, (step - w) / max(1, total - w))
    return end + (peak - end) * 0.5 * (1 + np.cos(np.pi * progress))


def model_config(precision, cpu_test):
    v = ('dummy', 'dummy') if cpu_test else ('gemma_2b', 'gemma_300m')
    dtype = 'bfloat16' if precision == 'bf16' else 'float32'
    return pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON, action_dim=32, max_token_len=tr.MAX_TOKENS,
                                discrete_state_input=True, paligemma_variant=v[0], action_expert_variant=v[1],
                                dtype=dtype, pytorch_compile_mode=None)


def per_sample_preprocess(self, observation, *, train=True):
    """openpi preprocess_observation_pytorch, augmentations drawn per sample when training."""
    if not train:
        o = prep.preprocess_observation_pytorch(observation, train=False)
    else:
        b = observation.state.shape[0]
        outs = []
        for i in range(b):
            sl = types.SimpleNamespace(
                images={k: v[i:i + 1] for k, v in observation.images.items()},
                image_masks={k: v[i:i + 1] for k, v in observation.image_masks.items()},
                state=observation.state[i:i + 1], tokenized_prompt=observation.tokenized_prompt[i:i + 1],
                tokenized_prompt_mask=observation.tokenized_prompt_mask[i:i + 1], token_ar_mask=None,
                token_loss_mask=None)
            outs.append(prep.preprocess_observation_pytorch(sl, train=True))
        o = types.SimpleNamespace(
            images={k: torch.cat([x.images[k] for x in outs]) for k in outs[0].images},
            image_masks={k: torch.cat([x.image_masks[k] for x in outs]) for k in outs[0].image_masks},
            tokenized_prompt=observation.tokenized_prompt, tokenized_prompt_mask=observation.tokenized_prompt_mask,
            state=observation.state)
    return (list(o.images.values()), list(o.image_masks.values()), o.tokenized_prompt, o.tokenized_prompt_mask,
            o.state)


def to_torch(ob, ac, dev):
    """MTData.batch output (numpy M.Observation, images float32 [-1,1] [B,H,W,C]) -> torch, channels first."""
    images = {k: torch.from_numpy(np.ascontiguousarray(np.asarray(v).transpose(0, 3, 1, 2))).to(dev, non_blocking=True)
              for k, v in ob.images.items()}
    o = M.Observation(images=images,
                      image_masks={k: torch.from_numpy(np.asarray(v)).to(dev) for k, v in ob.image_masks.items()},
                      state=torch.from_numpy(np.asarray(ob.state, np.float32)).to(dev),
                      tokenized_prompt=torch.from_numpy(np.asarray(ob.tokenized_prompt)).long().to(dev),
                      tokenized_prompt_mask=torch.from_numpy(np.asarray(ob.tokenized_prompt_mask)).to(dev))
    return o, (torch.from_numpy(np.asarray(ac, np.float32)).to(dev) if ac is not None else None)


def append_jsonl(path, row):
    with open(path, 'a') as f:
        f.write(json.dumps(row) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--tasks', required=True, help='t4 | t5 | explicit variant ids')
    ap.add_argument('--protocol', required=True)
    ap.add_argument('--norms', required=True)
    ap.add_argument('--phase-input', required=True, choices=('none', 'events3', 'strokes'))
    ap.add_argument('--rate', type=int, default=30, choices=(30,))
    ap.add_argument('--steps', type=int)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--grad-accum', type=int, default=1)
    ap.add_argument('--peak-lr', type=float, default=2e-5)
    ap.add_argument('--decay-lr', type=float, default=2e-6)
    ap.add_argument('--warmup-steps', type=int, default=100)
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--eval-windows', type=int, default=4)
    ap.add_argument('--final-windows', type=int, default=16)
    ap.add_argument('--lighting-aug-prob', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--init-weights', help='converted PyTorch dir (model.safetensors); required unless --cpu-test')
    # 2026-10-25 (T5 continuation): same-protocol init from a completed run of THIS trainer
    ap.add_argument('--init-run', default=None,
                    help='completed train_t45_torch.py run dir; its protocol sha, norms-used sha, phase input, rate and '
                         'tasks must equal this run\'s; loads checkpoints/<--init-step>/model.safetensors (strict)')
    ap.add_argument('--init-step', type=int, default=None, help='--init-run checkpoint step (default: its final step)')
    ap.add_argument('--precision', choices=('fp32_autocast', 'bf16', 'fp32'), default='fp32_autocast')
    ap.add_argument('--resume-every', type=int, default=5000)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--preflight', type=int, default=0)
    ap.add_argument('--stop-after-step', type=int, default=None, help='TEST HOOK: exit 4 after this step')
    ap.add_argument('--cpu-test', action='store_true')
    ap.add_argument('--log-every', type=int, default=50)
    # v2 (2026-10-24 ~19:4xZ, T4 gripper normalisation fix); both default off = the T5 / first T4 runs' behaviour
    ap.add_argument('--norms-override', default=None,
                    help='npz with the same keys as --norms that differs ONLY in action_center/action_scale of the '
                         'dims in --norms-override-dims; replaces those q entries (data, labels, evaluation, run dir)')
    ap.add_argument('--norms-override-dims', default='7,15')
    ap.add_argument('--eval-noise-per-task', action='store_true',
                    help='validation noise default_rng([100 + offset, task index]) instead of default_rng(100 + offset)')
    args = ap.parse_args()
    if args.preflight:
        args.steps = args.preflight
    assert args.steps and args.steps > 0
    # ---- distributed setup
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local = int(os.environ.get('LOCAL_RANK', '0'))
    if args.cpu_test:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', '--cpu-test needs CUDA_VISIBLE_DEVICES='
        dev = torch.device('cpu')
        backend = 'gloo'
    else:
        assert torch.cuda.is_available()
        dev = torch.device(f'cuda:{local}')
        torch.cuda.set_device(dev)
        backend = 'nccl'
    if world > 1:
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=60))
    is_main = rank == 0
    assert args.batch_size % (world * args.grad_accum) == 0
    micro = args.batch_size // (world * args.grad_accum)
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(128 + s))
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    runs_root = TEST_RUNS if (args.cpu_test or args.preflight or args.name.startswith('test_')) else RUNS_ROOT
    run = runs_root / args.name
    kind = 'preflight' if args.preflight else None
    if is_main:
        if args.resume:
            assert (run / 'config.json').exists(), f'--resume: {run} has no config.json'
        else:
            run.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    t_start = time.time()
    report = {'name': args.name, 'kind': kind, 'started': now(), 'world': world, 'micro_batch': micro}
    complete = None
    try:
        complete = train(args, run, dev, rank, world, is_main, micro, report)
    finally:
        if world > 1 and complete is not None:      # only after a normal return (a dead peer would hang a barrier)
            dist.barrier()
        if kind and is_main:
            report['finished'] = now()
            report['seconds'] = round(time.time() - t_start, 1)
            shutil.rmtree(run, ignore_errors=True)
            (OUT / 'reports').mkdir(parents=True, exist_ok=True)
            p = OUT / 'reports' / f'preflight_{args.name}_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}.json'
            p.write_text(json.dumps(report, indent=2, default=str))
            print('PREFLIGHT_REPORT', p, 'passed' if report.get('passed') else 'FAILED', flush=True)
        if world > 1 and dist.is_initialized() and complete is not None:
            dist.destroy_process_group()
    if complete == 'stopped':
        sys.exit(4)


def train(args, run, dev, rank, world, is_main, micro, report):
    # ---- data: train_t45's MTData (CPU), identical on every rank
    task_ids = FAMILY_TASKS[args.tasks] if args.tasks in FAMILY_TASKS else sorted(args.tasks.split(','))
    if args.phase_input == 'events3':
        tr.mt_phase, tr.MT_PHASE_PATH = tr.load_phase_module('events3')
        assert tr.mt_phase.VERSION == 'mt_phase-3' and tr.mt_phase.EVENT_CAP == 1800
    if args.phase_input == 'strokes':      # 2026-10-26 (PREREG_T4S.md)
        tr.mt_phase, tr.MT_PHASE_PATH = tr.load_phase_module('strokes')
        assert tr.mt_phase.VERSION == 'mt_phase-t4s1' and tr.mt_phase.EVENT_CAP == 1800
    tok = tr.tokenizer.PaligemmaTokenizer(max_len=tr.MAX_TOKENS)
    data = tr.MTData(args.protocol, args.norms, tok, phase_input=args.phase_input, sampling='proportional')
    override = None
    if args.norms_override:      # v2: MTData verified --norms against the train split; then swap the declared entries
        dims = [int(x) for x in args.norms_override_dims.split(',')]
        base, new = dict(np.load(data.norms_path)), dict(np.load(args.norms_override))
        assert set(base) == set(new), 'override norms keys differ'
        for k in base:
            if k in ('action_center', 'action_scale'):
                keep = [i for i in range(len(base[k])) if i not in dims]
                assert np.array_equal(base[k][keep], new[k][keep]) and base[k].dtype == new[k].dtype, k
            else:
                assert np.array_equal(base[k], new[k]) and base[k].dtype == new[k].dtype, k
        for k in ('action_center', 'action_scale'):
            data.q[k] = new[k].astype(np.float32)
        override = {'file': str(Path(args.norms_override).resolve()), 'sha256': sha256_file(args.norms_override),
                    'dims': dims, 'base_norms_sha256': data.norms_sha,
                    'action_center': {str(d): float(new['action_center'][d]) for d in dims},
                    'action_scale': {str(d): float(new['action_scale'][d]) for d in dims},
                    'base_action_center': {str(d): float(base['action_center'][d]) for d in dims},
                    'base_action_scale': {str(d): float(base['action_scale'][d]) for d in dims}}
        if is_main:
            print('NORMS_OVERRIDE', json.dumps(override), flush=True)
    assert data.rate == 30, f'protocol rate_hz {data.rate} != 30'
    assert sorted(data.tasks) == sorted(task_ids), (data.tasks, task_ids)
    assert all(data.prompts[t] == tr.mt_prompt.training_prompt(t) for t in data.tasks)
    if not data.test_only:
        for t in data.tasks:
            n_tr, n_va, n_te = (len(data.split[t][s]) for s in ('train', 'validation', 'test'))
            assert n_tr + n_va == 50 and n_te == 0 and abs(n_tr - 44) <= 1, (t, n_tr, n_va, n_te)
    phase_constants = tr.mt_phase.constants() if args.phase_input in ('events3', 'strokes') else None
    if data.phase_features:
        parity = tr.phase_parity(data, tok)
        assert all(v['ok'] for v in parity.values()), parity
    report['tasks'] = {t: {'train_windows': len(data.ids['train'][t]), 'weight': float(w),
                           'validation': list(data.split[t]['validation'])} for t, w in zip(data.tasks, data.weights)}
    # ---- model
    cfg = model_config(args.precision, args.cpu_test)
    model = pi0_pytorch.PI0Pytorch(cfg)
    init_info = None
    if args.init_run:      # same-protocol continuation from a completed run of this trainer
        assert not args.init_weights, '--init-run and --init-weights are exclusive'
        src = Path(args.init_run).resolve()
        pc, pd = json.loads((src / 'config.json').read_text()), json.loads((src / 'complete.json').read_text())
        assert pd.get('ok') is True, f'{src}: did not complete ok'
        step0 = args.init_step if args.init_step is not None else int(pd['steps'])
        used_now = override['sha256'] if override else data.norms_sha
        used_src = pc.get('norms_used_sha256', pc['norms_sha256'])
        checks = {'protocol_sha256_equal': pc['protocol_sha256'] == data.protocol_sha,
                  'norms_used_sha256_equal': used_src == used_now,
                  'phase_input_equal': pc['phase_input'] == args.phase_input,
                  'rate_equal': int(pc['rate_hz']) == data.rate,
                  'tasks_equal': sorted(pc['task_order']) == sorted(data.tasks),
                  'phase_constants_equal': pc.get('phase_constants') == phase_constants}
        assert all(checks.values()), f'--init-run differs: {checks}'
        wpath = src / 'checkpoints' / str(step0) / 'model.safetensors'
        missing, unexpected = safetensors.torch.load_model(model, wpath, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        if args.precision == 'bf16':
            model.paligemma_with_expert.to_bfloat16_for_selected_params('bfloat16')
        init_info = {'init_run': str(src), 'step': step0, 'weights': str(wpath),
                     'sha256': sha256_file(wpath) if is_main else None, 'checks': checks,
                     'source_protocol_sha256': pc['protocol_sha256'], 'source_norms_used_sha256': used_src,
                     'source_complete': {k: pd.get(k) for k in ('steps', 'best_step', 'finished_utc')},
                     'source_precision': pc.get('precision'), 'source_init': pc.get('init')}
        if is_main:
            print('INIT_RUN_CHECK', json.dumps({k: v for k, v in init_info.items() if k != 'source_init'}), flush=True)
    elif not args.cpu_test:
        wpath = Path(args.init_weights).resolve() / 'model.safetensors'
        missing, unexpected = safetensors.torch.load_model(model, wpath, strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        if args.precision == 'bf16':
            model.paligemma_with_expert.to_bfloat16_for_selected_params('bfloat16')
        init_info = {'weights': str(wpath), 'sha256': sha256_file(wpath) if is_main else None,
                     'conversion_check': json.loads((wpath.parent / 'conversion_check.json').read_text())}
    model._preprocess_observation = types.MethodType(per_sample_preprocess, model)
    model.gradient_checkpointing_enable()
    model.to(dev)
    autocast = (lambda: torch.autocast(device_type=dev.type, dtype=torch.bfloat16)) \
        if args.precision == 'fp32_autocast' and dev.type == 'cuda' else (lambda: torch.autocast(device_type=dev.type, enabled=False))
    # ---- unused-parameter detection (one forward/backward, no update) and freezing, before DDP
    ids0 = data.sample_windows(np.random.default_rng(12345), 2)
    ob0, ac0 = data.batch(ids0)
    o0, a0 = to_torch(ob0, ac0, dev)
    model.train()
    with autocast():
        model(o0, a0).mean().backward()
    frozen = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    for n, p in model.named_parameters():
        p.grad = None
        if n in frozen:
            p.requires_grad_(False)
    del o0, a0
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    report.update(frozen=frozen, trainable_params=n_train, total_params=n_total)
    if is_main:
        print('MODEL_READY', json.dumps({'trainable': n_train, 'total': n_total, 'frozen': frozen,
                                         'precision': args.precision}), flush=True)
    ddp = None
    if world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index] if dev.type == 'cuda' else None,
                                                        gradient_as_bucket_view=True, find_unused_parameters=False)
    fwd = ddp if ddp is not None else model
    opt = torch.optim.AdamW(trainable, lr=args.peak_lr, **ADAMW)
    # ---- host streams (identical on all ranks)
    np_rng = np.random.default_rng(args.seed)
    lighting = tr.LightingAug(args.lighting_aug_prob, args.seed)
    start_step, best, best_step = 0, float('inf'), None
    if args.resume:
        steps = sorted(int(p.name) for p in (run / 'resume').iterdir() if p.name.isdigit() and (p / 'COMMITTED').exists())
        assert steps, 'no committed resumable checkpoint'
        rd = run / 'resume' / str(steps[-1])
        safetensors.torch.load_model(model, rd / 'model.safetensors', strict=False, device=str(dev))
        opt.load_state_dict(torch.load(rd / 'optimizer.pt', map_location=dev, weights_only=False))
        host = json.loads((rd / 'host.json').read_text())
        np_rng.bit_generator.state = host['np_rng']
        lighting.rng.bit_generator.state = host['lighting_rng']
        start_step, best, best_step = host['step'], host['best'], host['best_step']
        torch.set_rng_state(torch.load(rd / f'torch_rng_rank{rank}.pt', weights_only=False))
        if dev.type == 'cuda':
            torch.cuda.set_rng_state(torch.load(rd / f'cuda_rng_rank{rank}.pt', weights_only=False))
        if is_main:
            append_jsonl(run / 'resume_log.jsonl', {'resumed_utc': now(), 'from_step': start_step})
    # ---- run dir bookkeeping
    if is_main and not args.resume:
        shutil.copyfile(args.norms_override or data.norms_path, run / 'norms_mt.npz')   # v2: the norms actually used
        np.savez(run / 'pi_normalization.npz', **data.q)
        np.savez(run / 'metric_norms.npz', **{f'{t}/{k}': v for t in data.tasks for k, v in data.metric_norm[t].items()})
        code = Path(__file__).resolve()
        config = {**vars(args), 'task_ids': data.tasks, 'world_size': world, 'micro_batch_per_rank': micro,
                  'framework': 'pytorch (openpi PI0Pytorch)', 'torch': torch.__version__,
                  'model_config': repr(cfg), 'precision': args.precision, 'frozen_params': frozen,
                  'trainable_params': n_train, 'init': init_info, 'rate_hz': data.rate, 'phase_input': args.phase_input,
                  'phase_constants': phase_constants, 'phase_module': str(tr.MT_PHASE_PATH),
                  'prompts': data.prompts, 'dataset_instructions': data.dataset_instructions,
                  'protocol': str(data.protocol_path), 'protocol_sha256': data.protocol_sha,
                  'norms': str(data.norms_path), 'norms_sha256': data.norms_sha, 'prepared_root': str(data.root),
                  'norms_override': override, 'eval_noise_per_task': args.eval_noise_per_task,
                  'norms_used_sha256': override['sha256'] if override else data.norms_sha,
                  'tasks': report['tasks'], 'task_order': data.tasks, 'max_tokens': data.max_tokens,
                  'cameras': dict(zip(M.IMAGE_KEYS, tr.CAMERAS)),
                  'optimizer': {'adamw': {k: list(v) if isinstance(v, tuple) else v for k, v in ADAMW.items()},
                                'clip_global_norm': CLIP},
                  'learning_rate': {'peak': args.peak_lr, 'warmup_steps': args.warmup_steps, 'decay_lr': args.decay_lr,
                                    'decay_steps': max(args.steps, args.warmup_steps + 1),
                                    'schedule': 'optax warmup_cosine_decay_schedule (openpi CosineDecaySchedule)'},
                  'lighting_augmentation': tr.LightingAug.settings(args.lighting_aug_prob, args.seed),
                  'image_augmentation': 'openpi preprocess_observation_pytorch(train=True), drawn per sample',
                  'code_sha256': {'train_t45_torch.py': sha256_file(code), 'train_t45.py': sha256_file(TRAINER_JAX),
                                  'mt_phase': sha256_file(tr.MT_PHASE_PATH)},
                  'started_utc': now()}
        (run / 'config.json').write_text(json.dumps(config, indent=2, default=str))

    eval_noise = {}

    def evaluate(windows):
        model.eval()
        result = {'windows': len(windows), 'per_task': {}}
        t0 = time.time()
        with torch.no_grad(), autocast():
            for t in data.tasks:
                tw = [w for w in windows if w[0] == t]
                preds = []
                for off in range(0, len(tw), EVAL_BATCH):
                    sub = tw[off:off + EVAL_BATCH]
                    padded = sub + [sub[-1]] * (EVAL_BATCH - len(sub))
                    ob, _ = data.batch(padded)
                    o, _ = to_torch(ob, None, dev)
                    key = (t, off) if args.eval_noise_per_task else off
                    if key not in eval_noise:
                        seed = [100 + off, data.tasks.index(t)] if args.eval_noise_per_task else 100 + off
                        eval_noise[key] = torch.from_numpy(
                            np.random.default_rng(seed).standard_normal((EVAL_BATCH, HORIZON, 32), dtype=np.float32))
                    out = model.sample_actions(dev, o, noise=eval_noise[key].to(dev), num_steps=10).float().cpu().numpy()
                    p = out[:len(sub), :, :DIMS] * data.q['action_scale'] + data.q['action_center']
                    p[:, :, ~data.active[t]] = data.action_mean[t][~data.active[t]]
                    preds.append(p)
                pred = np.concatenate(preds)
                assert np.isfinite(pred).all()
                acts = np.stack([data.items[t, e]['actions'][i:i + HORIZON] for _, e, i in tw])
                sts = np.stack([data.items[t, e]['state'][i] for _, e, i in tw])
                r = tr.metrics(pred, acts, sts, data.metric_norm[t])
                r['gripper_mae_mm'] = r['gripper_mae'] * 1000.0
                r['windows'] = len(tw)
                result['per_task'][t] = r
        for k in SUMMARY_KEYS:
            result['mean_' + k] = float(np.mean([result['per_task'][t][k] for t in data.tasks]))
        result['eval_seconds'] = round(time.time() - t0, 1)
        model.train()
        return result

    def save_params(step):
        d = run / 'checkpoints' / str(step)
        if free_gib() - 15 < PARAMS_FLOOR_GIB:
            print('CHECKPOINT_REFUSED_LOW_DISK', step, round(free_gib(), 1), flush=True)
            return False
        tmp = run / 'checkpoints' / f'.tmp_{step}'
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        safetensors.torch.save_model(model, tmp / 'model.safetensors')
        shutil.rmtree(d, ignore_errors=True)
        tmp.rename(d)
        return True

    def save_resume(step):
        rroot = run / 'resume'
        old = [p for p in rroot.iterdir()] if rroot.exists() else []
        for p in old:                      # delete BEFORE writing (disk floor with two runs)
            shutil.rmtree(p, ignore_errors=True)
        need = n_train * 12 / 2**30 + 1
        if free_gib() - need < RESUME_FLOOR_GIB:
            print('RESUME_CHECKPOINT_REFUSED_LOW_DISK', step, round(free_gib(), 1), flush=True)
            return
        d = rroot / str(step)
        d.mkdir(parents=True)
        safetensors.torch.save_model(model, d / 'model.safetensors')
        torch.save(opt.state_dict(), d / 'optimizer.pt')
        (d / 'host.json').write_text(json.dumps({'step': step, 'np_rng': np_rng.bit_generator.state,
                                                 'lighting_rng': lighting.rng.bit_generator.state,
                                                 'best': best, 'best_step': best_step}, default=int))
        print('RESUME_CHECKPOINT', step, flush=True)

    def save_rng(step):
        d = run / 'resume' / str(step)
        if d.exists():
            torch.save(torch.get_rng_state(), d / f'torch_rng_rank{rank}.pt')
            if dev.type == 'cuda':
                torch.save(torch.cuda.get_rng_state(dev), d / f'cuda_rng_rank{rank}.pt')

    def mem():
        if dev.type != 'cuda':
            return {}
        return {'peak_alloc_gib': round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                'peak_reserved_gib': round(torch.cuda.max_memory_reserved(dev) / 2**30, 2)}

    eval_windows = data.eval_windows(args.eval_windows if not args.preflight else 1)
    model.train()
    losses, step_times, all_losses = [], [], []
    step = start_step
    t_loop = time.time()
    while step < args.steps:
        t0 = time.time()
        ids = data.sample_windows(np_rng, args.batch_size)          # global batch, same on every rank
        light = lighting.draw(len(ids))
        lr = lr_at(step, args)
        for g in opt.param_groups:
            g['lr'] = lr
        loss_sum = 0.0
        for k in range(args.grad_accum):
            lo = (rank * args.grad_accum + k) * micro
            sl = slice(lo, lo + micro)
            ob, ac = data.batch(ids[sl], lighting={kk: vv[sl] for kk, vv in light.items()})
            o, a = to_torch(ob, ac, dev)
            sync = ddp is None or k == args.grad_accum - 1
            with (ddp.no_sync() if not sync else contextlib.nullcontext()):
                with autocast():
                    loss = fwd(o, a).mean() / args.grad_accum
                loss.backward()
            loss_sum += float(loss.detach())
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, CLIP))
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        lt = torch.tensor([loss_sum], device=dev)
        if world > 1:
            dist.all_reduce(lt)
        gl = float(lt) / world
        losses.append(gl)
        all_losses.append(gl)
        step_times.append(time.time() - t0)
        if is_main and (step % args.log_every == 0 or step <= 5 or args.preflight):
            row = {'step': step, 'train_loss': float(np.mean(losses[-args.log_every:])), 'grad_norm': gnorm,
                   'learning_rate': lr, 'seconds_per_step': float(np.mean(step_times[-args.log_every:])),
                   'elapsed_seconds': round(time.time() - t_loop, 1), **mem()}
            append_jsonl(run / 'progress.jsonl', row)
            print('TRAIN', json.dumps(row), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            if is_main:
                res = evaluate(eval_windows)
                row = {'step': step, 'train_loss': float(np.mean(losses)) if losses else None, **res,
                       'elapsed_seconds': round(time.time() - t_loop, 1), **mem()}
                append_jsonl(run / 'metrics.jsonl', row)
                print('VALIDATION', json.dumps({k: v for k, v in row.items()}), flush=True)
                score = res['mean_normalized_active_mse']
                if not args.preflight and score < best and save_params(step):
                    if best_step is not None and best_step != step:
                        shutil.rmtree(run / 'checkpoints' / str(best_step), ignore_errors=True)
                    best, best_step = score, step
                    (run / 'best_metrics.json').write_text(json.dumps(row, indent=2))
                losses = []
            if world > 1:
                dist.barrier()
        if args.resume_every and step % args.resume_every == 0 and step < args.steps and not args.preflight:
            if is_main:
                save_resume(step)
            if world > 1:
                dist.barrier()
            save_rng(step)
            if world > 1:
                dist.barrier()
            if is_main and (run / 'resume' / str(step)).exists():
                (run / 'resume' / str(step) / 'COMMITTED').write_text(now())
        if args.stop_after_step is not None and step >= args.stop_after_step:
            return 'stopped'
    report['seconds_per_step_mean_after_3'] = float(np.mean(step_times[3:])) if len(step_times) > 3 else None
    report['memory'] = mem()
    if args.preflight:
        # params save / reload parity on rank 0
        if is_main:
            ok = save_params(step)
            ref = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            loaded = safetensors.torch.load_file(run / 'checkpoints' / str(step) / 'model.safetensors')
            report['params_reload_identical'] = bool(ok and all(torch.equal(ref[k], loaded[k]) for k in loaded))
            report['passed'] = bool(report['params_reload_identical'] and len(all_losses) == args.steps
                                    and np.isfinite(all_losses).all())
            report['losses'] = all_losses
        return 'preflight'
    # ---- end: final params, full validation of final and best
    if is_main:
        save_params(step)
        final_full = evaluate(data.eval_windows(args.final_windows))
        best_full = None
        if best_step is not None and best_step != step:
            final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            safetensors.torch.load_model(model, run / 'checkpoints' / str(best_step) / 'model.safetensors', strict=False,
                                         device=str(dev))
            best_full = evaluate(data.eval_windows(args.final_windows))
            model.load_state_dict(final_state)
        elif best_step == step:
            best_full = final_full
        shutil.rmtree(run / 'resume', ignore_errors=True)
        complete = {'ok': True, 'steps': step, 'best_step': best_step, 'final_full': final_full, 'best_full': best_full,
                    'finished_utc': now(), 'seconds_per_step_mean': float(np.mean(step_times)) if step_times else None,
                    'lighting_aug': lighting.summary(), 'memory': mem()}
        (run / 'complete.json').write_text(json.dumps(complete, indent=2))
        print('PI05_T45_TORCH_COMPLETE', args.name, json.dumps({'final': final_full['mean_normalized_active_mse'],
                                                                 'best_step': best_step}), flush=True)
    return 'complete'


if __name__ == '__main__':
    main()
