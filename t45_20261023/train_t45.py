"""train_t45.py (2026-10-23): Task4 / Task5 family trainer, a copy of comparison_mt/train_mt_v2_mix_v2.py (sha256
442cf062...; read, never modified) with ONLY these differences, each marked `# t45:` in the code:
  T1 task list is a parameter: --tasks (the protocol must contain exactly these official variant ids); the six-task,
     Task3-2 split and Task3-2 metric-norm assertions of train_mt_v2 do not apply (no Task1-3 data here).
  T2 data may live under /nvme2/tower-challenge-data/t45 (prepare_t45.py output, user decision 2026-10-23) besides
     comparison_mt/ (protocol/norms path check; the protocol's prepared_root is used as before).
  T3 --init-cross-protocol: --init-params may name a completed run trained on ANOTHER protocol / norms / phase input
     (MT2 stage-2 final, Task1-3). Instead of requiring equal protocol/norms sha256 and phase input, the source run's
     values are recorded (init_from_run, cross_protocol=True) and the parameter tree is checked: before the model is
     built, the checkpoint's leaf paths / shapes / dtypes must equal the model's abstract parameters (INIT_TREE_CHECK),
     and after loading every model leaf must equal the checkpoint leaf bit for bit (INIT_PARAMS_CHECK, unchanged).
  T4 --phase-input adds 'events2' = PROPOSED mt_phase-2 (t45_20261023/mt_phase2.py: mt_phase-1 with EVENT_CAP 600),
     NOT approved; 'events' = comparison_mt/mt_phase.py (mt_phase-1) unchanged. Prompt and phase modules are loaded by
     path from comparison_mt/ (mt_prompt.py, mt_phase.py, read only) and t45_20261023/ (mt_phase2.py).
  T5 own directory evaluation/t45_20261023 (reports, tmp, CPU test runs); runs root default comparison_mt/runs (any of
     RUNS_ROOTS via --runs-root); --allowed-gpus as mix_v2 (0-6, GPU7 never).
  T6 resumable checkpoints (full train state, ~40 GB) are refused when /nvme4 would keep < RESUME_DISK_FLOOR_GIB (150)
     after the save (project floor); params-only best/final keep train_mt_v2's 20 GiB floor.
  T7 (2026-10-24, native 30 Hz, user decision ~06:30Z) --rate 10|30 (default 10 = everything above unchanged): with 30
     the protocol must say rate_hz 30 (prepare_t45_n30.py: every valid 30 Hz frame is a sample start, the 16 action
     labels are the commands of frames t..t+15 = 0.533 s), its frame counts are frames30, and the phase input is none
     or events3 = t45_20261023/mt_phase3.py (mt_phase-3: the mt_phase-2 counters on 30 Hz commands, EVENT_CAP 1800 =
     60 s). Model, horizon 16, prompts (mt_prompt.training_prompt), windows and evaluation code are unchanged.
  T8 (2026-10-26, Task4 push strokes, user decision ~04:3xZ; t45_20261023/PREREG_T4S.md) --phase-input strokes =
     t45_20261023/mt_phase_t4.py (mt_phase-t4s1: per-arm completed push strokes from the commanded joints, same three-
     feature layout and EpisodeHistory rule as mt_phase-3), 30 Hz only. Only MTData uses it (train_t45_torch.py); this
     JAX trainer's main() refuses it. Every other phase input is unchanged.
Everything else is train_mt_v2_mix_v2.py byte for byte (offsets / aux hook stay available but unused for T4/T5).
-----------------------------------------------------------------------------------------------------------------------
train_mt_v2_mix_v2.py (2026-10-23): a copy of comparison_mt/train_mt_v2_mix.py (sha256 6ae80c0c...; read, never
modified) with ONE difference: --allowed-gpus may also name GPU6 (ALLOWED_GPUS_MAX 0-6; GPU7 never). User decision
2026-10-23 ~05:40Z: run B trains on GPUs 5,6 (K=2). Everything else is train_mt_v2_mix.py byte for byte.

train_mt_v2_mix.py (2026-10-22, plan act-pi05-task3-2-steady-graham task 2): a copy of comparison_mt/train_mt_v2.py
(sha256 55e88a16...; read, never modified) with ONLY these whitelisted differences, each marked `# mix:` in the code:
  M1 --offset-roots ROOT [ROOT ...]: offset-phase pseudo-episodes written by prepare_offsets_mt.py (grid t0 + k/30,
     comparison_mt/prepared_offsets/k{1,2}) are added as TRAIN-ONLY extra windows (episode key '<stem>@k<k>'); with
     --sampling proportional (required) the task weights count them, i.e. sampling stays uniform over ALL training
     windows. They are never part of the protocol, the splits, the norm re-derivation (norms_mt.npz is pinned and still
     asserted equal to the 0::3 train split), validation (0::3 phase, unchanged) or the frames10 check. Each root's
     OFFSETS_MANIFEST.json must match its .sha256 sidecar, name this protocol's and norms' sha256, list only TRAIN
     episodes of their task (complete train split for a real protocol) with the raw sha256 of the protocol audit; the
     small arrays are sha256-verified at load, the images too with --offset-verify full (default).
  M2 --allowed-gpus LIST: the GPU guard's allowed set (default 0-4 as train_mt_v2.py; at most 0-5, GPU6/7 never; read
     from argv before the import-time guard runs). The busy-GPU refusal and the after-init owner check are unchanged.
  M3 --aux-loss-module PATH (default none = train_mt_v2.py's code path exactly): optional auxiliary-loss hook for
     Spatial Forcing. The module's make(trainer, args, data) returns an object with init_params(rng), batch_extra(ids),
     loss(model, aux_params, observation, actions, aug_keys, noise, time, extra) -> (action_loss, aux_loss) and
     describe(); training then runs the accumulation path (K >= 1) with total = action + --aux-loss-weight * aux, the
     model gradient goes through openpi's update unchanged, the aux parameters have their own optimizer (AdamW, same
     schedule, clipped) and are saved beside, never inside, the params checkpoints (checkpoints/<step>/aux_params) and
     in the resumable checkpoints. Refused with --preflight / --smoke.
  M4 --dry-plan: data loading, all data checks, the --init-params run checks and the time plan, then a report and exit
     (no model is built); allowed on CPU (JAX_PLATFORMS=cpu) without a dummy model; run dir under test_runs, deleted.
  M5 bookkeeping: own directory evaluation/mt3_20261022 (reports, tmp, CPU test runs); IDENTITY_ARGS + offset_roots,
     aux_loss_module, aux_loss_weight (resume also re-checks the offset manifest and aux module sha256s); config.json
     'mix' block and code sha256 of both trainers and prepare_offsets_mt.py; the preflight sampler check counts offset
     episodes. Everything else is train_mt_v2.py byte for byte (diff whitelisted in evaluation/mt3_20261022/).
-----------------------------------------------------------------------------------------------------------------------
Multi-task pi0.5 (Task1-3, six variants), v2 (2026-10-19): train_mt.py + gripper-event input, proportional task
sampling, multi-GPU data parallel, gradient accumulation, two-stage init and resumable checkpoints.

Derived from comparison_mt/train_mt.py (sha256 fd0561a5..., read, never modified). Data, splits, norms, prompts,
lighting augmentation, per-sample masks, windows, evaluation, selection and params-only best/final checkpoints are
train_mt.py's code, copied unchanged; the differences are all behind explicit flags:
  * --phase-input none|events. events = mt_phase.episode_features (comparison_mt/mt_phase.py, multi-arm gripper-event
    counters: steps since the last gripper event on either arm, left and back release counts) of the episode's
    recorded commands strictly BEFORE the observation frame (row i = after actions[0..i-1], as comparison_pi05_v3.py
    does for Task3-2), appended after the 18 normalised (clipped) state values and tokenised with them; the 32-dim
    model state is [18 state, 3 features, 11 zeros]. Token length < 128 is asserted for every frame of every task.
    none = train_mt.py's batches exactly.
  * --sampling sqrt|proportional: task ~ sqrt(train frames) (train_mt.py) or ~ the task's number of training windows
    (equal epochs per task, i.e. uniform over all training windows); a uniform window within the task either way, the
    same two numpy draws per sample.
  * multi-device data parallel: the mesh spans every visible device (openpi make_mesh(1): batch axis = devices,
    parameters and optimizer state replicated); the global batch --batch-size is sharded over the devices, gradients
    are reduced by XLA through the sharding (openpi's own data-parallel path); loss / grad_norm / param_norm are the
    global-batch quantities (same definitions as on one device). Evaluation batches of 8 are sharded likewise.
  * --grad-accum K: the global batch is split into K consecutive micro-batches (rows [k*B/K, (k+1)*B/K)) that run one
    after another (lax.scan) on the devices; mean of the K micro-batch mean losses and gradients, then ONE optimizer
    update (clip_by_global_norm + AdamW of openpi, unchanged). K = 1 calls openpi's own train_step (train_mt.py's
    path). For K > 1 the flow-matching noise, time and image-augmentation keys are drawn ONCE for the global batch
    exactly as openpi's Pi0.compute_loss / preprocess_observation draw them (split(rng, 3); split(preprocess_rng, B);
    normal(noise_rng, [B, 16, 32]); beta(time_rng, 1.5, 1, [B])) and sliced per micro-batch, and the loss is openpi's
    compute_loss body with those draws (compute_loss_with_draws): the update equals the single-step update on the
    concatenated batch up to float rounding (CPU test + preflight check).
  * --init-params (stage 2: a previous run's params checkpoint; its config must agree on phase input, protocol and
    norms, and the loaded parameters are compared with the checkpoint), --peak-lr, --warmup-steps, --steps,
    --decay-lr (default peak / 10 as train_mt.py).
  * resumable checkpoints: every --resume-every steps (default 5000) the full train state (params + optimizer state +
    step) and the host state (numpy sampler and lighting generator states, counters, best tracking) are saved under
    <run>/resume/<step>/, the last --resume-keep (default 2) are kept; --resume continues the run bit for bit from
    the latest one (same windows, lighting draws, rng keys). Deleted after a complete run (best_and_final remains).
  * GPU guard generalised: CUDA_VISIBLE_DEVICES = a comma list of nvidia-smi indices from ALLOWED_GPUS (0-4; GPU5-7
    serve production models); refuses to start if any of them has a compute process or > 1 GiB used; after JAX init
    this process must hold memory on exactly those GPUs and no other process on them.
  * files: run dirs <--runs-root>/<name> (default comparison_mt/runs); preflight/smoke reports, caches and temp files
    under evaluation/mt_v2_20261019/ (nothing is written under comparison_mt/ except the run dir). The tokenizer copy
    comparison_mt/openpi-cache is read only (must exist with recipe A's sha256).
  * no persistent XLA compilation cache (train_mt.py used one; see the comment at the environment setup).
  * CPU test mode (--cpu-test-model dummy; JAX_PLATFORMS=cpu, no CUDA device): the same code with openpi's 'dummy'
    Gemma variants (SigLIP unchanged), random init, run dirs only under evaluation/mt_v2_20261019/test_runs; for the
    CPU tests of the training loop, accumulation, sharding and resume. Never a real run.
Usage (launch scripts: evaluation/mt_v2_20261019/):
  CUDA_VISIBLE_DEVICES=0,1,2,3 comparison/vendor/openpi/.venv/bin/python -u comparison_mt/train_mt_v2.py --name <n> \\
      --phase-input events --sampling proportional --batch-size 32 --grad-accum 1 --steps 38400 --peak-lr 2e-5 \\
      --deadline-utc <ISO> [--resume] [--init-params <run>/checkpoints/<step>/params]
The train_mt.py docstring follows unchanged; it still describes the shared parts (GPU7 / one-GPU / report-location
statements there are superseded by the list above).
-----------------------------------------------------------------------------------------------------------------------
Multi-task pi0.5 (Task1-3, six variants): full fine-tuning on ONE GPU (GPU7), recipe A (2026-10-15).

Binding contract: multitask_20261015/CONTRACT.md. Derived from comparison_pi05_v2.py with recipe A's settings (recorded
state, no EMA, no state noise, uniform windows, which are that script's defaults) and ONLY these multi-task changes:
  * per-sample prompt = mt_prompt.training_prompt(task) = the official instruction of the task family + the layer
    suffix of the variant (user decision 2026-10-15; the serving adapter uses the same mt_prompt.py with the served
    instruction). The protocol's tasks[<task>].prompt field (written by prepare_mt.py) is the dataset's HDF5
    instruction and is recorded as dataset_instruction only; Task3-2's prompt therefore differs from recipe A's PROMPT;
  * training-only lighting augmentation (user decision 2026-10-15): per training sample with probability
    --lighting-aug-prob one global brightness (log-uniform 0.25-2.0) x colour-temperature white balance (3000-8500 K,
    6500 K neutral, gains divided by their own Rec. 601 luma so T changes chromaticity only and brightness alone sets
    the luminance; decision 2026-10-15) change of all three uint8 camera images, before openpi's own
    preprocessing/augmentation; never in validation, evaluation, the recipe-A batch check, the preflight probe or the
    reload checks;
  * per-sample loss target: the dimensions inactive in THAT sample's task are 0 in normalised space (the per-sample
    generalisation of `ac[:, :, ~active] = 0`; there is no global Task3-2 mask anywhere);
  * task sampling weight proportional to sqrt(train frames of the task), uniform over windows within a task;
  * per-task validation: comparison_metrics.metrics with that task's own train statistics (the definition of
    comparison/norms.npz applied per task) and the mean over tasks; selection = lowest mean over tasks of the per-task
    normalized_active_mse on a fixed subset (4 windows per validation episode) every --eval-every steps; full
    16-window validation of the final and the best parameters at the end;
  * evaluation batches are formed per task with sampling key 100 + offset WITHIN the task, so Task3-2's 16-window
    validation uses exactly recipe A's evaluate() windows, batches of 8 and keys (identical flow noise per window):
    the Task3-2 numbers are paired with A's own validation numbers, not only defined the same way;
  * params-only checkpoints best + final (never more), refused when /nvme4 would keep < 20 GiB free after the save;
    every run reloads one saved checkpoint and requires identical subset numbers (complete.json ok, else exit 3);
  * run dir comparison_mt/runs/<name>/, hard deadline, progress.jsonl + metrics.jsonl, TensorBoard scalars,
    config.json with prompts, sampling weights and shas;
  * the cosine decay runs over exactly the steps that fit before the deadline: a --steps that does not fit (time plan
    from --est-step-seconds and the evaluation/save estimates) is refused, or shrunk with --fit-steps-to-deadline.
Unchanged from A: base params comparison/pi05_base/params, full fine-tune (nothing frozen), batch 8, AdamW (openpi
defaults), peak lr 1e-5, warmup 100, cosine to 1e-6 over the run, seed 42, native image augmentation (train_step),
action horizon 16, 18 -> 32 zero padding, max_token_len 128 (truncation is asserted impossible over every prompt and
state), train-only q01/q99 normalisation (pooled over tasks, read from norms_mt.npz and re-derived here), state
clipped to [-1, 1], 10 flow steps at evaluation, XLA flags of run_train.sh (forced, not defaults).

Known deviations from the contract text (all deliberate, recorded in config.json):
  * interpreter comparison/vendor/openpi/.venv/bin/python (recipe A's): the root .venv has no jax/flax/orbax;
  * checkpoint disk floor is stricter: refused when free space AFTER the save would be < 20 GiB;
  * numpydantic (imported by openpi) rewrites its ndarray.pyi type stub inside that shared venv under comparison/ on
    every import; a no-op stand-in for numpydantic.meta (which only provides that stub writer) prevents it here, and
    the stub's mtime is checked before/after; sys.dont_write_bytecode keeps __pycache__ writes out of ROOT/comparison.

Server usage (GPU7 only; the script refuses any other visible GPU, a busy GPU7, or a CUDA device that is not GPU7):
  cd /nvme4/tower-challenge-training
  CUDA_VISIBLE_DEVICES=7 comparison/vendor/openpi/.venv/bin/python -u comparison_mt/train_mt.py \
      --name <name> --steps <N> --deadline-utc 2026-10-16T08:00:00+00:00 [--fit-steps-to-deadline] \
      [--lighting-aug-prob 0.5]
  Preflight (N steps on one repeated batch containing every task; deletes its own run directory afterwards; default
  --protocol/--norms = the real protocol, which also runs protocol_integrity and the six-task / Task3-2 split checks;
  a test-only protocol, e.g. --protocol comparison_mt/test_protocol/data_protocol_mt.json --norms ..., skips those):
  CUDA_VISIBLE_DEVICES=7 ... comparison_mt/train_mt.py --name <name> --preflight 3 --deadline-utc <ISO>
  Smoke run (the real training path end to end: sample_windows, validation, best rotation, final save, reload check,
  complete.json; scripted selection so every branch runs; deletes its own run directory afterwards):
  CUDA_VISIBLE_DEVICES=7 ... comparison_mt/train_mt.py --name <name> --smoke --steps 3 --eval-every 1 \
      --eval-windows 1 --final-windows 1 --deadline-utc <ISO> [--protocol ... --norms ...]
  Preflight/smoke reports: comparison_mt/{preflight,smoke}_report_<name>_<UTC stamp>.json (never overwritten).
Writes only under comparison_mt/ (run dir, tmp/ caches, openpi-cache/ tokenizer copy, preflight/smoke reports).
"""
import os
import shutil
import signal
import subprocess
import sys
import types
from pathlib import Path

sys.dont_write_bytecode = True      # imported modules never get __pycache__ files written by this process
ROOT = Path('/nvme4/tower-challenge-training')
MT = ROOT / 'comparison_mt'
V2DIR = ROOT / 'evaluation/t45_20261023'             # t45 (T5): own directory (reports, caches, temp files, CPU-test runs)
T45_CODE = ROOT / 't45_20261023'                      # t45: this trainer, mt_phase2.py (proposed)
T45_DATA = Path('/nvme2/tower-challenge-data/t45')     # t45 (T2): prepare_t45.py output (protocols, norms, prepared)
RESUME_DISK_FLOOR_GIB = 150                           # t45 (T6): project floor for the ~40 GB resumable checkpoints
ALLOWED_GPUS = ('0', '1', '2', '3', '4')             # GPU5-7 serve production models (2026-10-19): never used here
# mix (M2): --allowed-gpus may set the allowed set to a subset of 0-5 (GPU5 freed for training, plan 2026-10-22);
# GPU6/7 never. Read from argv here because the guard below runs at import, before argparse.
ALLOWED_GPUS_MAX = ('0', '1', '2', '3', '4', '5', '6', '7')   # t45 2026-10-24 ~06:05Z: + GPU7 (user stopped all endpoints, asked T4 and T5 on 4 GPUs each)


def _argv_allowed_gpus(argv):
    for j, a in enumerate(argv):
        if a == '--allowed-gpus' and j + 1 < len(argv):
            return argv[j + 1]
        if a.startswith('--allowed-gpus='):
            return a.split('=', 1)[1]
    return None


if __name__ == '__main__' and _argv_allowed_gpus(sys.argv) is not None:
    _req = tuple(_argv_allowed_gpus(sys.argv).split(','))
    if not _req or not set(_req) <= set(ALLOWED_GPUS_MAX) or len(set(_req)) != len(_req):
        raise SystemExit(f'--allowed-gpus must be distinct indices from {ALLOWED_GPUS_MAX}, got {_req}')
    ALLOWED_GPUS = _req
RUNS_ROOTS = (MT / 'runs', V2DIR / 'test_runs')       # the only places a run directory may be created
# The root partition is small: every temp/cache location lives under evaluation/mt_v2_20261019/tmp. The tokenizer
# directory comparison_mt/openpi-cache already holds the tokenizer (checked below) and is only read.
for _k, _v in [('TMPDIR', V2DIR / 'tmp'), ('HF_HOME', V2DIR / 'tmp/hf_home'), ('XDG_CACHE_HOME', V2DIR / 'tmp/xdg_cache'),
               ('OPENPI_DATA_HOME', MT / 'openpi-cache'),
               ('CUDA_CACHE_PATH', V2DIR / 'tmp/cuda_cache'), ('TRITON_CACHE_DIR', V2DIR / 'tmp/triton_cache')]:
    os.environ[_k] = str(_v)
    if _v.parent == V2DIR / 'tmp' or _v == V2DIR / 'tmp':
        _v.mkdir(parents=True, exist_ok=True)
# No persistent XLA compilation cache (train_mt.py used one): with jax 0.5.3 an XLA:CPU executable loaded from the cache
# returned CONSTANT jax.random.beta samples (all 0.63636; openpi draws the flow-matching time with beta), while the
# fresh compile and the GPU (fresh and cached) were correct (evaluation/mt_v2_20261019/cache_probe.py, 2026-10-19).
# Compiling afresh costs ~1 min per process start; it removes the whole failure class. Removed before JAX is imported.
os.environ.pop('JAX_COMPILATION_CACHE_DIR', None)
# Forced (never setdefault): a caller's environment must not silently change recipe A's XLA flags or the GPU mapping.
FORCED_ENV = {
    'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',                    # CUDA ordinal 7 = nvidia-smi index 7 (verified after init too)
    'XLA_FLAGS': '--xla_gpu_enable_triton_gemm=false',    # exactly what recipe A's run_train.sh exports
    'XLA_PYTHON_CLIENT_MEM_FRACTION': '.90',
    'TOWER_DEADLINE': '2099-01-01T00:00:00+00:00',        # comparison_pi05's own budget; --deadline-utc rules here
    'HF_HUB_OFFLINE': '1', 'WANDB_MODE': 'disabled', 'HF_HUB_DISABLE_TELEMETRY': '1', 'DO_NOT_TRACK': '1',
    'OMP_NUM_THREADS': '8', 'OPENBLAS_NUM_THREADS': '8'}
os.environ.update(FORCED_ENV)


def nvidia_smi(*query):
    out = subprocess.run(['nvidia-smi', *query, '--format=csv,noheader'], capture_output=True, text=True, check=True)
    return [tuple(x.strip() for x in line.split(',')) for line in out.stdout.splitlines() if line.strip()]


def gpu_guard():
    """Refuse to start unless CUDA_VISIBLE_DEVICES is a non-empty comma list of distinct nvidia-smi indices from
    ALLOWED_GPUS and none of them has a compute process or more than 1 GiB in use (generalises train_mt.py's
    gpu7_guard to the set of devices given). Runs at import, before JAX is imported (see below)."""
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    indices = visible.split(',')
    if not visible or not all(i.isdigit() for i in indices) or len(set(indices)) != len(indices):
        raise SystemExit(f'train_mt_v2.py: CUDA_VISIBLE_DEVICES must list distinct GPU indices, got {visible!r}')
    if not set(indices) <= set(ALLOWED_GPUS):
        raise SystemExit(f'train_mt_v2.py may use only GPUs {ALLOWED_GPUS}, got {indices}')
    info = {r[0]: r for r in nvidia_smi('--query-gpu=index,uuid,pci.bus_id,name,memory.used')}
    gpus = []
    for i in indices:
        if i not in info:
            raise SystemExit(f'no GPU {i}')
        uuid = info[i][1]
        busy = [r for r in nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory') if r[0] == uuid]
        used_mib = float(info[i][4].split()[0])
        if busy or used_mib > 1024:
            raise SystemExit(f'GPU{i} is in use ({used_mib} MiB, processes {busy}), refusing to start')
        gpus.append({'index': i, 'uuid': uuid, 'pci_bus_id': info[i][2], 'name': info[i][3], 'memory_used_mib': used_mib})
    return gpus


def gpu_owner_check(gpus, timeout=60):
    """After JAX created its CUDA client: this process holds memory on exactly the given GPUs' UUIDs and on no other
    GPU, and no other process shares them (independent of CUDA's device order; closes the gap after gpu_guard())."""
    pid, mine, others = str(os.getpid()), set(), []
    want = {g['uuid'] for g in gpus}
    end = time.monotonic() + timeout
    while True:
        apps = nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory')
        mine = {r[0] for r in apps if r[1] == pid}
        others = [r for r in apps if r[0] in want and r[1] != pid]
        if mine >= want or time.monotonic() > end:
            break
        time.sleep(2)
    if mine != want or others:
        raise SystemExit(f'GPU check failed after JAX init: this process on {sorted(mine)} (want exactly '
                         f'{sorted(want)}), other processes on them: {others}')
    return {'pid': int(pid), 'gpu_uuids_of_this_process': sorted(mine), 'other_processes_on_these_gpus': others}


# The GPU guard runs here, before anything imports JAX (as train_mt.py's gpu7_guard), whenever this file is the main
# program on a GPU platform. CPU test mode (JAX_PLATFORMS=cpu, no CUDA device) and imports by tests skip it; there
# MT2_CPU_DEVICES=<n> (CPU only) gives XLA n host devices, set before the CPU client exists.
CPU_PLATFORM = os.environ.get('JAX_PLATFORMS') == 'cpu'
if __name__ == '__main__' and not CPU_PLATFORM:
    GPU_INFO = gpu_guard()
else:
    GPU_INFO = None
    if CPU_PLATFORM and int(os.environ.get('MT2_CPU_DEVICES', '1')) > 1:
        # CPU only: n host devices. NOT used by the CPU tests: with jax 0.5.3, XLA:CPU's thunk runtime deadlocked or
        # mismatched the in-process AllReduce rendezvous of collectives inside while loops (4 host devices), and the
        # classic runtime (--xla_cpu_use_thunk_runtime=false) crashed compiling (hlo_evaluator, threefry fold_in);
        # the tests therefore run on one host device and data parallelism is checked on the GPUs (preflight).
        os.environ['XLA_FLAGS'] += f' --xla_force_host_platform_device_count={int(os.environ["MT2_CPU_DEVICES"])}'

# The paligemma tokenizer copy in comparison_mt/openpi-cache (made by train_mt.py) is only read here.
TOKENIZER = MT / 'openpi-cache/big_vision/paligemma_tokenizer.model'
TOKENIZER_SHA = '8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6'  # recipe A config.json
assert TOKENIZER.exists(), f'{TOKENIZER} missing (train_mt.py creates it; this trainer only reads it)'

# numpydantic/__init__.py calls numpydantic.meta.update_ndarray_stub(), which rewrites ndarray.pyi inside the shared
# venv under comparison/ (a type stub, no runtime effect). numpydantic.meta provides nothing else that is imported, so a
# no-op stand-in keeps this process from writing there; the stub's mtime is checked after the imports and at the end.
import importlib.util  # noqa: E402
_PYI = Path(importlib.util.find_spec('numpydantic').submodule_search_locations[0]) / 'ndarray.pyi'
assert 'numpydantic' not in sys.modules
_META_SHIM = types.ModuleType('numpydantic.meta')
_STUB_WRITER_CALLS = []     # v2: every call numpydantic makes to the (replaced) stub writer is counted here
_META_SHIM.update_ndarray_stub = lambda: _STUB_WRITER_CALLS.append(1)
sys.modules['numpydantic.meta'] = _META_SHIM


def _pyi_mtime():
    return _PYI.stat().st_mtime_ns if _PYI.exists() else None


_PYI_MTIME0 = _pyi_mtime()

sys.path.insert(0, str(ROOT))
from comparison_pi05 import (  # noqa: E402  (environment above must be set first)
    Data as RecipeData, R as COMPARISON, PROMPT as T32_PROMPT, C, M, pi0_config, optimizer, sharding,
    weight_loaders, official_train, metrics, jax, nnx, tokenizer,
)
import argparse  # noqa: E402
import collections  # noqa: E402  (t45: init_tree_check)
import dataclasses  # noqa: E402
import datetime  # noqa: E402
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from types import SimpleNamespace  # noqa: E402
import augmax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402

# The prompt rule shared with the serving adapter, loaded from this script's own directory by path (never a same-named
# module elsewhere on sys.path); its sha256 goes into config.json.
MT_PROMPT_PATH = MT / 'mt_prompt.py'                 # t45: comparison_mt/mt_prompt.py (read only; has Task4/5)
_mt_prompt_spec = importlib.util.spec_from_file_location('mt_prompt', MT_PROMPT_PATH)
mt_prompt = importlib.util.module_from_spec(_mt_prompt_spec)
_mt_prompt_spec.loader.exec_module(mt_prompt)
# The multi-arm gripper-event counters shared with a future server, loaded the same way.
MT_PHASE_PATH = MT / 'mt_phase.py'                   # t45: comparison_mt/mt_phase.py (mt_phase-1, read only)
_mt_phase_spec = importlib.util.spec_from_file_location('mt_phase', MT_PHASE_PATH)
mt_phase = importlib.util.module_from_spec(_mt_phase_spec)
_mt_phase_spec.loader.exec_module(mt_phase)
# t45 (T4): PROPOSED mt_phase-2 (EVENT_CAP 600); selected only by --phase-input events2 (main() rebinds mt_phase).
MT_PHASE2_PATH = T45_CODE / 'mt_phase2.py'
MT_PHASE3_PATH = T45_CODE / 'mt_phase3.py'          # t45 (T7): mt_phase-3, 30 Hz steps, EVENT_CAP 1800
MT_PHASE_T4_PATH = T45_CODE / 'mt_phase_t4.py'      # t45 (T8): mt_phase-t4s1, Task4 push-stroke counters, 30 Hz
PHASE_MODULE_PATHS = {'events': MT_PHASE_PATH, 'events2': MT_PHASE2_PATH, 'events3': MT_PHASE3_PATH,
                      'strokes': MT_PHASE_T4_PATH}
PHASE_INPUTS = ('none', 'events', 'events2', 'events3', 'strokes')
PHASE_RATE = {'none': (10, 30), 'events': (10,), 'events2': (10,), 'events3': (30,), 'strokes': (30,)}     # t45 (T7, T8)


def load_phase_module(phase_input):
    """t45 (T4): the counter module of an events phase input (by path), or mt_phase-1 for 'none' (unused then)."""
    path = PHASE_MODULE_PATHS.get(phase_input, MT_PHASE_PATH)
    spec = importlib.util.spec_from_file_location({'events2': 'mt_phase2', 'events3': 'mt_phase3',
                                                   'strokes': 'mt_phase_t4'}.get(phase_input, 'mt_phase'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path
SAMPLINGS = ('sqrt', 'proportional')


def write_guard_state():
    """v2: the pass criterion is 'this process cannot write the stub' (stub_write_prevented): the no-op shim is the
    numpydantic.meta in use and intercepted numpydantic's import-time call. train_mt.py required the stub's mtime to
    be unchanged instead; on 2026-10-19 that failed CPU and GPU preflights spuriously, because OTHER processes import
    numpydantic from the same shared venv and rewrite the stub (mtime 15:18 CST, after every test of this trainer had
    ended). The mtime comparison is still recorded, for information only."""
    imported = 'numpydantic' in sys.modules
    shim = sys.modules.get('numpydantic.meta') is _META_SHIM
    return {'numpydantic_imported': imported, 'numpydantic_meta_is_noop_shim': shim,
            'stub_writer_calls_intercepted': len(_STUB_WRITER_CALLS),
            'stub_write_prevented': bool(shim and (not imported or len(_STUB_WRITER_CALLS) >= 1)),
            'ndarray_pyi': str(_PYI), 'ndarray_pyi_unchanged': _pyi_mtime() == _PYI_MTIME0,
            'ndarray_pyi_note': 'mtime may change through other processes using the same venv (not attributable)',
            'dont_write_bytecode': sys.dont_write_bytecode}


WRITE_GUARD_AFTER_IMPORT = write_guard_state()
assert WRITE_GUARD_AFTER_IMPORT['stub_write_prevented'], WRITE_GUARD_AFTER_IMPORT

TASKS = None        # t45 (T1): set from --tasks in main()
T32 = 'task3-2_vertical_stacking_2'
FAMILY_TASKS = {'t4': ['task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3'],
                't5': ['task5-2_tower_insertion_2', 'task5-3_tower_insertion_3']}
CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']
Q_KEYS = ['state_center', 'state_scale', 'action_center', 'action_scale']
HORIZON, DIMS, PAD, MAX_TOKENS = 16, 18, 14, 128
ACTIVE_PTP = 1e-4
EVAL_BATCH = 8
DISK_FLOOR_GIB = 20
DIM_NAMES = [f'L_j{i}' for i in range(1, 8)] + ['L_grip'] + [f'B_j{i}' for i in range(1, 8)] + ['B_grip', 'lift_L', 'lift_B']
SUMMARY_KEYS = ['normalized_active_mse', 'active_joint_rmse_rad', 'gripper_mae_mm']
# Time-plan estimates in seconds (conservative; 2026-10-15 GPU7 preflight at batch 8: model init 13, first step with
# compile 24, 1.19 per step after compile, params-only save 11.6, restore 4.7). Evaluation cost is per batch of 8.
EST = {'startup': 120.0, 'eval_batch': 1.0, 'save': 20.0, 'restore': 20.0, 'compile': 60.0,
       'resume_save': 240.0}     # v2: full train state (params + AdamW moments, ~40 GB) per resumable checkpoint
# Training-only lighting augmentation (user decision 2026-10-15). One draw per training sample, applied to all three
# cameras of that sample: brightness ~ log-uniform, white balance from colour temperature ~ uniform (Kelvin -> RGB
# black-body approximation, gains normalised so that 6500 K = (1, 1, 1) and then divided by their own Rec. 601 luma:
# lighting intensity and colour temperature are separate factors of the official scene definition, decision
# 2026-10-15). Own numpy stream, independent of the window sampler (the sampled windows do not depend on the
# augmentation setting).
LIGHTING = {'brightness_range': (0.25, 2.0), 'kelvin_range': (3000.0, 8500.0), 'neutral_kelvin': 6500.0,
            'rng_stream': 0x4C494748}
LUMA_WEIGHTS = (0.299, 0.587, 0.114)     # Rec. 601: white-balance gains are normalised to unit luma with these
PROMPT_DECISION = 'user decision 2026-10-15 (chat): ' + mt_prompt.RULE
DEVIATIONS = [
    'interpreter comparison/vendor/openpi/.venv/bin/python (recipe A); the root .venv has no jax/flax/orbax',
    f'checkpoint refused when /nvme4 would keep < {DISK_FLOOR_GIB} GiB AFTER the save (contract: free < {DISK_FLOOR_GIB} GiB)',
    'numpydantic.meta replaced by a no-op module so importing openpi does not rewrite ndarray.pyi under comparison/',
    'v2: caches/temp files under evaluation/mt_v2_20261019/tmp, reports under evaluation/mt_v2_20261019/reports',
    'v2: no persistent XLA compilation cache (cached XLA:CPU executables returned constant jax.random.beta samples, '
    'jax 0.5.3; evaluation/mt_v2_20261019/cache_probe.py); every process compiles afresh',
    'v2: write guard = the no-op numpydantic.meta shim intercepted the stub writer (stub_write_prevented); the stub '
    'mtime is recorded only, since other processes sharing the venv rewrite it',
]


# ------------------------------------------------------------------------------------------------------- helpers
def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def _json(value):
    return json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))


def write_json(path, value):
    path.write_text(_json(value))


def write_json_new(path, value):
    """Exclusive create: an existing file is never overwritten."""
    with open(path, 'x') as f:
        f.write(_json(value))


def append_jsonl(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row) + '\n')


def free_gib(path='/nvme4'):
    return shutil.disk_usage(path).free / 2**30


def count(tree):
    return sum(x.size for x in jax.tree.leaves(tree))


def task_stats(actions):
    """comparison_data.py's norms.npz definition, applied to one task's train actions."""
    return {'action_mean': actions.mean(0), 'action_std': np.maximum(actions.std(0), 1e-3),
            'active': np.ptp(actions, axis=0) > ACTIVE_PTP, 'action_min': actions.min(0), 'action_max': actions.max(0)}


def flat(result, prefix):
    """TensorBoard scalars of one evaluate() result."""
    out = {f'{prefix}/mean_{k}': result['mean_' + k] for k in SUMMARY_KEYS}
    for t, r in result['per_task'].items():
        out.update({f'{prefix}/{t}/{k}': r[k] for k in SUMMARY_KEYS})
    return out


def lighting_tb(summary):
    """TensorBoard scalars of a LightingAug.summary() (None values are skipped by TensorBoard.scalars)."""
    return {f'lighting_aug/{k}': summary[k] for k in ('p', 'fraction_applied', 'brightness_min', 'brightness_max',
                                                       'brightness_geomean', 'kelvin_min', 'kelvin_max', 'kelvin_mean')}


def quantile_norm(state, actions):
    """comparison_pi05.Data's q01/q99 normalisation."""
    q = {}
    for name, arr in [('state', state), ('action', actions)]:
        lo, hi = np.quantile(arr, [.01, .99], axis=0).astype('float32')
        q[name + '_center'] = (lo + hi) / 2
        q[name + '_scale'] = np.maximum((hi - lo) / 2, 1e-3)
    return q


def n_batches(windows):
    """Evaluation batches of EVAL_BATCH, formed per task (see evaluate)."""
    per = {}
    for t, _, _ in windows:
        per[t] = per.get(t, 0) + 1
    return sum(-(-n // EVAL_BATCH) for n in per.values())


def dataset_instruction(spec):
    """The dataset's HDF5 instruction of a protocol task (prepare_mt.py writes it as `prompt`): a record, not a prompt."""
    return spec['dataset_instruction'] if 'dataset_instruction' in spec else spec['prompt']


# ------------------------------------------------------------------------- lighting augmentation (training only)
def kelvin_to_rgb(kelvin):
    """Black-body colour of a colour temperature as 0-255 RGB: Tanner Helland's standard fit (valid 1000-40000 K)."""
    t = np.asarray(kelvin, dtype=np.float64) / 100.0
    hot = np.maximum(t - 60.0, 1e-9)
    r = np.where(t <= 66.0, 255.0, 329.698727446 * hot ** -0.1332047592)
    g = np.where(t <= 66.0, 99.4708025861 * np.log(t) - 161.1195681661, 288.1221695283 * hot ** -0.0755148492)
    b = np.where(t >= 66.0, 255.0,
                 np.where(t <= 19.0, 0.0, 138.5177312231 * np.log(np.maximum(t - 10.0, 1e-9)) - 305.0447927307))
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0)


def rec601_luma(rgb):
    """Rec. 601 luma (LUMA_WEIGHTS) of [..., 3] RGB values or gains, evaluated element-wise in a fixed order, so the
    float result of a row does not depend on the batch shape (a BLAS matmul gives 1.0 for a [n, 3] row of ones but
    1 - 1.1e-16 for a single [3] vector)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return LUMA_WEIGHTS[0] * rgb[..., 0] + LUMA_WEIGHTS[1] * rgb[..., 1] + LUMA_WEIGHTS[2] * rgb[..., 2]


def white_balance_gains(kelvin):
    """Per-channel (R, G, B) gains of a colour temperature: kelvin_to_rgb(T) / kelvin_to_rgb(6500 K), then divided by
    their own Rec. 601 luma (decision 2026-10-15, following the official scene definition, where lighting intensity
    0.25-2.0x and colour temperature 3000-8500 K are separate factors): T changes chromaticity only, luma(gains) == 1
    for every T (up to float rounding, < 1e-15), so the luminance of an applied draw is set by the brightness factor
    alone. The channel ratios (B/R, G/R) are those of the black-body fit. The luma is taken relative to
    rec601_luma((1, 1, 1)) (= 1 in exact arithmetic, 1 - 1.1e-16 in float64), so 6500 K stays exactly (1, 1, 1).
    Per-channel gains then span 0.580 (B at 3000 K) to 1.318 (R at 3000 K): warm T raises R above 1, cool T raises B."""
    g = kelvin_to_rgb(kelvin) / kelvin_to_rgb(LIGHTING['neutral_kelvin'])
    return g / (rec601_luma(g) / rec601_luma(np.ones(3)))[..., None]


def lighting_luminance(points=55001):
    """Effective luminance factor of an APPLIED draw = brightness x luma(white-balance gains), Rec. 601 luma. The gains
    are luminance-normalised (white_balance_gains), so luma(gains) == 1 for every T and the effective factor IS the
    brightness factor: log-uniform on [0.25, 2.0] (min 0.25, max 2.0, geomean sqrt(0.5), mean 1.75 / ln 8, nothing
    outside the range). The statistics below are still computed from the code, not asserted: closed form over brightness
    ~ log-uniform, `points` temperatures (0.1 K grid) over T ~ uniform. All of this is before clipping at 255:
    per-channel gains reach 2.0 x 1.318 = 2.64 (R at 3000 K), so pixels brighter than ~97 can clip in the brightest
    warm draws and their realised luminance is then below the brightness factor (`clipping`)."""
    b_lo, b_hi = LIGHTING['brightness_range']
    k_lo, k_hi = LIGHTING['kelvin_range']
    g = white_balance_gains(np.linspace(k_lo, k_hi, points))
    w = rec601_luma(g)
    span, mean_log_b, mean_b = np.log(b_hi / b_lo), (np.log(b_lo) + np.log(b_hi)) / 2, (b_hi - b_lo) / np.log(b_hi / b_lo)

    def luma(kelvin):
        return round(float(rec601_luma(white_balance_gains(kelvin))), 4)

    return {
        'luma_weights_rec601': list(LUMA_WEIGHTS), 'white_balance_luminance_normalised': True,
        'white_balance_luma': {'at_3000K': luma(3000.0), 'at_5000K': luma(5000.0), 'at_6500K': luma(6500.0),
                               'at_8500K': luma(8500.0), 'min': float(w.min()), 'max': float(w.max()),
                               'mean_over_T': float(w.mean()), 'max_abs_deviation_from_1': float(np.abs(w - 1).max())},
        'brightness_factor_alone': {'min': b_lo, 'max': b_hi, 'geomean': float(np.exp(mean_log_b)), 'mean': float(mean_b)},
        'effective_luminance_factor': {
            'equals_brightness_factor': bool(np.abs(w - 1).max() < 1e-12),
            'min': float(b_lo * w.min()), 'max': float(b_hi * w.max()),
            'geomean': float(np.exp(mean_log_b + np.log(w).mean())), 'mean': float(mean_b * w.mean()),
            # P(b w < b_lo | T) = clip(-log w, 0, span) / span for log-uniform b; likewise above b_hi (float noise only)
            f'fraction_below_{b_lo}': float(np.mean(np.clip(-np.log(w), 0, span)) / span),
            f'fraction_above_{b_hi}': float(np.mean(np.clip(np.log(w), 0, span)) / span)},
        'clipping': {
            'white_balance_channel_gain_min': float(g.min()), 'white_balance_channel_gain_max': float(g.max()),
            'max_channel_gain': float(b_hi * g.max()), 'never_clipped_below_pixel_value': float(255.0 / (b_hi * g.max())),
            'note': 'uint8 x gain is clipped at 255 (apply_lighting); a clipped pixel keeps less than the drawn '
                    'brightness and loses the white-balance ratio, so the luminance equality holds for unclipped '
                    'pixels only'}}


def apply_lighting(images, lighting):
    """images uint8 [B, cameras, H, W, RGB]. Rows with lighting['applied'] get pixel * gains[row] (one brightness x
    white-balance gain per channel, the same for all cameras of the sample) in float32, clipped to [0, 255], rounded
    to uint8. Other rows, and the input array, are untouched (a batch without applied rows is returned as is)."""
    rows = np.flatnonzero(lighting['applied'])
    if not len(rows):
        return images
    assert images.dtype == np.uint8 and images.ndim == 5 and images.shape[-1] == 3 and len(lighting['applied']) == len(images)
    out = images.copy()
    gains = lighting['gains'][rows].astype(np.float32)[:, None, None, None, :]
    out[rows] = np.rint(np.clip(images[rows].astype(np.float32) * gains, 0.0, 255.0)).astype(np.uint8)
    return out


class LightingAug:
    """Training-only per-sample lighting draws: deterministic given the seed (own numpy stream), summary for logs.
    Every sample always consumes the same three numbers (u, log-brightness, kelvin), so the parameters a sample gets do
    not depend on p; p only decides (u < p) whether they are applied."""

    def __init__(self, p, seed):
        assert 0.0 <= p <= 1.0, f'--lighting-aug-prob {p} outside [0, 1]'
        self.p, self.seed = float(p), int(seed)
        self.rng = np.random.default_rng([self.seed, LIGHTING['rng_stream']])
        self.samples, self.brightness, self.kelvin = 0, [], []

    def draw(self, n):
        lo, hi = LIGHTING['brightness_range']
        k_lo, k_hi = LIGHTING['kelvin_range']
        u = self.rng.random(n)
        brightness = np.exp(self.rng.uniform(np.log(lo), np.log(hi), n))
        kelvin = self.rng.uniform(k_lo, k_hi, n)
        applied = u < self.p
        self.samples += n
        self.brightness += brightness[applied].tolist()
        self.kelvin += kelvin[applied].tolist()
        return {'applied': applied, 'brightness': brightness, 'kelvin': kelvin,
                'gains': brightness[:, None] * white_balance_gains(kelvin)}

    def summary(self):
        b, k = np.array(self.brightness), np.array(self.kelvin)
        out = {'p': self.p, 'samples': self.samples, 'applied': len(b),
               'fraction_applied': len(b) / self.samples if self.samples else None}
        for name, arr in (('brightness', b), ('kelvin', k)):
            out.update({f'{name}_min': float(arr.min()) if len(arr) else None,
                        f'{name}_max': float(arr.max()) if len(arr) else None})
        out['brightness_geomean'] = float(np.exp(np.log(b).mean())) if len(b) else None
        out['kelvin_mean'] = float(k.mean()) if len(k) else None
        return out

    @staticmethod
    def settings(p, seed):
        return {'probability_per_sample': p, 'seed': seed, 'rng': f'numpy default_rng([seed, {LIGHTING["rng_stream"]:#x}]), '
                'independent of the window sampler default_rng(seed)',
                'brightness': f'log-uniform {list(LIGHTING["brightness_range"])}',
                'colour_temperature_kelvin': f'uniform {list(LIGHTING["kelvin_range"])}',
                'white_balance': 'per-channel RGB gains = kelvin_to_rgb(T) / kelvin_to_rgb(6500 K) (Tanner Helland '
                                 'black-body fit), divided by their own Rec. 601 luma: luminance-normalised (decision '
                                 '2026-10-15: intensity and colour temperature are separate factors), so T changes '
                                 'chromaticity only and the effective luminance factor brightness x luma(gains) equals '
                                 'the brightness factor, log-uniform on the brightness range (before clipping at 255): '
                                 'see luminance',
                'gains_at': {str(int(k)): [round(float(x), 4) for x in white_balance_gains(k)]
                             for k in (3000, 4000, 5000, 6500, 7500, 8500)},
                'luminance': lighting_luminance(),
                'applied_to': 'one draw per training sample, the same gains on all three cameras of that sample',
                'arithmetic': 'uint8 -> float32, x gains, clip [0, 255], round, uint8 (gains up to 2.64 per channel: '
                              'see luminance.clipping)',
                'order': 'host batch (MTData.batch) before M.Observation.from_dict and before openpi preprocess / '
                         'native augmentation in train_step (unchanged, as recipe A)',
                'never_in': ['validation', 'evaluation', 'recipe-A batch-equivalence check', 'preflight probe loss',
                             'reload-parity checks', 'mask routing / prompt audit']}


# ---------------------------------------------------------------------------- minimal TensorBoard scalar writer
# The openpi venv has no tensorboard package; events are written directly (TFRecord framing + Event/Summary protobuf).
def _crc_table():
    table = []
    for n in range(256):
        c = n
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        table.append(c)
    return table


_CRC = _crc_table()


def _masked_crc32c(data):
    c = 0xFFFFFFFF
    for b in data:
        c = _CRC[(c ^ b) & 0xFF] ^ (c >> 8)
    c ^= 0xFFFFFFFF
    return ((((c >> 15) | (c << 17)) & 0xFFFFFFFF) + 0xA282EAD8) & 0xFFFFFFFF


def _varint(n):
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | 0x80 if n else b)
        if not n:
            return bytes(out)


def _len_field(number, payload):
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


class TensorBoard:
    def __init__(self, logdir):
        logdir.mkdir(parents=True, exist_ok=True)
        self.path = logdir / f'events.out.tfevents.{int(time.time())}.{socket.gethostname()}.train_mt'
        self.records = 0
        self.written = []           # (step, tag, float32 value) for the read-back check
        self._event(0, _len_field(3, b'brain.Event:2'))

    def _event(self, step, body):
        event = b'\x09' + struct.pack('<d', time.time()) + b'\x10' + _varint(int(step)) + body
        header = struct.pack('<Q', len(event))
        with open(self.path, 'ab') as f:
            f.write(header + struct.pack('<I', _masked_crc32c(header)) + event + struct.pack('<I', _masked_crc32c(event)))
        self.records += 1

    def scalars(self, step, values):
        items = [(tag, struct.pack('<f', float(v))) for tag, v in values.items() if v is not None and np.isfinite(v)]
        if items:
            self._event(step, _len_field(5, b''.join(_len_field(1, _len_field(1, tag.encode()) + b'\x15' + packed)
                                                      for tag, packed in items)))
            self.written += [(int(step), tag, struct.unpack('<f', packed)[0]) for tag, packed in items]


def _read_varint(buf, pos):
    shift = value = 0
    while True:
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return value, pos


def _proto_fields(buf):
    pos, out = 0, []
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _read_varint(buf, pos)
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        elif wire == 5:
            value, pos = buf[pos:pos + 4], pos + 4
        elif wire == 2:
            n, pos = _read_varint(buf, pos)
            value, pos = buf[pos:pos + n], pos + n
        else:
            raise ValueError(f'protobuf wire type {wire}')
        out.append((number, wire, value))
    return out


def tensorboard_readback(tb):
    """Re-read the event file with a separate parser: TFRecord length + masked CRC32C of every record, the file version
    event, and every Summary.Value (tag, simple_value) with its Event.step, compared with what was written. (The
    writer's format was also read back once with tensorboard 2.20 from the root .venv on 2026-10-15.)"""
    raw = tb.path.read_bytes()
    pos, records, crc_ok, version, scalars = 0, 0, True, None, []
    try:
        while pos < len(raw):
            header = raw[pos:pos + 8]
            (n,) = struct.unpack('<Q', header)
            crc_ok &= struct.unpack('<I', raw[pos + 8:pos + 12])[0] == _masked_crc32c(header)
            event = raw[pos + 12:pos + 12 + n]
            crc_ok &= len(event) == n and struct.unpack('<I', raw[pos + 12 + n:pos + 16 + n])[0] == _masked_crc32c(event)
            pos += 16 + n
            records += 1
            step = 0
            for number, _, value in _proto_fields(event):
                if number == 2:
                    step = value
                elif number == 3:
                    version = value.decode()
                elif number == 5:
                    for vn, _, v in _proto_fields(value):
                        if vn == 1:
                            f = {a: c for a, _, c in _proto_fields(v)}
                            scalars.append((step, f[1].decode(), struct.unpack('<f', f[2])[0]))
        error = None
    except Exception as exc:  # noqa: BLE001 (reported, makes ok False)
        error = f'{type(exc).__name__}: {exc}'
    out = {'file': tb.path.name, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(), 'records': records,
           'records_written': tb.records, 'crc_ok': bool(crc_ok), 'file_version': version,
           'scalars_read': len(scalars), 'scalars_written': len(tb.written), 'scalars_match': scalars == tb.written,
           'error': error}
    out['ok'] = bool(error is None and crc_ok and records == tb.records and version == 'brain.Event:2'
                     and out['scalars_match'] and scalars)
    return out


# --------------------------------------------------------------------------------------------------------- data
def protocol_integrity(protocol, root):
    """Training protocol: per task the three splits are duplicate-free, pairwise disjoint and together equal the task's
    episode list; every episode's own audit.json names this task and episode, carries the task's dataset instruction
    (protocol field `prompt`, see dataset_instruction) and equals the audit recorded in the protocol; no raw episode
    (sha256) appears twice across tasks.
    Guards against validation leakage and against an episode placed under the wrong task or prompt."""
    specs = protocol['tasks']
    protocol_audits = {(a.get('task'), a.get('episode')): a for a in protocol.get('audits', [])}
    raw_sha, n_eps = set(), 0
    for t in sorted(specs):
        sp = {s: list(specs[t]['split'][s]) for s in ('train', 'validation', 'test')}
        for s, v in sp.items():
            assert len(set(v)) == len(v), f'{t}: duplicate episode in {s}'
        for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
            assert set(sp[a]).isdisjoint(sp[b]), f'{t}: {a} and {b} share {sorted(set(sp[a]) & set(sp[b]))[:5]}'
        assert 'episodes' in specs[t], f'{t}: protocol has no episode list'
        assert sorted(sum(sp.values(), [])) == sorted(specs[t]['episodes']), f'{t}: splits != episodes'
        for e in specs[t]['episodes']:
            audit = json.loads((Path(root) / t / e / 'audit.json').read_text())
            assert audit.get('task') == t and audit.get('episode') == e, \
                f'{t}/{e}: audit says {audit.get("task")}/{audit.get("episode")}'
            assert audit.get('instruction') == dataset_instruction(specs[t]), \
                f'{t}/{e}: audit instruction != the task\'s dataset instruction'
            assert protocol_audits.get((t, e)) == audit, f'{t}/{e}: audit.json differs from the protocol audit'
            raw_sha.add(audit['sha256'])
            n_eps += 1
    assert len(raw_sha) == n_eps, 'the same raw episode appears more than once across tasks'
    return {'splits_disjoint_and_complete': True, 'audits_checked': n_eps,
            'audit_task_episode_instruction_match': True, 'audit_equals_protocol_audit': True, 'raw_sha256_unique': True}


class MTData:
    """All episodes of the protocol, tokens precomputed per frame with the episode's task prompt (as Data does).
    Task prompt = mt_prompt.training_prompt(task); every protocol task must be an official variant id.
    v2: phase_input 'events' appends mt_phase.episode_features row i (counters after actions[0..i-1]) to the clipped
    normalised state of frame i, for the tokens and for the model state; sampling 'proportional' weights tasks by
    their number of training windows. phase_input 'none' + sampling 'sqrt' is train_mt.py's MTData exactly."""

    def __init__(self, protocol_path, norms_path, tok, phase_input='none', sampling='sqrt', offset_roots=(),
                 offset_verify='full'):
        assert phase_input in PHASE_INPUTS and sampling in SAMPLINGS, (phase_input, sampling)
        # mix (M1): offset windows need proportional sampling (uniform over all training windows)
        assert not offset_roots or sampling == 'proportional', '--offset-roots requires --sampling proportional'
        self.phase_input, self.sampling = phase_input, sampling
        self.phase_features = mt_phase.FEATURES if phase_input in ('events', 'events2', 'events3', 'strokes') else 0     # t45 (T4, T7, T8)
        self.state_dims = DIMS + self.phase_features       # values tokenised and placed in the model state
        self.state_pad = 32 - self.state_dims              # zero padding of the model state to 32 (PAD when none)
        self.protocol_path, self.norms_path = Path(protocol_path).resolve(), Path(norms_path).resolve()
        for p in (self.protocol_path, self.norms_path):
            assert MT in p.parents or T45_DATA in p.parents, f'{p} must be inside {MT} or {T45_DATA}'   # t45 (T2)
        self.protocol_text = self.protocol_path.read_text()
        self.protocol = json.loads(self.protocol_text)
        self.protocol_sha = sha256_file(self.protocol_path)
        self.norms_sha = sha256_file(self.norms_path)
        self.sidecars = {}
        for path, sha in ((self.protocol_path, self.protocol_sha), (self.norms_path, self.norms_sha)):
            side = path.with_suffix('.sha256')
            if side.exists():
                assert side.read_text().strip() == sha, f'{side} does not match {path.name}'
                self.sidecars[path.name] = 'matches'
        self.test_only = bool(self.protocol.get('test_only')) or 'partial' in self.protocol
        self.rate = int(self.protocol.get('rate_hz', 10))      # t45 (T7): 10 Hz protocols carry no rate_hz
        assert self.protocol['cameras'] == CAMERAS, self.protocol['cameras']
        self.root = Path(self.protocol.get('prepared_root', self.protocol_path.parent / 'prepared'))
        self.tasks = sorted(self.protocol['tasks'])
        specs = self.protocol['tasks']
        for t in self.tasks:
            assert t in mt_prompt.OFFICIAL_VARIANTS, f'{t}: not an official task_variant id (mt_prompt.OFFICIAL_VARIANTS)'
        # The prompt rule (user decision 2026-10-15): official instruction of the family + layer suffix. The
        # protocol's own text is the dataset's HDF5 instruction and is only recorded.
        self.prompts = {t: mt_prompt.training_prompt(t) for t in self.tasks}
        self.dataset_instructions = {t: dataset_instruction(specs[t]) for t in self.tasks}
        assert len(set(self.prompts.values())) == len(self.tasks), f'task prompts must be distinct: {self.prompts}'
        self.lighting_batches = 0       # host batches built with lighting augmentation (training only)
        self.split = {t: {s: list(specs[t]['split'][s]) for s in ('train', 'validation', 'test')} for t in self.tasks}
        for t in self.tasks:
            assert isinstance(self.prompts[t], str) and self.prompts[t].strip(), f'{t}: empty prompt'
            assert self.split[t]['train'] and self.split[t]['validation'], f'{t}: empty train or validation split'

        # Test-only protocols may reuse a single episode for train and validation and are exempt.
        self.integrity = None if self.test_only else protocol_integrity(self.protocol, self.root)

        self.items = {}
        for t in self.tasks:
            for e in sorted(set(sum(self.split[t].values(), []))):
                d = self.root / t / e
                item = {'images': np.load(d / 'images.npy', mmap_mode='r'),
                        'state': np.load(d / 'state.npy'), 'actions': np.load(d / 'actions.npy')}
                n = len(item['state'])
                assert n >= HORIZON and item['images'].shape == (n, 3, 224, 224, 3) and item['images'].dtype == np.uint8
                assert item['state'].shape == (n, DIMS) and item['actions'].shape == (n, DIMS)
                assert item['state'].dtype == np.float32 and item['actions'].dtype == np.float32
                assert np.isfinite(item['state']).all() and np.isfinite(item['actions']).all()
                if self.phase_features:
                    # row i = gripper-event counters after the recorded commands 0..i-1 (strictly before frame i)
                    item['phase'] = mt_phase.episode_features(item['actions'])
                    assert item['phase'].shape == (n + 1, self.phase_features) and item['phase'].dtype == np.float32
                    assert np.all(np.abs(item['phase']) <= 1) and np.all(item['phase'][0] == -1)
                self.items[t, e] = item

        # Windows exactly as Data.ids: every start frame with 16 future actions.
        self.ids = {s: {t: [(t, e, i) for e in self.split[t][s] for i in range(len(self.items[t, e]['state']) - 15)]
                        for t in self.tasks} for s in ('train', 'validation')}
        # mix (M1): offset-phase pseudo-episodes, TRAIN-only windows appended after the 0::3 windows of their task
        self.train_episodes = {t: list(self.split[t]['train']) for t in self.tasks}
        self.offsets = self.load_offsets(offset_roots, offset_verify) if offset_roots else None
        self.train_frames = {t: int(sum(len(self.items[t, e]['state']) for e in self.split[t]['train'])) for t in self.tasks}
        for t in self.tasks:
            fkey = f'frames{self.rate}'     # t45 (T7): frames10 (10 Hz protocols) or frames30
            declared = specs[t].get(fkey, {}).get('train')
            assert declared is None or declared == self.train_frames[t], f'{t}: {fkey} train {declared} != {self.train_frames[t]}'
        if sampling == 'sqrt':
            w = np.sqrt(np.array([self.train_frames[t] for t in self.tasks], dtype=np.float64))
        else:       # proportional: equal epochs per task = uniform over all training windows
            w = np.array([len(self.ids['train'][t]) for t in self.tasks], dtype=np.float64)
        self.weights = w / w.sum()

        # Normalisation: the file is authoritative, and must equal a re-derivation from this protocol's train split.
        norms = dict(np.load(self.norms_path))
        self.norms_file = norms
        train_state = np.concatenate([self.items[t, e]['state'] for t in self.tasks for e in self.split[t]['train']])
        train_actions = {t: np.concatenate([self.items[t, e]['actions'] for e in self.split[t]['train']]) for t in self.tasks}
        q = quantile_norm(train_state, np.concatenate([train_actions[t] for t in self.tasks]))
        for k in Q_KEYS:
            assert norms[k].dtype == np.float32 and np.array_equal(norms[k], q[k]), f'norms {k} != train-split q01/q99'
        self.q = {k: norms[k] for k in Q_KEYS}
        self.active, self.action_mean, self.metric_norm = {}, {}, {}
        for t in self.tasks:
            stats = task_stats(train_actions[t])
            assert np.array_equal(norms['active_' + t], stats['active']), f'active_{t} != ptp > 1e-4 of its train actions'
            self.active[t] = norms['active_' + t].astype(bool)
            fill = norms.get('action_mean_' + t, stats['action_mean'].astype('float32'))
            assert np.array_equal(fill, stats['action_mean'].astype('float32')), f'action_mean_{t} differs'
            self.action_mean[t] = fill
            self.metric_norm[t] = stats
        assert 'active_union' in norms, 'norms file has no active_union'
        assert np.array_equal(norms['active_union'], np.any([self.active[t] for t in self.tasks], axis=0)), 'active_union'

        # Tokens for every frame of every episode (all splits): truncation must be impossible.
        self.max_tokens = {}
        for (t, e), item in self.items.items():
            states = np.clip((item['state'] - self.q['state_center']) / self.q['state_scale'], -1, 1)
            if self.phase_features:
                states = np.concatenate([states, item['phase'][:len(states)]], axis=1)
            assert states.shape[1] == self.state_dims
            tokens, masks = zip(*(tok.tokenize(self.prompts[t], s) for s in states))
            item['tokens'] = np.array(tokens, dtype=np.int32)
            item['masks'] = np.array(masks, dtype=bool)
            self.max_tokens[t] = max(self.max_tokens.get(t, 0), int(item['masks'].sum(1).max()))
        assert max(self.max_tokens.values()) < MAX_TOKENS, f'Prompt/state truncation: {self.max_tokens}'
        print('DATA_READY_MAX_TOKENS', max(self.max_tokens.values()), json.dumps(self.max_tokens), flush=True)

    def load_offsets(self, roots, verify):
        """mix (M1): items and TRAIN windows of the offset pseudo-episodes of every root (prepare_offsets_mt.py
        manifests), in root order then manifest (sorted) order. Returns the summary recorded in config.json."""
        import concurrent.futures as cf
        assert verify in ('full', 'small'), verify
        audits = {(a.get('task'), a.get('episode')): a for a in self.protocol.get('audits', [])}
        summary, seen_k = {'roots': [], 'verify': verify}, set()
        to_hash = []
        for root in roots:
            root = Path(root).resolve()
            assert MT in root.parents, f'{root} must be inside {MT}'
            text = (root / 'OFFSETS_MANIFEST.json').read_text()
            msha = hashlib.sha256(text.encode()).hexdigest()
            assert (root / 'OFFSETS_MANIFEST.sha256').read_text().strip() == msha, f'{root}: manifest sha256 sidecar'
            man = json.loads(text)
            assert man['schema'] == 'offsets-v1' and man['split'] == 'train', (man['schema'], man['split'])
            assert man['base_protocol_sha256'] == self.protocol_sha, f'{root}: made for another protocol'
            assert man['norms_sha256'] == self.norms_sha, f'{root}: made for other norms'
            k = int(man['offset_k'])
            assert k in (1, 2) and k not in seen_k, f'{root}: offset k={k} (duplicate or not 1/2)'
            seen_k.add(k)
            assert not man['missing'] and not man['problems'], f'{root}: incomplete ({len(man["missing"])} missing)'
            per_task = {t: [] for t in self.tasks}
            for key, ep in man['episodes'].items():
                t, e = ep['task'], ep['episode']
                assert key == f'{t}/{e}' and t in self.tasks, key
                assert e in self.split[t]['train'], f'{key}: offset episode is not a TRAIN episode of its task'
                assert e not in self.split[t]['validation'] and e not in self.split[t]['test'], key
                assert self.test_only or ep['raw_sha256'] == audits[(t, e)]['sha256'], f'{key}: raw sha256 != protocol'
                per_task[t].append(e)
            if not self.test_only:
                for t in self.tasks:
                    assert sorted(per_task[t]) == sorted(self.split[t]['train']), f'{root}: {t} train split incomplete'
            frames = {t: 0 for t in self.tasks}
            windows = {t: 0 for t in self.tasks}
            for key in sorted(man['episodes']):
                ep = man['episodes'][key]
                t, e = ep['task'], ep['episode']
                d = root / t / e
                audit = json.loads((d / 'audit.json').read_text())
                assert (audit['array_sha256'] == ep['array_sha256'] and audit['offset_k'] == k
                        and audit['split'] == 'train' and audit['task'] == t and audit['episode'] == e), key
                for n in ('state', 'actions'):
                    assert sha256_file(d / f'{n}.npy') == ep['array_sha256'][n], f'{key}: {n}.npy sha256'
                if verify == 'full':
                    to_hash.append((d / 'images.npy', ep['array_sha256']['images'], key))
                item = {'images': np.load(d / 'images.npy', mmap_mode='r'),
                        'state': np.load(d / 'state.npy'), 'actions': np.load(d / 'actions.npy')}
                n = len(item['state'])
                assert n == ep['frames10'] and n >= HORIZON
                assert item['images'].shape == (n, 3, 224, 224, 3) and item['images'].dtype == np.uint8
                assert item['state'].shape == (n, DIMS) and item['actions'].shape == (n, DIMS)
                assert item['state'].dtype == np.float32 and item['actions'].dtype == np.float32
                assert np.isfinite(item['state']).all() and np.isfinite(item['actions']).all()
                if self.phase_features:     # counters of the pseudo-episode's own commands, as for every episode
                    item['phase'] = mt_phase.episode_features(item['actions'])
                    assert item['phase'].shape == (n + 1, self.phase_features) and item['phase'].dtype == np.float32
                    assert np.all(np.abs(item['phase']) <= 1) and np.all(item['phase'][0] == -1)
                ekey = f'{e}@k{k}'
                assert (t, ekey) not in self.items
                self.items[t, ekey] = item
                self.ids['train'][t] += [(t, ekey, i) for i in range(n - 15)]
                self.train_episodes[t].append(ekey)
                frames[t] += n
                windows[t] += n - 15
            summary['roots'].append({'root': str(root), 'offset_k': k, 'manifest_sha256': msha,
                                     'episodes': len(man['episodes']), 'frames10': frames, 'windows': windows})
        if to_hash:
            def check(x):
                return x[2] if sha256_file(x[0]) != x[1] else None
            with cf.ThreadPoolExecutor(16) as ex:
                bad = [b for b in ex.map(check, to_hash) if b]
            assert not bad, f'offset images sha256 mismatch: {bad[:5]}'
        summary['images_sha256_verified'] = len(to_hash)
        summary['train_windows_total'] = {t: len(self.ids['train'][t]) for t in self.tasks}
        print('OFFSETS_READY', json.dumps(summary), flush=True)
        return summary

    def batch(self, ids, lighting=None):
        """ids: [(task, episode, frame)]. Identical to Data.batch except prompt and inactive mask are per sample.
        lighting: None (every non-training caller), or a LightingAug.draw(len(ids)) for a TRAINING batch: applied to
        the uint8 images before M.Observation.from_dict (i.e. before openpi's preprocessing and native augmentation)."""
        images = np.stack([self.items[t, e]['images'][i] for t, e, i in ids])
        if lighting is not None:
            images = apply_lighting(images, lighting)
            self.lighting_batches += 1
        state = np.stack([self.items[t, e]['state'][i] for t, e, i in ids])
        actions = np.stack([self.items[t, e]['actions'][i:i + HORIZON] for t, e, i in ids])
        st = np.clip((state - self.q['state_center']) / self.q['state_scale'], -1, 1)
        if self.phase_features:     # v2 events: counters after the recorded commands before frame i
            st = np.concatenate([st, np.stack([self.items[t, e]['phase'][i] for t, e, i in ids])], axis=1)
        ac = (actions - self.q['action_center']) / self.q['action_scale']
        inactive = np.stack([~self.active[t] for t, _, _ in ids])               # [B, 18], one row per sample's task
        ac[np.broadcast_to(inactive[:, None, :], ac.shape)] = 0
        ob = M.Observation.from_dict({
            'image': {k: images[:, c] for c, k in enumerate(M.IMAGE_KEYS)},
            'image_mask': {k: np.ones(len(ids), bool) for k in M.IMAGE_KEYS},
            'state': np.pad(st, ((0, 0), (0, self.state_pad))),
            'tokenized_prompt': np.stack([self.items[t, e]['tokens'][i] for t, e, i in ids]),
            'tokenized_prompt_mask': np.stack([self.items[t, e]['masks'][i] for t, e, i in ids])})
        return ob, np.pad(ac, ((0, 0), (0, 0), (0, PAD))).astype('float32')

    def eval_windows(self, per_episode):
        """Fixed windows (np.linspace as Data.eval_ids) of every validation episode, tasks in sorted order."""
        return [(t, e, int(i)) for t in self.tasks for e in self.split[t]['validation']
                for i in np.linspace(0, len(self.items[t, e]['state']) - HORIZON, per_episode, dtype=int)]

    def sample_windows(self, rng, n):
        """Task ~ self.weights (sqrt(train frames) or train windows), then a uniform window of that task."""
        tasks = rng.choice(len(self.tasks), size=n, p=self.weights)
        out = []
        for k in tasks:
            ids = self.ids['train'][self.tasks[k]]
            out.append(ids[rng.integers(len(ids))])
        return out


# ------------------------------------------------------------------------------------------------ checks (CPU)
def recipe_a_parity(data, tok):
    """Every task: batch() equals recipe A's own Data.batch code run with that task's prompt, mask and the MT q."""
    out = {}
    for t in data.tasks:
        ids = data.ids['train'][t][:2] + data.ids['train'][t][-2:]
        items = {}
        for _, e, i in ids:
            src = data.items[t, e]
            n = len(src['state'])
            it = items.setdefault(e, {'images': src['images'], 'state': src['state'], 'actions': src['actions'],
                                      'tokens': np.zeros((n, MAX_TOKENS), np.int32),
                                      'masks': np.zeros((n, MAX_TOKENS), bool)})
            st = np.clip((src['state'][i] - data.q['state_center']) / data.q['state_scale'], -1, 1)
            it['tokens'][i], it['masks'][i] = tok.tokenize(data.prompts[t], st)
        ns = SimpleNamespace(items=items, q=data.q, norm={'active': data.active[t]})
        ob_a, ac_a = RecipeData.batch(ns, [(e, i) for _, e, i in ids])
        ob_m, ac_m = data.batch(ids)
        out[t] = bool(np.array_equal(ac_a, ac_m) and np.array_equal(ob_a.state, ob_m.state)
                      and np.array_equal(ob_a.tokenized_prompt, ob_m.tokenized_prompt)
                      and np.array_equal(ob_a.tokenized_prompt_mask, ob_m.tokenized_prompt_mask)
                      and all(np.array_equal(ob_a.images[k], ob_m.images[k]) for k in M.IMAGE_KEYS))
    return out


def phase_parity(data, tok):
    """v2 events, every task (first two, last two training windows and the frames just after each gripper event of
    one training episode): batch() = recipe A's batch with the three counters appended, i.e. actions, images and the
    18 state values equal the phase-free construction, state[18:21] = mt_phase.features_after(actions[:i]) recomputed
    from the commands BEFORE frame i only, state[21:] = 0, and the tokens are the prompt with the 21 values."""
    out = {}
    for t in data.tasks:
        e0 = data.split[t]['train'][0]
        acts = data.items[t, e0]['actions']
        g = acts[:, [mt_phase.GRIP_DIMS[a] for a in mt_phase.ARMS]]
        # frames right after a gripper-event command (since == 0 again, row >= 2), plus frame 1
        after_event = np.flatnonzero(data.items[t, e0]['phase'][:, 0] == -1)
        frames = sorted({int(i) for i in after_event if 2 <= i <= len(acts) - HORIZON} | {1})[:12]
        ids = data.ids['train'][t][:2] + data.ids['train'][t][-2:] + [(t, e0, i) for i in frames]
        ob, ac = data.batch(ids)
        state = np.asarray(ob.state)
        ok = True
        for j, (_, e, i) in enumerate(ids):
            src = data.items[t, e]
            st = np.clip((src['state'][i] - data.q['state_center']) / data.q['state_scale'], -1, 1)
            feat = mt_phase.features_after(src['actions'][:i])
            ref_ac = (src['actions'][i:i + HORIZON] - data.q['action_center']) / data.q['action_scale']
            ref_ac[:, ~data.active[t]] = 0
            tokens, masks = tok.tokenize(data.prompts[t], np.concatenate([st, feat]))
            plain, _ = tok.tokenize(data.prompts[t], st)
            ok &= bool(np.array_equal(state[j, :DIMS], st) and np.array_equal(state[j, DIMS:data.state_dims], feat)
                       and not state[j, data.state_dims:].any()
                       and np.array_equal(np.asarray(ob.tokenized_prompt)[j], tokens)
                       and np.array_equal(np.asarray(ob.tokenized_prompt_mask)[j], masks)
                       and not np.array_equal(plain, tokens)
                       and np.array_equal(ac[j][:, :DIMS], ref_ac.astype('float32')) and not ac[j][:, DIMS:].any()
                       and all(np.array_equal(np.asarray(ob.images[k])[j],
                                              src['images'][i][c].astype(np.float32) / 255.0 * 2.0 - 1.0)
                               for c, k in enumerate(M.IMAGE_KEYS)))
        out[t] = {'ok': ok, 'windows': len(ids), 'event_frames_checked': frames,
                  'gripper_widths_first_episode_minmax': [float(g.min()), float(g.max())]}
    return out


def metric_norm_formula_check():
    """task_stats() on recipe A's Task3-2 train split reproduces comparison/norms.npz exactly (read only)."""
    old = json.loads((COMPARISON / 'data_protocol.json').read_text())
    ref = dict(np.load(COMPARISON / 'norms.npz'))
    stats = task_stats(np.concatenate([np.load(COMPARISON / 'prepared' / e / 'actions.npy') for e in old['split']['train']]))
    return {k: bool(np.array_equal(stats[k], ref[k])) for k in stats}


def decoded_task_text(text):
    """'Task: <cleaned prompt>' of a decoded pi0.5 token string 'Task: <prompt>, State: <state>;\\nAction: ' (the
    whole task text, so the layer suffix is visible in the audit)."""
    return text.split(', State:', 1)[0].replace('\n', ' ')


def expected_task_text(prompt):
    """What openpi's PaligemmaTokenizer.tokenize puts before ', State:' (its prompt cleaning, pi0.5 format)."""
    return 'Task: ' + prompt.strip().replace('_', ' ').replace('\n', ' ')


def batch_table(data, tok, ids, ob, ac):
    """Per-sample prompt and mask audit of one batch (the decoded task text is recorded in full)."""
    tokens, masks = np.asarray(ob.tokenized_prompt), np.asarray(ob.tokenized_prompt_mask)
    state = np.asarray(ob.state)[:, :data.state_dims]      # v2: the 18 state values + phase features if any
    rows = []
    for j, (t, e, i) in enumerate(ids):
        own = tok.tokenize(data.prompts[t], state[j])
        others = [p for u, p in data.prompts.items() if p != data.prompts[t]]
        text = tok._tokenizer.decode(tokens[j][masks[j]].tolist())
        task_text = decoded_task_text(text)
        zeroed = np.flatnonzero(~data.active[t])
        act = np.flatnonzero(data.active[t])
        expected = (data.items[t, e]['actions'][i:i + HORIZON] - data.q['action_center']) / data.q['action_scale']
        rows.append({
            'slot': j, 'task': t, 'episode': e, 'frame': i, 'n_tokens': int(masks[j].sum()),
            'tokens_equal_own_prompt': bool(np.array_equal(own[0], tokens[j]) and np.array_equal(own[1], masks[j])),
            'tokens_differ_from_every_other_prompt': all(not np.array_equal(tok.tokenize(p, state[j])[0], tokens[j]) for p in others),
            'decoded_prompt_task': task_text,
            'decoded_task_equals_prompt': task_text == expected_task_text(data.prompts[t]),
            'decoded_ends_with_layer_suffix': task_text.endswith(mt_prompt.layer_suffix(t)),
            'zeroed_dims': [DIM_NAMES[d] for d in zeroed],
            'zeroed_target_max_abs': float(np.abs(ac[j][:, zeroed]).max()) if len(zeroed) else 0.0,
            'active_target_equals_normalised_action': bool(np.array_equal(ac[j][:, act], expected[:, act].astype('float32'))),
            'padding_zero': not ac[j][:, DIMS:].any()})
    return rows


def print_table(rows):
    print('PROMPT_MASK_TABLE', flush=True)
    print(f"{'slot':>4} {'task':<31} {'episode':<16} {'frame':>5} {'tok':>4} {'own':>4} {'uniq':>4} {'dec=':>4} "
          f"{'zero|max':>9} {'act=':>4} {'pad0':>4}  zeroed dims / decoded task text (full)", flush=True)
    for r in rows:
        print(f"{r['slot']:>4} {r['task'][:31]:<31} {r['episode'][:16]:<16} {r['frame']:>5} {r['n_tokens']:>4} "
              f"{str(r['tokens_equal_own_prompt'])[0]:>4} {str(r['tokens_differ_from_every_other_prompt'])[0]:>4} "
              f"{str(r['decoded_task_equals_prompt'] and r['decoded_ends_with_layer_suffix'])[0]:>4} "
              f"{r['zeroed_target_max_abs']:>9.2g} {str(r['active_target_equals_normalised_action'])[0]:>4} "
              f"{str(r['padding_zero'])[0]:>4}  {','.join(r['zeroed_dims']) or '-'} | {r['decoded_prompt_task']}", flush=True)


def mask_routing_test(data, ids):
    """Logic test of per-sample mask routing (no data invented, never skipped). For one batch() call every task gets a
    distinct synthetic inactive pattern (binary code k+1 over ceil(log2(n_tasks+1)) dimensions that are informative,
    i.e. the normalised target is non-zero at some horizon step in every row of the batch); every row must equal its
    own task's pattern applied to its normalised target. A row routed to any other task's pattern would differ in at
    least one informative dimension. Too few informative dimensions or fewer than two tasks in the batch = failed."""
    expected = np.stack([((data.items[t, e]['actions'][i:i + HORIZON] - data.q['action_center'])
                          / data.q['action_scale']).astype('float32') for t, e, i in ids])
    informative = np.flatnonzero(np.all(np.any(expected != 0, axis=1), axis=0))
    bits = max(1, int(np.ceil(np.log2(len(data.tasks) + 1))))
    tasks_in_batch = sorted({t for t, _, _ in ids})
    if len(informative) < bits or len(tasks_in_batch) < 2:
        return {'passed': False, 'reason': f'{len(informative)} informative dims (need {bits}), '
                                           f'{len(tasks_in_batch)} tasks in the batch (need >= 2)'}
    dims = informative[:bits]
    saved = dict(data.active)
    try:
        patterns = {}
        for k, t in enumerate(data.tasks):
            m = np.ones(DIMS, bool)
            for b, d in enumerate(dims):
                if (k + 1) >> b & 1:
                    m[d] = False
            data.active[t] = m
            patterns[t] = [DIM_NAMES[d] for d in np.flatnonzero(~m)]
        _, ac = data.batch(ids)
        rows = []
        for j, (t, _, _) in enumerate(ids):
            want = expected[j].copy()
            want[:, ~data.active[t]] = 0
            rows.append(bool(np.array_equal(ac[j][:, :DIMS], want) and not ac[j][:, DIMS:].any()))
        return {'passed': all(rows), 'rows': rows, 'tasks_in_batch': tasks_in_batch,
                'informative_dims': [DIM_NAMES[d] for d in informative], 'patterns': patterns}
    finally:
        data.active.clear()
        data.active.update(saved)


def lighting_batch_check(data, ids, clean, draw, tolerance=0.02):
    """Lighting augmentation on the real images of one batch. clean = data.batch(ids) (no augmentation). The augmented
    batch(ids, lighting=draw) must equal the clean one in everything but the images of applied rows (state, tokens,
    masks, image masks, actions identical; unapplied rows byte-identical), the clean images must equal the raw uint8
    frames, and on applied rows the per-camera, per-channel ratio sum(augmented) / sum(clean) over unclipped pixels
    (clean value 8..120 and clean x that channel's gain <= 254, since the luminance-normalised gains reach 2.64 per
    channel) must equal that row's gain within `tolerance` (rounding), the same gain for all three cameras."""
    ob_c, ac_c = clean
    ob_a, ac_a = data.batch(ids, lighting=draw)

    def u8(ob):     # M.Observation.from_dict mapped uint8 x to x / 255 * 2 - 1 in float32: inverted exactly by rint
        return np.stack([np.rint((np.asarray(ob.images[k], np.float64) + 1) / 2 * 255) for k in M.IMAGE_KEYS], axis=1)

    raw = np.stack([data.items[t, e]['images'][i] for t, e, i in ids]).astype(np.float64)
    img_c, img_a = u8(ob_c), u8(ob_a)
    rest_equal = bool(np.array_equal(ac_c, ac_a) and np.array_equal(ob_c.state, ob_a.state)
                      and np.array_equal(ob_c.tokenized_prompt, ob_a.tokenized_prompt)
                      and np.array_equal(ob_c.tokenized_prompt_mask, ob_a.tokenized_prompt_mask)
                      and all(np.array_equal(ob_c.image_masks[k], ob_a.image_masks[k]) for k in M.IMAGE_KEYS))
    rows = []
    for j in range(len(ids)):
        if not draw['applied'][j]:
            rows.append({'slot': j, 'applied': False, 'ok': bool(np.array_equal(img_c[j], img_a[j]))})
            continue
        errors = []
        for cam in range(img_c.shape[1]):
            for ch in range(3):
                x, y = img_c[j, cam, ..., ch], img_a[j, cam, ..., ch]
                sel = (x >= 8) & (x <= 120) & (x * draw['gains'][j, ch] <= 254.0)
                if sel.sum() >= 1000:
                    errors.append(abs(y[sel].sum() / x[sel].sum() / draw['gains'][j, ch] - 1))
        rows.append({'slot': j, 'applied': True, 'brightness': float(draw['brightness'][j]),
                     'kelvin': float(draw['kelvin'][j]), 'gains_rgb': [float(g) for g in draw['gains'][j]],
                     'measured_channels': len(errors), 'max_rel_err': max(errors) if errors else None,
                     'changed': not np.array_equal(img_c[j], img_a[j]),
                     'ok': bool(errors and max(errors) <= tolerance and not np.array_equal(img_c[j], img_a[j]))})
    out = {'rows': rows, 'non_image_fields_identical': rest_equal, 'clean_images_equal_raw_frames': bool(np.array_equal(img_c, raw)),
           'applied_rows': int(np.sum(draw['applied'])), 'tolerance': tolerance}
    out['ok'] = bool(rest_equal and out['clean_images_equal_raw_frames'] and all(r['ok'] for r in rows))
    return out


def time_plan(args, data, stop_training_at, start_step=0):
    """How many steps fit before the deadline minus the reserve (startup, steps, subset validations with a best save
    each, v2: resumable checkpoints), and how long the end of the run (validation, final save, full validations,
    reload check) is estimated. v2: on --resume only the steps after start_step are planned (max_steps is absolute)."""
    subset_b, full_b = n_batches(data.eval_windows(args.eval_windows)), n_batches(data.eval_windows(args.final_windows))
    per_eval = subset_b * EST['eval_batch'] + EST['save']
    available = stop_training_at - time.time()
    resume_every = args.resume_every or 0

    def need(s):
        return (EST['startup'] + s * args.est_step_seconds + (s // args.eval_every) * per_eval
                + ((s // resume_every) * EST['resume_save'] if resume_every else 0))

    per_step = (args.est_step_seconds + per_eval / args.eval_every
                + (EST['resume_save'] / resume_every if resume_every else 0))
    fit = max(0, int((available - EST['startup']) / per_step))
    while need(fit + 1) <= available:
        fit += 1
    while fit > 0 and need(fit) > available:
        fit -= 1
    final_phase = (2 * subset_b + 2 * full_b) * EST['eval_batch'] + 2 * EST['save'] + EST['restore'] + EST['compile']
    return {'estimates_seconds': {**EST, 'step': args.est_step_seconds}, 'subset_eval_batches': subset_b,
            'full_eval_batches': full_b, 'seconds_available_for_training': available, 'start_step': start_step,
            'seconds_needed_for_requested_steps': need(args.steps - start_step), 'max_steps': start_step + fit,
            'final_phase_seconds': final_phase, 'reserve_seconds': 60 * args.reserve_minutes}


# ------------------------------------------------------------------------------- v2: gradient accumulation (K > 1)
def flow_draws(rng, batch_size, action_shape):
    """The random draws of openpi's Pi0.compute_loss(rng, ..., train=True) for a batch of `batch_size`, made exactly as
    it makes them: preprocess_rng, noise_rng, time_rng = split(rng, 3); the per-sample augmentation keys
    split(preprocess_rng, B) (preprocess_observation splits the SAME preprocess_rng for every camera, so all cameras
    of a sample share one key); noise = normal(noise_rng, [B, *action_shape]); time = beta(time_rng, 1.5, 1, [B]) *
    0.999 + 0.001."""
    preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
    aug_keys = jax.random.split(preprocess_rng, batch_size)
    noise = jax.random.normal(noise_rng, (batch_size, *action_shape))
    time_ = jax.random.beta(time_rng, 1.5, 1, (batch_size,)) * 0.999 + 0.001
    return aug_keys, noise, time_


def preprocess_with_keys(observation, aug_keys):
    """openpi model.preprocess_observation(rng, observation, train=True) with the per-sample keys given instead of
    split(rng, B) (same transforms, same order, same arithmetic; the 224x224 inputs need no resize, asserted)."""
    out_images = {}
    for key in M.IMAGE_KEYS:
        image = observation.images[key]
        assert image.shape[1:3] == M.IMAGE_RESOLUTION, f'{key}: {image.shape} (no resize path here)'
        image = image / 2.0 + 0.5
        transforms = []
        if 'wrist' not in key:
            height, width = image.shape[1:3]
            transforms += [augmax.RandomCrop(int(width * 0.95), int(height * 0.95)), augmax.Resize(width, height),
                           augmax.Rotate((-5, 5))]
        transforms += [augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)]
        image = jax.vmap(augmax.Chain(*transforms))(aug_keys, image)
        out_images[key] = image * 2.0 - 1.0
    out_masks = {key: jnp.asarray(observation.image_masks[key]) for key in out_images}
    return M.Observation(images=out_images, image_masks=out_masks, state=observation.state,
                         tokenized_prompt=observation.tokenized_prompt,
                         tokenized_prompt_mask=observation.tokenized_prompt_mask,
                         token_ar_mask=observation.token_ar_mask, token_loss_mask=observation.token_loss_mask)


def compute_loss_with_draws(model, observation, actions, aug_keys, noise, time_):
    """openpi Pi0.compute_loss(rng, observation, actions, train=True) with its random draws given (flow_draws, sliced
    to these samples): the body after the draws is openpi's, line for line. Returns the [B, horizon] loss."""
    from openpi.models.pi0 import make_attn_mask
    observation = preprocess_with_keys(observation, aug_keys)
    time_expanded = time_[..., None, None]
    x_t = time_expanded * noise + (1 - time_expanded) * actions
    u_t = noise - actions
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(observation, x_t, time_)
    input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
    attn_mask = make_attn_mask(input_mask, ar_mask)
    positions = jnp.cumsum(input_mask, axis=1) - 1
    (prefix_out, suffix_out), _ = model.PaliGemma.llm(
        [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond])
    v_t = model.action_out_proj(suffix_out[:, -model.action_horizon:])
    return jnp.mean(jnp.square(v_t - u_t), axis=-1)


def official_loss_and_grads(config, rng, state, batch):
    """The first half of openpi's train_step (verbatim): loss and gradients of the global batch, no update."""
    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    diff_state = nnx.DiffState(0, config.trainable_filter)
    return nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)


def accum_loss_and_grads(config, rng, state, batch):
    """batch = (observation, actions) with leading dims [K, B/K]: micro-batch k = rows [k*B/K, (k+1)*B/K) of the global
    batch. Draws for the global batch once (flow_draws with fold_in(rng, step), as train_step), slices them per
    micro-batch, runs the micro-batches one after another (lax.scan) and returns the mean of the K micro-batch mean
    losses and the mean of their gradients (w.r.t. the trainable parameters, as train_step's DiffState) = the global
    batch's mean loss and its gradient, up to float rounding."""
    observation, actions = batch
    k_micro, micro = actions.shape[:2]
    model = nnx.merge(state.model_def, state.params)
    model.train()
    graphdef, diff, rest = nnx.split(model, config.trainable_filter, ...)
    train_rng = jax.random.fold_in(rng, state.step)
    aug_keys, noise, time_ = flow_draws(train_rng, k_micro * micro, actions.shape[2:])
    xs = (observation, actions, aug_keys.reshape(k_micro, micro), noise.reshape(k_micro, micro, *actions.shape[2:]),
          time_.reshape(k_micro, micro))

    def micro_loss(diff_params, obs, act, keys, nz, tm):
        m = nnx.merge(graphdef, diff_params, rest)
        return jnp.mean(compute_loss_with_draws(m, obs, act, keys, nz, tm))

    grad_fn = jax.value_and_grad(micro_loss)

    def body(carry, x):
        loss_sum, grad_sum = carry
        loss, grads = grad_fn(diff, *x)
        return (loss_sum + loss, jax.tree.map(jnp.add, grad_sum, grads)), None

    zeros = jax.tree.map(jnp.zeros_like, diff)
    (loss_sum, grad_sum), _ = jax.lax.scan(body, (jnp.zeros((), jnp.float32), zeros), xs)
    return loss_sum / k_micro, jax.tree.map(lambda g: g / k_micro, grad_sum)


def apply_update(config, state, loss, grads):
    """The second half of openpi's train_step (verbatim): one optimizer update with these gradients, info dict."""
    model = nnx.merge(state.model_def, state.params)
    model.train()
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)
    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params))
    kernel_params = nnx.state(
        model,
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex('.*/(bias|scale|pos_embedding|input_embedding)')),
                lambda _, x: x.value.ndim > 1))
    info = {'loss': loss, 'grad_norm': optax.global_norm(grads), 'param_norm': optax.global_norm(kernel_params)}
    return new_state, info


def accum_train_step(config, rng, state, batch):
    """Gradient-accumulation train step: accum_loss_and_grads + apply_update (openpi's update, unchanged)."""
    loss, grads = accum_loss_and_grads(config, rng, state, batch)
    return apply_update(config, state, loss, grads)


def split_micro(tree, k_micro):
    """Host or device pytree with leading dim B -> leading dims [K, B/K] (consecutive rows per micro-batch)."""
    return jax.tree.map(lambda x: x.reshape(k_micro, x.shape[0] // k_micro, *x.shape[1:]), tree)


def make_train_batch(data, np_rng, lighting, batch_size):
    """The training loop's host batch, exactly as train_mt.py's loop makes it: windows = data.sample_windows(np_rng, B),
    then data.batch(windows, lighting=lighting.draw(B)) (the ONLY augmented call). Returns (windows, host batch)."""
    ids = data.sample_windows(np_rng, batch_size)
    return ids, data.batch(ids, lighting=lighting.draw(len(ids)))


# ---------------------------------------------------------------------------- v2: resumable train-state checkpoints
def state_leaf_paths(state):
    return [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_flatten_with_path(state)[0]]


def save_train_state(path, state):
    """Full TrainState (step, params, optimizer state; model_def/tx are static) as a flat dict of its leaves in
    tree order; the leaf paths, shapes and dtypes are returned for the host record (checked at restore)."""
    leaves = jax.tree_util.tree_flatten_with_path(state)[0]
    items = {f'leaf_{i:05d}': leaf for i, (_, leaf) in enumerate(leaves)}
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path, items)
    return [{'path': jax.tree_util.keystr(p), 'shape': list(np.shape(x)), 'dtype': str(x.dtype)} for p, x in leaves]


def restore_train_state(path, abstract_state, state_sharding, recorded_leaves):
    """Restore save_train_state()'s leaves straight onto the devices with the run's shardings (no base weights are
    loaded): abstract_state = init_train_state(..., resume=True)'s shape tree (static fields model_def/tx intact)."""
    flat, treedef = jax.tree_util.tree_flatten_with_path(abstract_state)
    shardings = jax.tree.leaves(state_sharding, is_leaf=lambda x: isinstance(x, jax.sharding.Sharding))
    assert len(shardings) == len(flat) == len(recorded_leaves), (len(shardings), len(flat), len(recorded_leaves))
    for (p, s), rec in zip(flat, recorded_leaves):
        assert rec['path'] == jax.tree_util.keystr(p) and rec['shape'] == list(s.shape) and rec['dtype'] == str(s.dtype), \
            f'resume checkpoint leaf {rec} != current {jax.tree_util.keystr(p)} {s.shape} {s.dtype}'
    target = {f'leaf_{i:05d}': jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=sh)
              for i, ((_, s), sh) in enumerate(zip(flat, shardings))}
    with ocp.PyTreeCheckpointer() as checkpointer:
        restored = checkpointer.restore(path, args=ocp.args.PyTreeRestore(
            item=target, restore_args=ocp.checkpoint_utils.construct_restore_args(target)))
    return jax.tree_util.tree_unflatten(treedef, [restored[f'leaf_{i:05d}'] for i in range(len(flat))])


def lighting_state(lighting):
    return {'p': lighting.p, 'seed': lighting.seed, 'rng': lighting.rng.bit_generator.state,
            'samples': lighting.samples, 'brightness': list(lighting.brightness), 'kelvin': list(lighting.kelvin)}


def set_lighting_state(lighting, saved):
    assert lighting.p == saved['p'] and lighting.seed == saved['seed'], 'lighting settings differ from the checkpoint'
    lighting.rng.bit_generator.state = saved['rng']
    lighting.samples, lighting.brightness, lighting.kelvin = saved['samples'], list(saved['brightness']), list(saved['kelvin'])


def committed_resume_steps(run):
    d = run / 'resume'
    return sorted(int(p.name) for p in d.iterdir() if p.name.isdigit() and (p / 'COMMITTED').exists()) if d.exists() else []


def truncate_jsonl(path, max_step):
    """Keep the rows with step <= max_step (rows after a resumable checkpoint are recomputed on --resume)."""
    if path.exists():
        rows = [x for x in path.read_text().splitlines() if x.strip()]
        keep = [x for x in rows if json.loads(x)['step'] <= max_step]
        path.write_text(''.join(x + '\n' for x in keep))
        return len(rows) - len(keep)
    return 0


IDENTITY_ARGS = ('name', 'steps', 'batch_size', 'phase_input', 'sampling', 'seed', 'peak_lr', 'warmup_steps', 'decay_lr',
                 'eval_every', 'eval_windows', 'final_windows', 'init_params', 'lighting_aug_prob', 'protocol', 'norms',
                 'resume_every', 'resume_keep', 'cpu_test_model', 'runs_root',
                 'offset_roots', 'aux_loss_module', 'aux_loss_weight',     # mix (M5)
                 'task_ids', 'init_cross_protocol')                        # t45


# ------------------------------------------------------------------------- mix (M3): auxiliary-loss hook (SF)
def load_aux_module(path):
    """The auxiliary-loss module (a .py file loaded by path); its make(trainer, args, data) builds the hook object."""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location('mix_aux_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ('make',):
        assert hasattr(module, name), f'{path}: aux module has no {name}()'
    return module


def aux_accum_train_step(config, aux, aux_tx, weight, rng, state, aux_state, batch):
    """accum_train_step with the aux hook: batch = (observation, actions, extra) with leading dims [K, B/K]. The draws
    are flow_draws of the global batch (as accum_loss_and_grads); per micro-batch aux.loss returns (action loss, aux
    loss) means; gradients of action + weight * aux w.r.t. the model's trainable parameters go through openpi's update
    (apply_update, unchanged), those w.r.t. the aux parameters through aux_tx. info['loss'] is the ACTION loss (the
    quantity train_mt_v2 logs); total and aux losses are added to info."""
    observation, actions, extra = batch
    aux_params, aux_opt = aux_state
    k_micro, micro = actions.shape[:2]
    model = nnx.merge(state.model_def, state.params)
    model.train()
    graphdef, diff, rest = nnx.split(model, config.trainable_filter, ...)
    train_rng = jax.random.fold_in(rng, state.step)
    aug_keys, noise, time_ = flow_draws(train_rng, k_micro * micro, actions.shape[2:])
    xs = (observation, actions, extra, aug_keys.reshape(k_micro, micro),
          noise.reshape(k_micro, micro, *actions.shape[2:]), time_.reshape(k_micro, micro))

    def micro_loss(diff_params, a_params, obs, act, ex, keys, nz, tm):
        m = nnx.merge(graphdef, diff_params, rest)
        action_loss, aux_loss = aux.loss(m, a_params, obs, act, keys, nz, tm, ex)
        return action_loss + weight * aux_loss, (action_loss, aux_loss)

    grad_fn = jax.value_and_grad(micro_loss, argnums=(0, 1), has_aux=True)

    def body(carry, x):
        sums, g_model, g_aux = carry
        (total, (la, lx)), (gm, ga) = grad_fn(diff, aux_params, *x)
        return (sums + jnp.stack([total, la, lx]), jax.tree.map(jnp.add, g_model, gm),
                jax.tree.map(jnp.add, g_aux, ga)), None

    init = (jnp.zeros((3,), jnp.float32), jax.tree.map(jnp.zeros_like, diff), jax.tree.map(jnp.zeros_like, aux_params))
    (sums, g_model, g_aux), _ = jax.lax.scan(body, init, xs)
    sums = sums / k_micro
    g_model = jax.tree.map(lambda g: g / k_micro, g_model)
    g_aux = jax.tree.map(lambda g: g / k_micro, g_aux)
    new_state, info = apply_update(config, state, sums[1], g_model)
    updates, new_aux_opt = aux_tx.update(g_aux, aux_opt, aux_params)
    new_aux_params = optax.apply_updates(aux_params, updates)
    info = {**info, 'total_loss': sums[0], 'aux_loss': sums[2], 'aux_grad_norm': optax.global_norm(g_aux)}
    return new_state, (new_aux_params, new_aux_opt), info


def save_pytree(path, tree):
    """Any pytree as a flat dict of its leaves (as save_train_state); leaf records returned."""
    leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path, {f'leaf_{i:05d}': np.asarray(jax.device_get(x)) for i, (_, x) in enumerate(leaves)})
    return [{'path': jax.tree_util.keystr(p), 'shape': list(np.shape(x)), 'dtype': str(x.dtype)} for p, x in leaves]


def restore_pytree(path, like):
    """save_pytree's leaves restored on the host into the structure of `like` (shapes/dtypes asserted)."""
    flat, treedef = jax.tree_util.tree_flatten(like)
    with ocp.PyTreeCheckpointer() as checkpointer:
        restored = checkpointer.restore(path)
    out = [np.asarray(restored[f'leaf_{i:05d}']) for i in range(len(flat))]
    assert all(a.shape == np.shape(b) and str(a.dtype) == str(b.dtype) for a, b in zip(out, flat)), 'aux state shape'
    return jax.tree_util.tree_unflatten(treedef, out)


# ------------------------------------------------------------------------- t45 (T3): cross-protocol init helpers
def model_config_for(cpu_test):
    """The two model configurations of train_mt_v2 (CPU test: 'dummy' Gemma variants; real: gemma_2b + gemma_300m)."""
    variant = ('dummy', 'dummy') if cpu_test else ('gemma_2b', 'gemma_300m')
    return pi0_config.Pi0Config(
        pi05=True, action_horizon=HORIZON, action_dim=32, max_token_len=MAX_TOKENS,
        discrete_state_input=True, paligemma_variant=variant[0], action_expert_variant=variant[1])


def _flat_shapes(tree):
    """{'a/b/c': (shape, dtype)} of every array-like leaf (ShapeDtypeStruct, orbax ArrayMetadata, ndarray); a trailing
    'value' path element (nnx.State as saved by openpi) is dropped, as openpi's restore_params does."""
    leaves = jax.tree_util.tree_flatten_with_path(tree, is_leaf=lambda x: hasattr(x, 'shape') and hasattr(x, 'dtype'))[0]
    out = {}
    for path, x in leaves:
        keys = [str(getattr(k, 'key', getattr(k, 'name', getattr(k, 'idx', k)))) for k in path]
        if keys and keys[-1] == 'value':
            keys = keys[:-1]
        out['/'.join(keys)] = (tuple(int(d) for d in x.shape), str(np.dtype(x.dtype)))
    return out


def init_tree_check(model_config, params_path):
    """Checkpoint (orbax metadata of <run>/checkpoints/<step>/params, nothing loaded) vs the model's abstract
    parameters (jax.eval_shape of model_config.create; no memory): identical leaf paths and shapes are required;
    dtype differences are listed (openpi's loader casts loaded leaves to the model dtype)."""
    def abstract_params():
        return nnx.state(model_config.create(jax.random.key(0)))
    ref = _flat_shapes(jax.eval_shape(abstract_params).to_pure_dict())
    with ocp.PyTreeCheckpointer() as ckptr:
        meta = ckptr.metadata(Path(params_path).resolve())
        ck = _flat_shapes(meta['params'])
    only_model, only_ckpt = sorted(set(ref) - set(ck)), sorted(set(ck) - set(ref))
    shape_diff = sorted(k for k in set(ref) & set(ck) if ref[k][0] != ck[k][0])
    dtype_pairs = collections.Counter(f'{ck[k][1]}->{ref[k][1]}' for k in set(ref) & set(ck))
    return {'ok': not only_model and not only_ckpt and not shape_diff, 'model_leaves': len(ref),
            'checkpoint_leaves': len(ck), 'only_in_model': only_model[:10], 'only_in_checkpoint': only_ckpt[:10],
            'shape_mismatches': [(k, ref[k][0], ck[k][0]) for k in shape_diff[:10]],
            'model_params': int(sum(int(np.prod(s)) for s, _ in ref.values())),
            'dtype_checkpoint_to_model': dict(dtype_pairs), 'dtype_pairs': dict(dtype_pairs),
            'params_path': str(Path(params_path).resolve())}


# ------------------------------------------------------------------------------------------------------------ main
def main():
    global GPU_INFO
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--preflight', type=int, default=0, metavar='N',
                        help='N steps on one repeated batch containing every task, all checks, then delete the run dir')
    parser.add_argument('--smoke', action='store_true',
                        help='the real training path end to end with scripted selection, then delete the run dir')
    parser.add_argument('--deadline-utc', required=True, help='hard deadline (ISO with offset); the run is complete by then')
    parser.add_argument('--reserve-minutes', type=float, default=20,
                        help='training stops this long before the deadline to leave time for final validation and saves')
    parser.add_argument('--est-step-seconds', type=float, default=1.30,
                        help='time plan: seconds per training step (preflight measured 1.19 at batch 8)')
    parser.add_argument('--fit-steps-to-deadline', action='store_true',
                        help='shrink --steps (and the cosine decay) to what fits before the deadline instead of refusing')
    parser.add_argument('--protocol', default=str(MT / 'data_protocol_mt.json'))
    parser.add_argument('--norms', default=str(MT / 'norms_mt.npz'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--peak-lr', type=float, default=1e-5)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--eval-windows', type=int, default=4, help='fixed validation windows per episode during training')
    parser.add_argument('--final-windows', type=int, default=16, help='validation windows per episode at the end')
    parser.add_argument('--init-params', default=str(COMPARISON / 'pi05_base/params'))
    parser.add_argument('--lighting-aug-prob', type=float, default=0.5,
                        help='training only: per-sample probability of one global lighting change of all three cameras '
                             '(brightness log-uniform 0.25-2.0, colour temperature 3000-8500 K); 0 disables it')
    # ---- v2 options
    parser.add_argument('--phase-input', choices=PHASE_INPUTS, default='none',
                        help="'events': mt_phase gripper-event counters (commands before the frame) appended to the state")
    parser.add_argument('--sampling', choices=SAMPLINGS, default='sqrt',
                        help="task weights: 'sqrt' of train frames (train_mt.py) or 'proportional' to train windows")
    parser.add_argument('--grad-accum', type=int, default=1, metavar='K',
                        help='micro-batches per update (K > 1: global batch split in K consecutive micro-batches)')
    parser.add_argument('--decay-lr', type=float, default=None, help='cosine end learning rate (default peak / 10)')
    parser.add_argument('--resume', action='store_true', help='continue this run from its latest resumable checkpoint')
    parser.add_argument('--resume-every', type=int, default=5000, help='steps between resumable checkpoints (0 = none)')
    parser.add_argument('--resume-keep', type=int, default=2, help='resumable checkpoints kept')
    parser.add_argument('--stop-after-step', type=int, default=None,
                        help='TEST HOOK: exit (code 4) right after this step as if the process had died; run dir kept')
    parser.add_argument('--runs-root', default=str(MT / 'runs'), help=f'one of {[str(r) for r in RUNS_ROOTS]}')
    parser.add_argument('--report-dir', default=str(V2DIR / 'reports'))
    parser.add_argument('--cpu-test-model', choices=['none', 'dummy'], default='none',
                        help="CPU TEST ONLY: openpi 'dummy' Gemma variants, random init, JAX_PLATFORMS=cpu")
    parser.add_argument('--cpu-devices', type=int, default=1, help='CPU test only: number of host devices')
    # ---- mix options
    parser.add_argument('--offset-roots', nargs='*', default=[],
                        help='mix M1: prepare_offsets_mt.py roots (comparison_mt/prepared_offsets/k1 k2), TRAIN-only windows')
    parser.add_argument('--offset-verify', choices=['full', 'small'], default='full',
                        help='mix M1: sha256 of every offset array (full) or of state/actions only (small)')
    parser.add_argument('--allowed-gpus', default=None,
                        help='mix M2: comma list from 0-5 (default 0-4); read before the import-time GPU guard')
    parser.add_argument('--aux-loss-module', default=None, help='mix M3: auxiliary-loss hook module (.py); default off')
    parser.add_argument('--aux-loss-weight', type=float, default=0.0, help='mix M3: weight of the auxiliary loss')
    parser.add_argument('--dry-plan', action='store_true',
                        help='mix M4: data + checks + init-run checks + time plan, report, exit (CPU allowed)')
    # ---- t45 options
    parser.add_argument('--tasks', dest='task_ids', nargs='+', required=True,
                        help='t45 (T1): the official variant ids of this family (the protocol must contain exactly these); '
                             'shorthand t4 / t5 for the two families')
    parser.add_argument('--rate', type=int, choices=(10, 30), default=10,
                        help='t45 (T7): sample/label rate of the protocol (30 = prepare_t45_n30.py native 30 Hz data)')
    parser.add_argument('--init-cross-protocol', action='store_true',
                        help='t45 (T3): --init-params run may use another protocol/norms/phase input; tree check instead')
    args = parser.parse_args()
    global TASKS, mt_phase, MT_PHASE_PATH       # t45 (T1, T4)
    if len(args.task_ids) == 1 and args.task_ids[0] in FAMILY_TASKS:
        args.task_ids = list(FAMILY_TASKS[args.task_ids[0]])
    assert len(set(args.task_ids)) == len(args.task_ids), args.task_ids
    assert all(t in mt_prompt.OFFICIAL_VARIANTS for t in args.task_ids), args.task_ids
    TASKS = sorted(args.task_ids)
    args.task_ids = TASKS
    assert args.rate in PHASE_RATE[args.phase_input], f'--phase-input {args.phase_input} is not for --rate {args.rate}'  # T7
    assert args.phase_input != 'strokes', '--phase-input strokes: train_t45_torch.py only (T8)'
    if args.phase_input == 'events3':
        mt_phase, MT_PHASE_PATH = load_phase_module('events3')
        assert mt_phase.VERSION == 'mt_phase-3' and mt_phase.EVENT_CAP == 1800, mt_phase.VERSION
    if args.phase_input == 'events2':
        mt_phase, MT_PHASE_PATH = load_phase_module('events2')
        assert mt_phase.VERSION == 'mt_phase-2', mt_phase.VERSION
    args.offset_roots = [str(Path(r).resolve()) for r in args.offset_roots]    # mix: identity compares resolved paths
    if args.aux_loss_module:
        args.aux_loss_module = str(Path(args.aux_loss_module).resolve())
    assert args.allowed_gpus == _argv_allowed_gpus(sys.argv)
    assert not (args.aux_loss_module and (args.preflight or args.smoke)), '--aux-loss-module: no preflight/smoke path'
    assert args.aux_loss_module or args.aux_loss_weight == 0.0, '--aux-loss-weight without --aux-loss-module'
    assert not (args.dry_plan and (args.preflight or args.smoke or args.resume)), '--dry-plan is exclusive'
    assert 0.0 <= args.lighting_aug_prob <= 1.0, '--lighting-aug-prob must be in [0, 1]'
    if args.decay_lr is None:
        args.decay_lr = args.peak_lr / 10
    # SIGTERM (kill, systemd stop) becomes SystemExit, so `finally` runs: a preflight/smoke run still deletes its run
    # directory and writes its report. SIGHUP is left alone (a nohup-started real run must survive a closed terminal).
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    assert '/' not in args.name and args.name not in ('', '.', '..')
    assert not (args.preflight and args.smoke), '--preflight and --smoke are exclusive'
    assert not (args.resume and (args.preflight or args.smoke)), '--resume is for real (or CPU-test) runs'
    if args.preflight:
        args.steps = args.preflight
    assert args.steps and args.steps > 0, '--steps is required'
    assert args.grad_accum >= 1 and args.batch_size % args.grad_accum == 0, '--batch-size must split into K micro-batches'
    assert args.resume_every >= 0 and args.resume_keep >= 1
    if args.smoke:
        assert args.steps >= 3 * args.eval_every and args.steps % args.eval_every == 0, \
            'smoke needs >= 3 validations and one at the last step (e.g. --steps 3 --eval-every 1)'
    runs_root = Path(args.runs_root).resolve()
    assert runs_root in RUNS_ROOTS, f'--runs-root must be one of {RUNS_ROOTS}'
    assert not args.dry_plan or runs_root == V2DIR / 'test_runs', '--dry-plan runs go under test_runs'   # mix M4
    cpu_test = args.cpu_test_model != 'none'
    if cpu_test:
        # CPU test mode: never on a GPU, never a real run directory.
        assert os.environ.get('JAX_PLATFORMS') == 'cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') == '', \
            'CPU test mode needs JAX_PLATFORMS=cpu and CUDA_VISIBLE_DEVICES='
        assert runs_root == V2DIR / 'test_runs', 'CPU test runs go under evaluation/mt_v2_20261019/test_runs only'
        assert int(os.environ.get('MT2_CPU_DEVICES', '1')) == args.cpu_devices, 'set MT2_CPU_DEVICES=--cpu-devices'
        gpus = {'cpu_test': args.cpu_test_model, 'cpu_devices': args.cpu_devices}
    elif args.dry_plan and CPU_PLATFORM:      # mix M4: no model is built; CPU only, test run dir, deleted
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', '--dry-plan on CPU needs CUDA_VISIBLE_DEVICES='
        assert runs_root == V2DIR / 'test_runs', '--dry-plan runs go under test_runs'
        gpus = {'dry_plan_cpu': True}
    else:
        assert not CPU_PLATFORM and GPU_INFO, 'GPU runs: the import-time GPU guard must have run'
        assert args.stop_after_step is None or runs_root == V2DIR / 'test_runs' or args.name.startswith('test_'), \
            '--stop-after-step is a test hook (test runs only)'
        gpus = GPU_INFO
    GPU_INFO = gpus
    deadline = datetime.datetime.fromisoformat(args.deadline_utc)
    assert deadline.tzinfo is not None, '--deadline-utc needs an explicit offset'
    deadline = deadline.timestamp()
    stop_training_at = deadline - 60 * args.reserve_minutes
    assert time.time() < stop_training_at, 'Deadline (minus reserve) already passed'
    n_dev = jax.device_count()
    if cpu_test:
        assert jax.default_backend() == 'cpu' and n_dev == args.cpu_devices, (jax.default_backend(), n_dev)
        owner = {'cpu_test': True, 'devices': [str(d) for d in jax.devices()]}
    elif args.dry_plan and CPU_PLATFORM:      # mix M4
        assert jax.default_backend() == 'cpu', jax.default_backend()
        owner = {'dry_plan_cpu': True, 'devices': [str(d) for d in jax.devices()]}
    else:
        assert jax.default_backend() == 'gpu' and n_dev == len(gpus), f'{n_dev} JAX devices for GPUs {gpus}'
        owner = gpu_owner_check(gpus)
    assert args.batch_size % (args.grad_accum * n_dev) == 0, \
        f'global batch {args.batch_size} must split into {args.grad_accum} micro-batches x {n_dev} devices'
    assert EVAL_BATCH % n_dev == 0, f'evaluation batches of {EVAL_BATCH} must split over {n_dev} devices'
    start = time.monotonic()
    run = runs_root / args.name
    if args.resume:
        assert (run / 'config.json').exists(), f'--resume: {run} has no config.json'
    else:
        run.mkdir(parents=True, exist_ok=False)
    kind = 'preflight' if args.preflight else 'smoke' if args.smoke else 'dry_plan' if args.dry_plan else None  # mix M4
    report = {'name': args.name, 'kind': kind, 'started': now(), 'gpu': GPU_INFO, 'gpu_owner_check': owner,
              'devices': n_dev, 'grad_accum': args.grad_accum, 'global_batch': args.batch_size,
              'per_device_micro_batch': args.batch_size // (args.grad_accum * n_dev),
              'forced_env': FORCED_ENV, 'xla_flags': os.environ['XLA_FLAGS'],
              'write_guard_after_import': WRITE_GUARD_AFTER_IMPORT, 'passed': False}
    complete = None
    try:
        complete = _main(args, run, start, stop_training_at, deadline, report)
    except BaseException as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['traceback'] = traceback.format_exc()[-4000:]
        raise
    finally:
        if kind:
            report['finished'] = now()
            report['write_guard_end'] = write_guard_state()
            report['passed'] = bool(report.get('passed') and report['write_guard_end']['stub_write_prevented'])
            shutil.rmtree(run)
            report['run_dir_deleted'] = not run.exists()
            report_dir = Path(args.report_dir).resolve()
            assert V2DIR in report_dir.parents or report_dir == V2DIR, f'reports go under {V2DIR}'
            report_dir.mkdir(parents=True, exist_ok=True)
            path = report_dir / f'{kind}_report_{args.name}_{datetime.datetime.now(datetime.timezone.utc):%Y%m%dT%H%M%SZ}.json'
            write_json_new(path, report)
            print(f'{kind.upper()}_REPORT', path, 'passed' if report['passed'] else 'FAILED', flush=True)
        elif not args.resume and run.is_dir() and not any(run.iterdir()):
            run.rmdir()     # refused before anything was written (e.g. time plan): the name stays usable
    if kind and not report['passed']:
        raise SystemExit(1)
    if not kind and complete == 'stopped':
        raise SystemExit(4)
    if not kind and not complete['ok']:
        raise SystemExit(3)


def _main(args, run, start, stop_training_at, deadline, report):
    tok = tokenizer.PaligemmaTokenizer(max_len=MAX_TOKENS)
    assert sha256_file(TOKENIZER) == TOKENIZER_SHA, 'tokenizer differs from recipe A'
    cpu_test = args.cpu_test_model != 'none'
    resume_from = None
    if args.resume:
        saved_config = json.loads((run / 'config.json').read_text())
        diff = {k: (saved_config.get(k), getattr(args, k)) for k in IDENTITY_ARGS if saved_config.get(k) != getattr(args, k)}
        assert not diff, f'--resume: arguments differ from the run\'s config.json: {diff}'
        steps = committed_resume_steps(run)
        assert steps, f'--resume: no committed resumable checkpoint under {run / "resume"}'
        resume_from = steps[-1]
        assert resume_from < args.steps, f'--resume: checkpoint step {resume_from} >= --steps {args.steps}'
    data = MTData(args.protocol, args.norms, tok, phase_input=args.phase_input, sampling=args.sampling,
                  offset_roots=args.offset_roots, offset_verify=args.offset_verify)          # mix M1
    if data.test_only and not (args.preflight or args.smoke or cpu_test or args.dry_plan):    # t45: + dry plan (no model)
        raise SystemExit('test-only/partial protocol: only --preflight and --smoke runs are allowed on it')
    # mix (M1/M3/M5): offsets and aux hook recorded; on --resume they must be the ones the run started with
    mix_info = {'offsets': data.offsets,
                'offset_manifest_sha256': [r['manifest_sha256'] for r in (data.offsets or {}).get('roots', [])],
                'aux_loss_module': args.aux_loss_module, 'aux_loss_weight': args.aux_loss_weight,
                'aux_module_sha256': sha256_file(Path(args.aux_loss_module)) if args.aux_loss_module else None,
                'allowed_gpus': list(ALLOWED_GPUS),
                'train_windows_with_offsets': {t: len(data.ids['train'][t]) for t in data.tasks},
                'train_windows_0_3_phase': {t: sum(len(data.items[t, e]['state']) - 15 for e in data.split[t]['train'])
                                            for t in data.tasks}}
    if resume_from is not None:
        saved_mix = saved_config.get('mix', {})
        for k in ('offset_manifest_sha256', 'aux_module_sha256'):
            assert saved_mix.get(k) == mix_info[k], f'--resume: {k} differs from the run\'s config.json'
    report['mix'] = mix_info
    # t45 (T1): the protocol's tasks must be exactly --tasks (also for test-only protocols); no Task3-2 checks
    assert set(data.tasks) == set(TASKS), f'the protocol tasks {data.tasks} != --tasks {TASKS}'
    assert len(set(data.prompts.values())) == len(TASKS), 'task prompts must be distinct'
    assert T32 not in data.tasks, 'train_t45.py is for Task4/5 families'
    assert data.rate == args.rate, f'protocol rate_hz {data.rate} != --rate {args.rate}'     # t45 (T7)
    # Prompt rule (user decision 2026-10-15): there is deliberately NO assertion that Task3-2's prompt equals recipe A's
    # PROMPT any more (A trained on the dataset instruction); the difference is recorded instead.
    prompt_rule = {
        'decision': PROMPT_DECISION, 'module': str(MT_PROMPT_PATH), 'module_sha256': sha256_file(MT_PROMPT_PATH),
        'official_instruction_per_family': mt_prompt.OFFICIAL_INSTRUCTION, 'layer_suffix': mt_prompt.LAYER_SUFFIX,
        'official_variants': list(mt_prompt.OFFICIAL_VARIANTS), 'training_prompts': data.prompts,
        'dataset_instructions_record_only': data.dataset_instructions,
        'prompt_equals_official_instruction_plus_suffix': {
            t: data.prompts[t] == mt_prompt.official_instruction(t) + mt_prompt.layer_suffix(t) for t in data.tasks},
        'recipe_A_prompt': T32_PROMPT,
        'task3_2_prompt_equals_recipe_A_prompt': data.prompts.get(T32) == T32_PROMPT if T32 in data.prompts else None,
        'note': 'Task3-2 prompts now differ from recipe A (A used the dataset instruction as its prompt)',
        'protocol_prompt_field': 'data_protocol_mt.json tasks[<task>]["prompt"] is the dataset HDF5 instruction '
                                 '(prepare_mt.py field name, protocol written once), NOT the model prompt: never read '
                                 'prompts from the protocol; use mt_prompt.training_prompt / prompt_for or this '
                                 'config\'s "prompts"'}
    assert all(prompt_rule['prompt_equals_official_instruction_plus_suffix'].values()), prompt_rule
    print('PROMPT_RULE', json.dumps({t: [data.prompts[t], data.max_tokens[t]] for t in data.tasks}), flush=True)
    if args.preflight:
        assert args.batch_size >= len(data.tasks), 'the preflight batch must contain every task'
    checks = {'metric_norm_formula_reproduces_comparison_norms': metric_norm_formula_check(),
              'protocol_integrity': data.integrity}
    if data.phase_features:     # v2 events: recipe A's batch + the three counters (phase_parity)
        checks['phase_batch_parity_per_task'] = phase_parity(data, tok)
        assert all(v['ok'] for v in checks['phase_batch_parity_per_task'].values()), checks
        checks['phase_constants'] = mt_phase.constants()
    else:
        checks['recipe_a_batch_parity_per_task'] = recipe_a_parity(data, tok)
        assert all(checks['recipe_a_batch_parity_per_task'].values()), checks
    assert all(checks['metric_norm_formula_reproduces_comparison_norms'].values()), checks
    # t45 (T1): no Task3-2 here, so no task3_2_metric_norm_equals_comparison_norms check; the per-variant validation
    # split is recorded instead (44/6 per variant for the real protocols, no test split).
    checks['validation_split_per_task'] = {t: {'validation': list(data.split[t]['validation']),
                                               'train': len(data.split[t]['train']), 'test': len(data.split[t]['test'])}
                                           for t in data.tasks}
    if not data.test_only:
        for t in data.tasks:
            n_tr, n_va, n_te = (len(data.split[t][s]) for s in ('train', 'validation', 'test'))
            assert n_tr + n_va == 50 and n_te == 0 and abs(n_tr - 44) <= 1, f'{t}: split {n_tr}/{n_va}/{n_te} != 44/6/0'
            assert not set(data.split[t]['train']) & set(data.split[t]['validation']), t
    tasks_info = {t: {'prompt': data.prompts[t], 'dataset_instruction': data.dataset_instructions[t],
                      'weight': float(w), 'train_frames': data.train_frames[t],
                      'train_windows': len(data.ids['train'][t]), 'validation_episodes': len(data.split[t]['validation']),
                      'split_sizes': {s: len(v) for s, v in data.split[t].items()},
                      'active_dims': [DIM_NAMES[d] for d in np.flatnonzero(data.active[t])],
                      'max_tokens': data.max_tokens[t]} for t, w in zip(data.tasks, data.weights)}
    print('TASKS', json.dumps(tasks_info), flush=True)
    lighting_settings = LightingAug.settings(args.lighting_aug_prob, args.seed)
    report.update(protocol=str(data.protocol_path), protocol_sha256=data.protocol_sha, norms_sha256=data.norms_sha,
                  test_only=data.test_only, protocol_mode=data.protocol.get('mode'), tasks=tasks_info,
                  data_ready_max_tokens=max(data.max_tokens.values()), checks=checks, prompt_rule=prompt_rule,
                  lighting_augmentation_settings=lighting_settings)

    # Stage 2 (--init-params = a params checkpoint of a previous comparison_mt run): that run must agree on the phase
    # input, protocol and norms (the parameters are compared with the checkpoint after loading, below).
    init_path = Path(args.init_params).resolve()
    init_from_run = None
    if init_path != (COMPARISON / 'pi05_base/params').resolve():
        assert init_path.name == 'params' and init_path.parent.parent.name == 'checkpoints', \
            f'--init-params must be <run>/checkpoints/<step>/params or the pi0.5 base params: {init_path}'
        parent = init_path.parent.parent.parent
        assert parent.parent in RUNS_ROOTS and (parent / 'config.json').exists() and (parent / 'complete.json').exists(), \
            f'--init-params: {parent} is not a completed run of {RUNS_ROOTS}'
        pc, pd = json.loads((parent / 'config.json').read_text()), json.loads((parent / 'complete.json').read_text())
        init_from_run = {'run': str(parent), 'step': int(init_path.parent.name), 'complete_ok': pd.get('ok'),
                         'phase_input': pc.get('phase_input', 'none'), 'protocol_sha256': pc.get('protocol_sha256'),
                         'norms_sha256': pc.get('norms_sha256'), 'cpu_test_model': pc.get('cpu_test_model', 'none'),
                         'final_step': pd.get('steps'), 'best_step': pd.get('best_step')}
        assert pd.get('ok') is True, f'--init-params: {parent} did not complete ok'
        assert init_from_run['cpu_test_model'] == args.cpu_test_model, init_from_run
        if args.init_cross_protocol:
            # t45 (T3): another protocol / norms / phase input is the point (Task1-3 -> Task4/5). Recorded, not required
            # equal; the parameter tree is checked instead (INIT_TREE_CHECK before the model is built, INIT_PARAMS_CHECK
            # after loading). The source run's phase constants are recorded as they are.
            init_from_run.update(
                cross_protocol=True, source_tasks=pc.get('task_order'), source_phase_constants=pc.get('phase_constants'),
                protocol_equal=init_from_run['protocol_sha256'] == data.protocol_sha,
                norms_equal=init_from_run['norms_sha256'] == data.norms_sha,
                phase_input_equal=init_from_run['phase_input'] == args.phase_input,
                params_dir_bytes=sum(p.stat().st_size for p in init_path.rglob('*') if p.is_file()))
            print('INIT_CROSS_PROTOCOL', json.dumps(init_from_run), flush=True)
        else:
            assert init_from_run['phase_input'] == args.phase_input, f'--init-params run phase input {init_from_run}'
            assert init_from_run['protocol_sha256'] == data.protocol_sha and init_from_run['norms_sha256'] == data.norms_sha, \
                f'--init-params run protocol/norms differ: {init_from_run} (use --init-cross-protocol for another protocol)'
            if init_from_run['phase_input'] in ('events', 'events2', 'events3'):
                mt_phase.check_constants(pc['checks']['phase_constants'])
    else:
        assert not args.init_cross_protocol, '--init-cross-protocol needs --init-params <run>/checkpoints/<step>/params'
    report['init_from_run'] = init_from_run
    # t45 (T3): checkpoint tree == the model's abstract parameter tree (paths, shapes; dtypes recorded), before any model
    # memory is allocated. Runs for every cross-protocol init (also in --dry-plan, CPU).
    init_tree = None
    if init_from_run and args.init_cross_protocol and resume_from is None:
        init_tree = init_tree_check(model_config_for(cpu_test), init_path)
        print('INIT_TREE_CHECK', json.dumps({k: v for k, v in init_tree.items() if k != 'dtype_pairs'}), flush=True)
        assert init_tree['ok'], init_tree
    report['init_tree_check'] = init_tree

    # Time plan: the cosine decay must end within the run, so the step count is settled before the optimizer exists.
    plan = time_plan(args, data, stop_training_at, start_step=resume_from or 0)
    args.steps_requested = args.steps
    if not args.preflight:
        if plan['final_phase_seconds'] > plan['reserve_seconds']:
            raise SystemExit(f'--reserve-minutes {args.reserve_minutes} < estimated end-of-run time '
                             f'{plan["final_phase_seconds"] / 60:.1f} min')
        if args.steps > plan['max_steps']:
            if not args.fit_steps_to_deadline or args.resume:
                raise SystemExit(f'--steps {args.steps} needs ~{plan["seconds_needed_for_requested_steps"] / 3600:.2f} h '
                                 f'but {plan["seconds_available_for_training"] / 3600:.2f} h remain before deadline - '
                                 f'reserve: use --steps <= {plan["max_steps"]} or --fit-steps-to-deadline'
                                 + (' (not with --resume: the schedule is fixed)' if args.resume else ''))
            assert plan['max_steps'] > args.warmup_steps, f'only {plan["max_steps"]} steps fit before the deadline'
            args.steps = plan['max_steps']
            print('STEPS_FITTED_TO_DEADLINE', args.steps_requested, '->', args.steps, flush=True)
    plan['steps'] = args.steps
    report['time_plan'] = plan
    print('TIME_PLAN', json.dumps(plan), flush=True)
    if args.dry_plan:       # mix M4: everything above ran (data, checks, init-run checks, plan); no model is built
        report.update(dry_plan_args={k: getattr(args, k) for k in IDENTITY_ARGS + ('grad_accum', 'est_step_seconds',
                                                                                  'deadline_utc', 'offset_verify')},
                      passed=True)
        print('DRY_PLAN', json.dumps({'init_from_run': init_from_run, 'steps': args.steps,
                                      'train_windows_with_offsets': mix_info['train_windows_with_offsets'],
                                      'weights': dict(zip(data.tasks, map(float, data.weights)))}), flush=True)
        return 'dry_plan'

    model_config = model_config_for(cpu_test)       # t45: same two configurations as before, via a helper
    if cpu_test:    # CPU tests only: openpi's 'dummy' Gemma (SigLIP So400m unchanged), random init unless a run's params
        loader = (weight_loaders.CheckpointWeightLoader(args.init_params) if init_from_run
                  else weight_loaders.NoOpWeightLoader())
    else:
        loader = weight_loaders.CheckpointWeightLoader(args.init_params)
    assert model_config.get_freeze_filter() is nnx.Nothing
    schedule = optimizer.CosineDecaySchedule(
        warmup_steps=args.warmup_steps, peak_lr=args.peak_lr,
        decay_steps=max(args.steps, args.warmup_steps + 1), decay_lr=args.decay_lr)
    config = C.TrainConfig(
        name='tower_mt_full', exp_name=args.name, model=model_config,
        weight_loader=loader,
        lr_schedule=schedule, freeze_filter=nnx.Nothing, ema_decay=None,
        seed=args.seed, batch_size=args.batch_size, num_train_steps=args.steps,
        wandb_enabled=False, fsdp_devices=1)
    assert jax.config.jax_compilation_cache_dir is None, 'v2 runs without the persistent compilation cache (see top)'
    mesh = sharding.make_mesh(1)
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    ds_micro = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, sharding.DATA_AXIS))
    rng, init_rng = jax.random.split(jax.random.key(args.seed))
    host_resume = None
    if resume_from is not None:     # the full train state from the checkpoint; no base weights are loaded
        rdir = run / 'resume' / str(resume_from)
        host_resume = json.loads((rdir / 'host.json').read_text())
        assert host_resume['step'] == resume_from
        abstract, state_sharding = official_train.init_train_state(config, init_rng, mesh, resume=True)
        state = restore_train_state(rdir / 'train_state', abstract, state_sharding, host_resume['train_state_leaves'])
        assert int(state.step) == resume_from, (int(state.step), resume_from)
    else:
        state, state_sharding = official_train.init_train_state(config, init_rng, mesh, resume=False)
    jax.block_until_ready(state)
    total, trainable = count(state.params), count(state.params.filter(config.trainable_filter))
    assert total == trainable and (cpu_test or total > 3_000_000_000)
    model_seconds = time.monotonic() - start
    print('MODEL_READY', json.dumps({'params': total, 'seconds': model_seconds, 'resumed_from': resume_from}), flush=True)
    init_params_check = None
    if init_from_run and resume_from is None:      # stage 2: loaded parameters == the checkpoint, bit for bit
        ref_params = M.restore_params(init_path, restore_type=np.ndarray)
        mine = jax.tree_util.tree_flatten_with_path(state.params.to_pure_dict())[0]
        theirs = dict((jax.tree_util.keystr(p), x) for p, x in jax.tree_util.tree_flatten_with_path(ref_params)[0])
        mismatched = [jax.tree_util.keystr(p) for p, x in mine
                      if not np.array_equal(np.asarray(x), theirs.get(jax.tree_util.keystr(p)))]
        init_params_check = {'leaves': len(mine), 'checkpoint_leaves': len(theirs), 'mismatched': mismatched[:10],
                             'identical': not mismatched and len(mine) == len(theirs)}
        del ref_params, theirs
        print('INIT_PARAMS_CHECK', json.dumps(init_params_check), flush=True)
        assert init_params_check['identical'], init_params_check
    report['init_params_check'] = init_params_check

    # mix (M3): auxiliary-loss hook (default off: aux is None and nothing below changes train_mt_v2's path)
    aux = aux_tx = aux_state = None
    if args.aux_loss_module:
        aux = load_aux_module(args.aux_loss_module).make(sys.modules[__name__], args, data)
        aux_params = aux.init_params(jax.random.fold_in(init_rng, 0x415558))
        aux_tx = (aux.optimizer(schedule) if hasattr(aux, 'optimizer') else
                  optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule.create())))
        aux_state = (aux_params, aux_tx.init(aux_params))
        if resume_from is not None:
            aux_state = restore_pytree(run / 'resume' / str(resume_from) / 'aux_state', aux_state)
        aux_state = jax.device_put(aux_state, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec()))
        mix_info['aux'] = aux.describe()
        mix_info['aux_params'] = int(count(aux_state[0]))
        print('AUX_READY', json.dumps({'describe': mix_info['aux'], 'params': mix_info['aux_params'],
                                       'weight': args.aux_loss_weight}), flush=True)

    if resume_from is not None:     # recorded, config.json is left as written at the first start
        append_jsonl(run / 'resume_log.jsonl', {'resumed_utc': now(), 'from_step': resume_from, 'gpu': GPU_INFO,
                                                'devices': jax.device_count(), 'grad_accum': args.grad_accum,
                                                'deadline_utc': args.deadline_utc, 'time_plan': plan,
                                                'code_sha256': sha256_file(Path(__file__).resolve())})
    else:
        np.savez(run / 'pi_normalization.npz', **data.q)           # same keys as recipe A runs
        shutil.copyfile(data.norms_path, run / 'norms_mt.npz')     # adds active_<task>, action_mean_<task>
        np.savez(run / 'metric_norms.npz', **{f'{t}/{k}': v for t in data.tasks for k, v in data.metric_norm[t].items()})
    code = Path(__file__).resolve()
    config_json = {
        **vars(args), 'gpu': GPU_INFO, 'gpu_owner_check': report['gpu_owner_check'], 'native_config': repr(config),
        'params': total, 'frozen': 0, 'time_plan': plan,
        'devices': jax.device_count(), 'device_kinds': sorted({d.device_kind for d in jax.devices()}),
        'global_batch': args.batch_size, 'per_device_micro_batch': args.batch_size // (args.grad_accum * jax.device_count()),
        'train_step': ('openpi train_step (unchanged), batch sharded over the devices' if args.grad_accum == 1 else
                       f'accum_train_step: {args.grad_accum} micro-batches of {args.batch_size // args.grad_accum} '
                       '(lax.scan), draws of the global batch sliced per micro-batch, mean gradient, openpi update'),
        'learning_rate': {'peak': args.peak_lr, 'warmup_steps': args.warmup_steps, 'decay_lr': args.decay_lr,
                          'decay_steps': max(args.steps, args.warmup_steps + 1), 'schedule': 'openpi CosineDecaySchedule'},
        'init_from_run': init_from_run, 'init_params_check': init_params_check,
        'phase_input': args.phase_input, 'rate_hz': args.rate,     # t45 (T7)
        'phase_features': None if not data.phase_features else
            (f'{mt_phase.VERSION}.episode_features(actions): row i = [since_last_gripper_event/{mt_phase.EVENT_CAP}*2-1, '
             f'releases_left/{mt_phase.RELEASE_CAP["left"]}*2-1, releases_back/{mt_phase.RELEASE_CAP["back"]}*2-1] after '
             'the recorded commands 0..i-1 (strictly before frame i); appended after the 18 clipped normalised state '
             'values, tokenised with them; model state = [18, 3 features, 11 zeros]'),
        'phase_constants': mt_phase.constants() if data.phase_features else None,
        'phase_module_sha256': sha256_file(MT_PHASE_PATH),
        'resumable_checkpoints': {'every': args.resume_every, 'keep': args.resume_keep,
                                  'content': 'full train state (params, AdamW state, step) + host state (numpy '
                                             'sampler and lighting generator states, counters, best tracking)',
                                  'deleted_after_complete_run': True},
        'cpu_test_model': args.cpu_test_model,
        'prompts': data.prompts, 'prompt_rule': prompt_rule, 'dataset_instructions': data.dataset_instructions,
        'lighting_augmentation': lighting_settings,
        'tasks': tasks_info, 'task_order': data.tasks,
        'task_sampling': (f'task ~ {"sqrt(train frames)" if args.sampling == "sqrt" else "train windows (equal epochs per task)"}'
                          ' (weights above), then a uniform window within the task'),
        'protocol': str(data.protocol_path), 'protocol_sha256': data.protocol_sha, 'protocol_revision': data.protocol.get('revision'),
        'norms': str(data.norms_path), 'norms_sha256': data.norms_sha, 'sidecar_sha_files': data.sidecars,
        'test_only_protocol': data.test_only, 'prepared_root': str(data.root),
        'tokenizer_sha256': TOKENIZER_SHA, 'jax': jax.__version__, 'checks': checks,
        'mix': mix_info,      # mix (M5)
        'code_sha256': {'train_t45.py': sha256_file(code), 'mt_prompt.py': prompt_rule['module_sha256'],     # t45
                        'train_mt_v2_mix_v2.py (base, read only)': sha256_file(MT / 'train_mt_v2_mix_v2.py'),
                        'train_mt_v2.py (original, read only)': sha256_file(MT / 'train_mt_v2.py'),
                        'phase_module': {'path': str(MT_PHASE_PATH), 'sha256': sha256_file(MT_PHASE_PATH)},
                        'mt_phase.py': sha256_file(MT / 'mt_phase.py'),
                        **({'prepare_t45.py': sha256_file(T45_CODE / 'prepare_t45.py')}
                           if (T45_CODE / 'prepare_t45.py').exists() else {}),
                        'comparison_pi05.py': sha256_file(ROOT / 'comparison_pi05.py'),
                        'comparison_metrics.py': sha256_file(ROOT / 'comparison_metrics.py')},
        'init_tree_check': init_tree,      # t45 (T3)
        'env': {k: os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'XLA_FLAGS',
                                               'XLA_PYTHON_CLIENT_MEM_FRACTION', 'JAX_COMPILATION_CACHE_DIR',
                                               'OPENPI_DATA_HOME', 'TMPDIR']},
        'write_guard_after_import': WRITE_GUARD_AFTER_IMPORT, 'deviations_from_contract': DEVIATIONS,
        'cameras': dict(zip(M.IMAGE_KEYS, CAMERAS)), 'max_tokens': data.max_tokens,
        'normalization': 'pooled train-only q01/q99 (norms_mt.npz, re-derived and asserted equal); state clipped; '
                         'per sample, dims inactive in that sample\'s task set to 0 before 18->32 padding'
                         + ('; events: 3 counters appended after the clipped state (32 = 18 + 3 + 11 zeros)'
                            if data.phase_features else ''),
        'loss': 'Native flow matching, mean over 16 future steps and all 32 dimensions; native image augmentation; '
                f'training batches additionally get the lighting augmentation (p={args.lighting_aug_prob}) on the uint8 '
                'images before openpi preprocessing.',
        'evaluation': f'every {args.eval_every} steps: {args.eval_windows} fixed windows per validation episode; '
                      f'end: {args.final_windows} windows per episode for final and best; comparison_metrics.metrics '
                      'per task with that task\'s train statistics; predictions of inactive dims = action_mean_<task>; '
                      'batches of 8 per task, sampling key 100 + offset within the task (Task3-2 at 16 windows = '
                      'recipe A evaluate(): same windows, batches and keys)',
        'selection': 'lowest mean over tasks of per-task normalized_active_mse (subset windows); no test evaluation'
                     + ('; SMOKE RUN: scripted selection (every validation before the last improves, the last does not)'
                        if args.smoke else ''),
        'checkpoint_policy': f'params only: best and final, never more; refused when /nvme4 would keep < {DISK_FLOOR_GIB} GiB; '
                             'one checkpoint is reloaded and must reproduce its subset numbers exactly',
        'deadline_policy': f'steps (and cosine decay) fitted to the deadline up front; training stops at deadline - '
                           f'{args.reserve_minutes} min as a safety net; optional end-of-run evaluations that would '
                           'cross the deadline are skipped and recorded',
    }
    if resume_from is None:
        write_json(run / 'config.json', config_json)
    report['config'] = {k: config_json[k] for k in ('devices', 'global_batch', 'per_device_micro_batch', 'train_step',
                                                    'learning_rate', 'phase_input', 'phase_constants', 'task_sampling')}
    tb = TensorBoard(run / 'tensorboard')
    if resume_from is None:
        tb.scalars(0, {f'sampling_weight/{t}': w for t, w in zip(data.tasks, data.weights)})

    if aux is not None:             # mix M3: accumulation path with the aux hook (K >= 1), aux state replicated
        train_step = jax.jit(functools.partial(aux_accum_train_step, config, aux, aux_tx, args.aux_loss_weight),
                             in_shardings=(rep, state_sharding, rep, ds_micro), out_shardings=(state_sharding, rep, rep),
                             donate_argnums=(1, 2))
    elif args.grad_accum == 1:      # train_mt.py's path: openpi's train_step, the batch sharded over the devices
        train_step = jax.jit(functools.partial(official_train.train_step, config),
                             in_shardings=(rep, state_sharding, ds), out_shardings=(state_sharding, rep), donate_argnums=(1,))
    else:                           # K micro-batches [K, B/K, ...], each sharded over the devices
        train_step = jax.jit(functools.partial(accum_train_step, config),
                             in_shardings=(rep, state_sharding, ds_micro), out_shardings=(state_sharding, rep),
                             donate_argnums=(1,))

    def to_device(host_batch):
        """Host batch [B, ...] -> device batch for train_step ([K, B/K, ...] when accumulating)."""
        if args.grad_accum == 1 and aux is None:     # mix M3: the aux path always takes [K, B/K, ...]
            return jax.device_put(host_batch, ds)
        return jax.device_put(split_micro(host_batch, args.grad_accum), ds_micro)

    graphdef = state.model_def

    def make_sampler(graph):
        @jax.jit
        def sample(params, sample_rng, observation):
            model = nnx.merge(graph, params)
            model.eval()
            return model.sample_actions(sample_rng, observation, num_steps=10)
        return sample

    sample = make_sampler(graphdef)

    def evaluate(sampler, params, windows):
        """Per task: batches of EVAL_BATCH windows in that task's order, sampling key 100 + offset within the task
        (the noise depends only on the key and the batch shape), so Task3-2 at 16 windows per episode is exactly
        recipe A's evaluate() and no task's numbers depend on another task's validation size."""
        t0, batches = time.monotonic(), 0
        result = {'windows': len(windows), 'per_task': {}}
        for t in data.tasks:
            tw = [w for w in windows if w[0] == t]
            assert tw, f'{t}: no validation windows'
            predictions = []
            for offset in range(0, len(tw), EVAL_BATCH):
                subset = tw[offset:offset + EVAL_BATCH]
                padded = subset + [subset[-1]] * (EVAL_BATCH - len(subset))   # constant batch shape: no recompilation
                observation, _ = data.batch(padded)
                out = np.asarray(sampler(params, jax.random.key(100 + offset), jax.device_put(observation, ds)))
                predicted = out[:len(subset), :, :DIMS] * data.q['action_scale'] + data.q['action_center']
                predicted[:, :, ~data.active[t]] = data.action_mean[t][~data.active[t]]
                predictions.append(predicted)
                batches += 1
            predicted = np.concatenate(predictions)
            assert np.isfinite(predicted).all()
            actions = np.stack([data.items[t, e]['actions'][i:i + HORIZON] for _, e, i in tw])
            states = np.stack([data.items[t, e]['state'][i] for _, e, i in tw])
            r = metrics(predicted, actions, states, data.metric_norm[t])
            r['gripper_mae_mm'] = r['gripper_mae'] * 1000.0
            r['windows'] = len(tw)
            result['per_task'][t] = r
        for k in SUMMARY_KEYS:
            result['mean_' + k] = float(np.mean([result['per_task'][t][k] for t in data.tasks]))
        result['eval_batches'] = batches
        result['eval_seconds'] = time.monotonic() - t0
        return result

    def save_params(step, params):
        need = count(params) * 4 / 2**30          # float32 upper bound of the params-only checkpoint
        if free_gib() - need < DISK_FLOOR_GIB:
            print('CHECKPOINT_REFUSED_LOW_DISK', step, round(free_gib(), 1), flush=True)
            return False
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(run / 'checkpoints' / str(step) / 'params', {'params': params.to_pure_dict()})
        if aux is not None:     # mix M3: aux parameters beside, never inside, the params checkpoint
            save_pytree(run / 'checkpoints' / str(step) / 'aux_params', aux_state[0])
        return True

    def restore_params(step):
        model = model_config.load(M.restore_params(run / 'checkpoints' / str(step) / 'params'), remove_extra_params=False)
        model.eval()
        graph, params = nnx.split(model)
        jax.block_until_ready(params)
        assert count(params) == total
        return graph, params

    def memory():
        """Device 0's allocator statistics (as train_mt.py) plus the peak over all devices; {} where the platform has
        none (CPU test mode)."""
        stats = jax.devices()[0].memory_stats() or {}
        peaks = [(d.memory_stats() or {}).get('peak_bytes_in_use', 0) for d in jax.devices()]
        return {**stats, 'peak_bytes_in_use_max_over_devices': max(peaks)} if stats else {}

    if args.preflight:
        return preflight(args, run, data, tok, state, rng, train_step, ds, mesh, schedule, graphdef, sample, evaluate,
                         save_params, restore_params, make_sampler, memory, tb, start, model_seconds, report,
                         config=config, to_device=to_device, state_sharding=state_sharding, init_rng=init_rng, rep=rep)

    np_rng = np.random.default_rng(args.seed)
    lighting = LightingAug(args.lighting_aug_prob, args.seed)       # own stream: np_rng's windows are unchanged
    eval_windows = data.eval_windows(args.eval_windows)
    task_counts = {t: 0 for t in data.tasks}
    best, best_step, best_row, last_row, losses, stopped_early = float('inf'), None, None, None, [], False
    rotations, eval_batch_seconds = 0, []
    loss = last_grad = float('nan')
    step, last_eval_step, t_mark, step_mark = 0, None, time.monotonic(), 0
    train_sets = {t: set(data.ids['train'][t]) for t in data.tasks} if args.smoke else None
    smoke_sampled_ok = True
    elapsed_before = 0.0            # seconds of earlier processes of this run (resume)
    resume_saves, resume_refused = [], []

    def pinned_params_steps():
        """Params checkpoint steps referenced by a kept resumable checkpoint (its best_step must survive a resume)."""
        out = set()
        for s in committed_resume_steps(run):
            h = json.loads((run / 'resume' / str(s) / 'host.json').read_text())
            if h['best_step'] is not None:
                out.add(h['best_step'])
        return out

    def gc_params(keep):
        """Delete params checkpoints that are neither in `keep` nor pinned by a kept resumable checkpoint."""
        if (run / 'checkpoints').exists():
            pinned = pinned_params_steps() | {s for s in keep if s is not None}
            for p in (run / 'checkpoints').iterdir():
                if p.name.isdigit() and int(p.name) not in pinned:
                    shutil.rmtree(p)

    if host_resume is not None:
        # Undo whatever the interrupted process did after the checkpoint, then continue with its exact host state.
        h = host_resume
        removed = {'progress_rows': truncate_jsonl(run / 'progress.jsonl', resume_from),
                   'metrics_rows': truncate_jsonl(run / 'metrics.jsonl', resume_from), 'params_dirs': [],
                   'resume_dirs': []}
        for p in (run / 'resume').iterdir():
            if not (p.name.isdigit() and (p / 'COMMITTED').exists() and int(p.name) <= resume_from):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
                removed['resume_dirs'].append(p.name)
        if (run / 'checkpoints').exists():
            for p in (run / 'checkpoints').iterdir():
                if p.name.isdigit() and int(p.name) > resume_from:
                    shutil.rmtree(p)
                    removed['params_dirs'].append(p.name)
        for f in ('final_metrics.json', 'best_full_metrics.json', 'complete.json'):
            if (run / f).exists():
                (run / f).unlink()
        np_rng.bit_generator.state = h['np_rng']
        set_lighting_state(lighting, h['lighting'])
        data.lighting_batches = h['lighting_batches']
        task_counts = h['task_counts']
        best = h['best'] if h['best'] is not None else float('inf')
        best_step, best_row, last_row = h['best_step'], h['best_row'], h['last_row']
        losses, rotations, eval_batch_seconds = h['losses'], h['rotations'], h['eval_batch_seconds']
        loss, last_grad = h['loss'], h['last_grad']
        step, last_eval_step, step_mark = h['step'], h['last_eval_step'], h['step']
        elapsed_before = h['elapsed_seconds']
        resume_saves = h['resume_saves']
        assert best_step is None or (run / 'checkpoints' / str(best_step) / 'params').exists(), \
            f'best params checkpoint {best_step} of the resumable checkpoint is missing'
        if best_row is not None:
            write_json(run / 'best_metrics.json', best_row)
        elif (run / 'best_metrics.json').exists():
            (run / 'best_metrics.json').unlink()
        report['resume'] = {'from_step': resume_from, 'removed': removed}
        print('RESUMED', json.dumps(report['resume']), flush=True)

    def elapsed():
        return elapsed_before + time.monotonic() - start

    def validation(step):
        nonlocal best, best_step, best_row, last_row, losses, rotations
        result = evaluate(sample, state.params, eval_windows)
        eval_batch_seconds.append(result['eval_seconds'] / result['eval_batches'])
        row = {'step': step, 'train_loss': float(np.mean(losses)) if losses else None, 'grad_norm': last_grad,
               'learning_rate': float(schedule.create()(step - 1)), **result,
               'elapsed_seconds': elapsed(), 'device_memory': memory()}
        append_jsonl(run / 'metrics.jsonl', row)
        print('VALIDATION', json.dumps({k: v for k, v in row.items() if k != 'device_memory'}), flush=True)
        tb.scalars(step, {**flat(result, 'val'),
                          'system/peak_gpu_gib': row['device_memory'].get('peak_bytes_in_use_max_over_devices', 0) / 2**30})
        losses = []
        score = result['mean_normalized_active_mse']
        if args.smoke:      # scripted selection, smoke only: every earlier validation improves, the last one does not
            score = float('inf') if step >= args.steps else -float(step)
        if score < best and save_params(step, state.params):
            old = best_step
            best, best_step, best_row = score, step, row
            if old is not None:     # v2: kept while a kept resumable checkpoint still refers to it
                gc_params({best_step})
                rotations += 1
            write_json(run / 'best_metrics.json', row)
        last_row = row
        return row

    def save_resume(step):
        """Resumable checkpoint after `step` (train state + host state), then keep the last --resume-keep."""
        need = 3 * count(state.params) * 4 / 2**30          # params + two AdamW moments, float32
        if free_gib() - need < RESUME_DISK_FLOOR_GIB:      # t45 (T6): project floor 150 GiB for resume checkpoints
            resume_refused.append(step)
            print('RESUME_CHECKPOINT_REFUSED_LOW_DISK', step, round(free_gib(), 1), flush=True)
            return
        t0 = time.monotonic()
        d = run / 'resume' / str(step)
        d.mkdir(parents=True, exist_ok=False)
        leaves = save_train_state(d / 'train_state', state)
        if aux is not None:     # mix M3: aux parameters + optimizer state
            save_pytree(d / 'aux_state', aux_state)
        host = {'step': step, 'np_rng': np_rng.bit_generator.state, 'lighting': lighting_state(lighting),
                'lighting_batches': data.lighting_batches, 'task_counts': task_counts,
                'best': best if np.isfinite(best) else None, 'best_step': best_step, 'best_row': best_row,
                'last_row': last_row, 'losses': losses, 'rotations': rotations,
                'eval_batch_seconds': eval_batch_seconds, 'loss': loss, 'last_grad': last_grad,
                'last_eval_step': last_eval_step, 'elapsed_seconds': elapsed(),
                'resume_saves': resume_saves + [step], 'train_state_leaves': leaves, 'saved_utc': now()}
        write_json(d / 'host.json', host)
        (d / 'COMMITTED').write_text(now())
        resume_saves.append(step)
        for s in committed_resume_steps(run)[:-args.resume_keep]:
            shutil.rmtree(run / 'resume' / str(s))
        gc_params({best_step})
        print('RESUME_CHECKPOINT', json.dumps({'step': step, 'seconds': time.monotonic() - t0,
                                               'kept': committed_resume_steps(run)}), flush=True)

    while step < args.steps:
        if time.time() >= stop_training_at:
            stopped_early = True
            print('DEADLINE_REACHED', step, flush=True)
            break
        step += 1
        ids, host_batch = make_train_batch(data, np_rng, lighting, args.batch_size)      # the ONLY augmented call
        for t, _, _ in ids:
            task_counts[t] += 1
        if train_sets is not None:
            smoke_sampled_ok &= all(w in train_sets[w[0]] for w in ids)
        if aux is not None:     # mix M3: per-window extra inputs of the hook (e.g. cached VGGT features + mask)
            host_batch = (*host_batch, aux.batch_extra(ids))
        batch = to_device(host_batch)
        with sharding.set_mesh(mesh):
            if aux is None:
                state, info = train_step(rng, state, batch)
            else:
                state, aux_state, info = train_step(rng, state, aux_state, batch)
        loss, last_grad = float(info['loss']), float(info['grad_norm'])
        assert np.isfinite(loss) and np.isfinite(last_grad), f'non-finite loss/grad at step {step}'
        losses.append(loss)
        if step <= 2 or step % 50 == 0:
            seconds_per_step = (time.monotonic() - t_mark) / max(step - step_mark, 1)
            t_mark, step_mark = time.monotonic(), step
            progress = {'step': step, 'train_loss': loss, 'grad_norm': last_grad,
                        'learning_rate': float(schedule.create()(step - 1)), 'seconds_per_step': seconds_per_step,
                        'elapsed_seconds': elapsed(), 'task_counts': dict(task_counts),
                        'lighting_aug': lighting.summary()}
            if aux is not None:     # mix M3
                progress.update(aux_loss=float(info['aux_loss']), total_loss=float(info['total_loss']),
                                aux_grad_norm=float(info['aux_grad_norm']))
                tb.scalars(step, {'train/aux_loss': progress['aux_loss'], 'train/total_loss': progress['total_loss']})
            append_jsonl(run / 'progress.jsonl', progress)
            print('TRAIN', json.dumps(progress), flush=True)
            tb.scalars(step, {'train/loss': loss, 'train/grad_norm': last_grad,
                              'train/learning_rate': progress['learning_rate'], 'train/seconds_per_step': seconds_per_step,
                              **{f'sampling_fraction/{t}': c / (step * args.batch_size) for t, c in task_counts.items()},
                              **lighting_tb(progress['lighting_aug'])})
        if step % args.eval_every == 0 or step == args.steps:
            validation(step)
            last_eval_step = step
        if args.resume_every and step % args.resume_every == 0 and step < args.steps:
            save_resume(step)
        if args.stop_after_step is not None and step >= args.stop_after_step and step < args.steps:
            print('STOPPED_AFTER_STEP (test hook)', step, flush=True)
            return 'stopped'
    if stopped_early:
        print('WARNING_SCHEDULE_NOT_FINISHED', json.dumps({'step': step, 'planned': args.steps,
                                                           'learning_rate': float(schedule.create()(max(step - 1, 0)))}),
              flush=True)
    if step and last_eval_step != step:      # stopped by the deadline between evaluations
        validation(step)

    # End of run. Validation at the last step and the final save always run; the evaluations after them are skipped
    # (and recorded) when their estimate would cross the hard deadline.
    skipped = []

    def batch_seconds():      # measured per-batch evaluation time (the first measurement includes compilation)
        return max(eval_batch_seconds[1:] or eval_batch_seconds or [EST['eval_batch']])

    def fits(stage, seconds):
        left = deadline - time.time()
        if seconds <= left:
            return True
        skipped.append({'stage': stage, 'estimated_seconds': round(seconds, 1), 'seconds_left': round(left, 1)})
        print('SKIPPED_FOR_DEADLINE', json.dumps(skipped[-1]), flush=True)
        return False

    # Final parameters are kept as well: the lowest validation loss is not assumed to be the best closed-loop policy.
    final_saved = step == best_step or save_params(step, state.params)
    full_windows = data.eval_windows(args.final_windows)
    full_b, subset_b = n_batches(full_windows), n_batches(eval_windows)
    final = {'step': step, 'full_validation': None, 'checkpoint_saved': bool(final_saved)}
    if fits('final_full_validation', 1.5 * full_b * batch_seconds() + 30):
        final['full_validation'] = evaluate(sample, state.params, full_windows)
        tb.scalars(step, flat(final['full_validation'], 'final_full'))
    final['elapsed_seconds'] = elapsed()
    write_json(run / 'final_metrics.json', final)

    # Reload check on every run: the best checkpoint (or the final one if no best was saved) must reproduce the subset
    # numbers recorded when it was saved, exactly.
    best_full, restore_check = None, None
    target, reference = (best_step, best_row) if best_step is not None else (step, last_row) if final_saved else (None, None)
    if target is not None and reference is not None and fits(
            'restore_check', EST['restore'] + EST['compile'] + 1.5 * subset_b * batch_seconds() + 30):
        graph, params = restore_params(target)
        sampler = make_sampler(graph)
        recheck = evaluate(sampler, params, eval_windows)
        diff = max(abs(recheck['per_task'][t][k] - reference['per_task'][t][k]) for t in data.tasks for k in SUMMARY_KEYS)
        restore_check = {'step': target, 'max_abs_diff': diff, 'identical': diff == 0.0}
        print('RESTORE_CHECK', json.dumps(restore_check), flush=True)
        if best_step is not None and best_step != step and fits('best_full_validation', 1.5 * full_b * batch_seconds() + 30):
            best_full = {'step': best_step, 'full_validation': evaluate(sampler, params, full_windows),
                         'restore_check': restore_check, 'restore_check_max_abs_diff': diff}
            write_json(run / 'best_full_metrics.json', best_full)
        del params, sampler
    final_full = final['full_validation']
    if best_full is not None:
        best_full_mse = best_full['full_validation']['mean_normalized_active_mse']
    elif best_step is not None and best_step == step and final_full is not None:
        best_full_mse = final_full['mean_normalized_active_mse']       # the final parameters are the best ones
    else:
        best_full_mse = None
    ok = bool(final_saved and restore_check is not None and restore_check['identical'] and not skipped
              and final_full is not None and (best_step in (None, step) or best_full is not None))
    # v2: a complete run keeps best and final only (the resumable checkpoints and anything they pinned go).
    resume_deleted = False
    if ok and (run / 'resume').exists():
        shutil.rmtree(run / 'resume')
        resume_deleted = True
    if ok:
        gc_params({best_step, step if final_saved else None})
    complete = {
        'ok': ok, 'steps': step, 'planned_steps': args.steps, 'steps_requested': args.steps_requested,
        'schedule_completed': step == args.steps, 'stopped_early': stopped_early,
        'learning_rate_last_step': float(schedule.create()(step - 1)) if step else None,
        'task_counts': task_counts, 'best_step': best_step,
        'best_subset_mean_normalized_active_mse': best_row['mean_normalized_active_mse'] if best_row else None,
        'final_checkpoint_saved': bool(final_saved),
        'final_full_mean_normalized_active_mse': final_full['mean_normalized_active_mse'] if final_full else None,
        'best_full_mean_normalized_active_mse': best_full_mse,
        'restore_check': restore_check, 'skipped_for_deadline': skipped, 'best_rotations': rotations,
        'checkpoints': sorted(p.name for p in (run / 'checkpoints').iterdir()) if (run / 'checkpoints').exists() else [],
        'write_guard_end': write_guard_state(),
        'seconds': elapsed(), 'seconds_this_process': time.monotonic() - start,
        'finished_utc': now(), 'deadline_utc': args.deadline_utc,
        'memory': memory(), 'final_loss': loss, 'final_grad_norm': last_grad,
        'lighting_aug': lighting.summary(), 'lighting_augmented_batches': data.lighting_batches,
        'resumed_from': resume_from, 'resume_saves': resume_saves, 'resume_refused_low_disk': resume_refused,
        'resume_checkpoints_deleted': resume_deleted, 'devices': jax.device_count(), 'grad_accum': args.grad_accum}
    write_json(run / 'complete.json', complete)
    print('PI05_MT_COMPLETE' if ok else 'PI05_MT_INCOMPLETE', args.name, flush=True)
    if args.smoke:
        report.update(smoke_checks(args, run, complete, tb, smoke_sampled_ok))
    return complete


def smoke_checks(args, run, complete, tb, sampled_ok):
    """What a smoke run must have produced (checked before its run directory is deleted)."""
    n_val = args.steps // args.eval_every
    files = ['config.json', 'progress.jsonl', 'metrics.jsonl', 'best_metrics.json', 'final_metrics.json',
             'best_full_metrics.json', 'complete.json', 'pi_normalization.npz', 'norms_mt.npz', 'metric_norms.npz']
    metric_rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
    best_full = json.loads((run / 'best_full_metrics.json').read_text()) if (run / 'best_full_metrics.json').exists() else {}
    final = json.loads((run / 'final_metrics.json').read_text())
    numbers = [r['mean_' + k] for r in metric_rows for k in SUMMARY_KEYS]
    numbers += [x['full_validation']['mean_' + k] for x in (final, best_full) if x.get('full_validation') for k in SUMMARY_KEYS]
    progress_rows = [json.loads(x) for x in (run / 'progress.jsonl').read_text().splitlines()]
    light = complete['lighting_aug']
    b_lo, b_hi = LIGHTING['brightness_range']
    k_lo, k_hi = LIGHTING['kelvin_range']
    lighting_check = {
        'summary': light,
        # one augmented host batch per training step: every evaluation batch (many per validation) was built clean
        'augmented_batches': complete['lighting_augmented_batches'], 'augmented_batches_expected': args.steps,
        'samples_expected': args.steps * args.batch_size,
        'ranges_inside_settings': light['applied'] == 0 or bool(
            b_lo <= light['brightness_min'] <= light['brightness_max'] <= b_hi
            and k_lo <= light['kelvin_min'] <= light['kelvin_max'] <= k_hi),
        'progress_rows_with_summary': sum('lighting_aug' in r for r in progress_rows), 'progress_rows': len(progress_rows),
        'tensorboard_tags': sorted({tag for _, tag, _ in tb.written if tag.startswith('lighting_aug/')})}
    lighting_ok = bool(lighting_check['augmented_batches'] == args.steps and light['samples'] == args.steps * args.batch_size
                       and lighting_check['ranges_inside_settings'] and lighting_check['progress_rows']
                       and lighting_check['progress_rows_with_summary'] == lighting_check['progress_rows']
                       and 'lighting_aug/fraction_applied' in lighting_check['tensorboard_tags'])
    checks = {
        'lighting_aug': lighting_check, 'lighting_aug_ok': lighting_ok,
        'files_present': {f: (run / f).is_file() for f in files},
        'validations': len(metric_rows), 'validations_expected': n_val,
        'checkpoints': complete['checkpoints'],
        'checkpoints_expected': [str(args.steps - args.eval_every), str(args.steps)],
        'best_rotations': complete['best_rotations'], 'best_rotations_expected': n_val - 2,
        'sampled_windows_are_train_windows_of_their_task': bool(sampled_ok),
        'sampled_total': sum(complete['task_counts'].values()), 'sampled_expected': args.steps * args.batch_size,
        'metrics_finite': bool(np.all(np.isfinite(numbers))),
        'tensorboard_readback': tensorboard_readback(tb),
        'run_dir_listing': {str(p.relative_to(run)): p.stat().st_size for p in sorted(run.rglob('*'))
                            if p.is_file() and 'checkpoints' not in p.relative_to(run).parts},
        'complete': complete,
    }
    passed = bool(all(checks['files_present'].values()) and checks['validations'] == n_val
                  and checks['checkpoints'] == checks['checkpoints_expected']
                  and checks['best_rotations'] == n_val - 2 >= 1 and sampled_ok
                  and checks['sampled_total'] == checks['sampled_expected'] and checks['metrics_finite']
                  and checks['tensorboard_readback']['ok'] and complete['ok'] and complete['schedule_completed']
                  and (complete['restore_check'] or {}).get('identical') is True and lighting_ok)
    print('SMOKE', json.dumps({k: v for k, v in checks.items() if k not in ('complete', 'run_dir_listing')}), flush=True)
    return {'smoke_checks': checks, 'passed': passed}


def preflight(args, run, data, tok, state, rng, train_step, ds, mesh, schedule, graphdef, sample, evaluate,
              save_params, restore_params, make_sampler, memory, tb, start, model_seconds, report,
              config=None, to_device=None, state_sharding=None, init_rng=None, rep=None):
    """N steps on one repeated batch with every task; prompt/mask audit; params-only save + reload parity.
    v2 adds: the training steps go through the configured path (devices x K micro-batches); with K > 1 the
    accumulated loss/gradient is compared with openpi's single-step loss/gradient on the same concatenated batch
    (K x devices windows of the fixed batch, same rng; negative control with another rng); with several devices the
    data-parallel loss/gradient of N windows is compared with the same computation on device 0 alone; both
    comparisons run in bf16 (production, percent-level rounding) and with float32 compute (exactness); a resumable
    checkpoint of the trained state is written, restored onto the devices by the --resume code and compared leaf by
    leaf with a host copy (bitwise), and the restored parameters must reproduce the subset validation exactly."""
    np_rng = np.random.default_rng(args.seed)
    ids = []
    for j in range(args.batch_size):                    # stratified: every task present
        t = data.tasks[j % len(data.tasks)]
        ids.append(data.ids['train'][t][np_rng.integers(len(data.ids['train'][t]))])
    host_batch = data.batch(ids)
    rows = batch_table(data, tok, ids, *host_batch)
    print_table(rows)
    routing = mask_routing_test(data, ids)
    # The training sampler itself (data.sample_windows): task fractions vs weights, windows valid and uniform per task.
    draws = data.sample_windows(np.random.default_rng(0), 200_000)
    train_sets = {t: set(data.ids['train'][t]) for t in data.tasks}
    task_of = np.array([data.tasks.index(w[0]) for w in draws])
    episode_dev = 0.0
    for t in data.tasks:
        drawn = [w[1] for w in draws if w[0] == t]
        ep_windows = {e: len(data.items[t, e]['state']) - 15 for e in data.train_episodes[t]}   # mix: + offsets
        n_windows = sum(ep_windows.values())
        counts = {e: 0 for e in ep_windows}
        for e in drawn:
            counts[e] += 1
        episode_dev = max([episode_dev] + [abs(counts[e] / max(len(drawn), 1) - ep_windows[e] / n_windows)
                                           for e in ep_windows])
    sampler_check = {
        'sampling': data.sampling,
        'tasks': {t: {'weight': float(w), 'empirical': float(np.mean(task_of == k))}
                  for k, (t, w) in enumerate(zip(data.tasks, data.weights))},
        'all_draws_are_train_windows_of_their_task': all(w in train_sets[w[0]] for w in draws),
        'within_task_episode_fraction_max_abs_dev': episode_dev}
    sampler_ok = bool(sampler_check['all_draws_are_train_windows_of_their_task'] and episode_dev < 0.01
                      and all(abs(v['empirical'] - v['weight']) < 0.01 for v in sampler_check['tasks'].values()))
    # Lighting augmentation on the real images of this batch, forced on every row (own stream, seed + 1, so the
    # training draws below are the ones a real run with this seed makes).
    lighting_check = lighting_batch_check(data, ids, host_batch, LightingAug(1.0, args.seed + 1).draw(len(ids)))
    print('LIGHTING_BATCH_CHECK', json.dumps(lighting_check), flush=True)
    lighting = LightingAug(args.lighting_aug_prob, args.seed)
    batch = jax.device_put(host_batch, ds)      # clean: probe loss, never augmented

    @jax.jit
    def probe_loss(params, key, observation, actions):
        model = nnx.merge(graphdef, params)
        model.eval()
        return jnp.mean(model.compute_loss(key, observation, actions, train=False))

    def probe(params):   # deterministic: 4 fixed noise/time draws, no augmentation
        return float(np.mean([float(probe_loss(params, jax.random.key(7000 + k), *batch)) for k in range(4)]))

    def to_host(tree):
        """Gradient leaves on the host (float32), so at most one gradient set is on a device at a time."""
        return [np.asarray(x) for x in jax.device_get(jax.tree.leaves(tree))]

    def host_rel_diff(a, b):
        """(global-norm relative difference |a - b| / |b|, max abs difference), float64 accumulation."""
        num = sum(float(np.square(x.astype(np.float64) - y.astype(np.float64)).sum()) for x, y in zip(a, b))
        den = sum(float(np.square(y.astype(np.float64)).sum()) for y in b)
        return (num / den) ** 0.5, max(float(np.abs(x - y).max()) for x, y in zip(a, b))

    # v2: gradient accumulation == openpi's single step on the concatenated batch (initial parameters, clean batch).
    # The algorithm is exact (CPU float32 test: gradients 2e-7, moments 1.5e-8 relative). In bf16 on the GPU, any change
    # of batch shape changes the bf16 rounding through the 3.3B-parameter network: openpi's OWN data parallel vs one
    # device measured 4.1e-2 (gradient, global-norm relative) / 5.7e-4 (loss), accumulation 4.7e-2 / 4.9e-3, the
    # wrong-draw negative control 0.94 / 0.26 (GPU preflight 2026-10-19). (The gradient is linear in the flow residual
    # v - u, ~1/4 of |u| for the pretrained model, so bf16 rounding of v, relative to |v|, is ~4x larger relative to the
    # gradient than to the loss.) GPU_TOL is set from that level; the bf16 comparison catches gross errors (a wrong
    # pairing of draws and samples, a wrong reduction: O(1)). EXACTNESS on the real model is checked separately:
    #   float32: the same comparison with float32 compute (Pi0Config dtype 'float32' over the same float32 parameters,
    #     matmul precision 'highest', i.e. no TF32): the algorithms must agree to f32_grad_rel / f32_loss_rel;
    #   floor_batch_shape_doubled (reported): openpi's bf16 computation on the same windows with the batch shape doubled
    #     (each window twice, with its own draws twice), mathematically the same; measured 1.1e-2 / 1.2e-2 (gradient)
    #     on 2026-10-19, i.e. a shape change alone moves bf16 gradients by percent;
    #   floor_accum_path_one_micro_batch (reported): the accumulation code path with ONE micro-batch (the reference's
    #     shapes): 2.5e-8 on 2026-10-19, i.e. the accumulation code itself adds nothing.
    GPU_TOL = {'grad_rel': 0.1, 'loss_rel': 0.02, 'negative_control_min': 0.5, 'negative_control_ratio_min': 10.0,
               'f32_grad_rel': 1e-4, 'f32_loss_rel': 1e-5}

    def f32_state(st):
        """The same train state with a float32-compute model definition (openpi's parameters are float32 under both
        compute dtypes; only the module config differs), for the exactness checks."""
        model32 = nnx.eval_shape(dataclasses.replace(config.model, dtype='float32').create, jax.random.key(0))
        return dataclasses.replace(st, model_def=nnx.graphdef(model32))

    def f32_rel(loss_a, grads_a, loss_b, grads_b):
        g_rel, g_max = host_rel_diff(grads_a, grads_b)
        out = {'grad_rel_diff': g_rel, 'grad_max_abs_diff': g_max,
               'loss_rel_diff': abs(float(loss_a) - float(loss_b)) / abs(float(loss_b))}
        out['ok'] = bool(g_rel < GPU_TOL['f32_grad_rel'] and out['loss_rel_diff'] < GPU_TOL['f32_loss_rel'])
        return out

    def doubled(tree, n):
        """Host batch of the first n windows, each twice: rows j and n + j identical."""
        return jax.tree.map(lambda x: np.concatenate([x[:n], x[:n]]), tree)

    def doubled_loss_and_grads(rng_, state_, batch2):
        """official_loss_and_grads of the first half of batch2, computed on batch2 (= those n windows twice): the n
        draws are made as openpi's compute_loss makes them for n windows (flow_draws, fold_in(rng, step)) and tiled,
        so the mean loss and its gradient equal the n-window ones in exact arithmetic."""
        observation, actions = batch2
        n = actions.shape[0] // 2
        model = nnx.merge(state_.model_def, state_.params)
        model.train()
        graph, diff, rest = nnx.split(model, config.trainable_filter, ...)
        keys, noise, time_ = flow_draws(jax.random.fold_in(rng_, state_.step), n, actions.shape[1:])

        def two(x):
            return jnp.concatenate([x, x], axis=0)

        def loss(d):
            return jnp.mean(compute_loss_with_draws(nnx.merge(graph, d, rest), observation, actions,
                                                    two(keys), two(noise), two(time_)))
        return jax.value_and_grad(loss)(diff)

    accum_check = None
    if args.grad_accum > 1:
        n_eq = args.grad_accum * jax.device_count()          # one window per device per micro-batch
        eq_host = jax.tree.map(lambda x: x[:n_eq], host_batch)
        ds_micro = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(None, sharding.DATA_AXIS))
        accum_fn = jax.jit(functools.partial(accum_loss_and_grads, config), in_shardings=(rep, state_sharding, ds_micro))
        t0 = time.monotonic()
        with sharding.set_mesh(mesh):
            ref_loss, g = jax.jit(functools.partial(official_loss_and_grads, config),
                                  in_shardings=(rep, state_sharding, ds))(rng, state, jax.device_put(eq_host, ds))
            ref_tree, ref_grads = jax.tree.structure(g), to_host(g)
            del g
            acc_loss, g = accum_fn(rng, state, jax.device_put(split_micro(eq_host, args.grad_accum), ds_micro))
            same_tree = jax.tree.structure(g) == ref_tree
            acc_rel, max_abs = host_rel_diff(to_host(g), ref_grads)
            del g
            # negative control: the same accumulation with another rng (draws no longer those of the reference step)
            neg_loss, g = accum_fn(jax.random.fold_in(rng, 12345), state,
                                   jax.device_put(split_micro(eq_host, args.grad_accum), ds_micro))
            neg_rel, _ = host_rel_diff(to_host(g), ref_grads)
            del g
            # floor: the accumulation code path with ONE micro-batch of all n_eq windows (the reference's shapes)
            k1_loss, g = jax.jit(functools.partial(accum_loss_and_grads, config),
                                 in_shardings=(rep, state_sharding, ds_micro))(
                rng, state, jax.device_put(split_micro(eq_host, 1), ds_micro))
            k1_rel, _ = host_rel_diff(to_host(g), ref_grads)
            del g
            # floor: the same n_eq windows, batch shape doubled (same math), on the same devices as the reference
            dbl_loss, g = jax.jit(doubled_loss_and_grads, in_shardings=(rep, state_sharding, ds))(
                rng, state, jax.device_put(doubled(eq_host, n_eq), ds))
            dbl_rel, _ = host_rel_diff(to_host(g), ref_grads)
            del g
        ref_norm = sum(float(np.square(y.astype(np.float64)).sum()) for y in ref_grads) ** 0.5
        del ref_grads
        # exactness on the real model: the same accumulation vs openpi comparison with float32 compute (no TF32)
        st32 = f32_state(state)
        with sharding.set_mesh(mesh), jax.default_matmul_precision('highest'):
            r32_loss, g = jax.jit(functools.partial(official_loss_and_grads, config))(
                rng, st32, jax.device_put(eq_host, ds))
            r32 = to_host(g)
            del g
            a32_loss, g = jax.jit(functools.partial(accum_loss_and_grads, config))(
                rng, st32, jax.device_put(split_micro(eq_host, args.grad_accum), ds_micro))
            f32 = f32_rel(a32_loss, to_host(g), r32_loss, r32)
            del g, r32, st32

        def lrel(x):
            return abs(float(x) - float(ref_loss)) / abs(float(ref_loss))

        accum_check = {'windows': n_eq, 'micro_batches': args.grad_accum, 'ref_loss': float(ref_loss),
                       'accum_loss': float(acc_loss), 'loss_rel_diff': lrel(acc_loss),
                       'grad_norm_ref': ref_norm, 'grad_rel_diff': acc_rel, 'grad_max_abs_diff': max_abs,
                       'same_tree': same_tree, 'negative_control_other_rng_grad_rel_diff': neg_rel,
                       'negative_control_loss_rel_diff': lrel(neg_loss),
                       'floor_accum_path_one_micro_batch': {'grad_rel_diff': k1_rel, 'loss_rel_diff': lrel(k1_loss)},
                       'floor_batch_shape_doubled': {'grad_rel_diff': dbl_rel, 'loss_rel_diff': lrel(dbl_loss)},
                       'float32_compute': f32, 'tolerance': GPU_TOL, 'seconds': time.monotonic() - t0}
        accum_check['ok'] = bool(same_tree and accum_check['loss_rel_diff'] < GPU_TOL['loss_rel']
                                 and acc_rel < GPU_TOL['grad_rel'] and neg_rel > GPU_TOL['negative_control_min']
                                 and neg_rel >= GPU_TOL['negative_control_ratio_min'] * acc_rel and f32['ok'])
        print('GRAD_ACCUM_CHECK', json.dumps(accum_check), flush=True)

    # v2: data parallel == one device. openpi's loss/gradient of the same N windows (one per device) with the batch
    # sharded over the N devices vs on device 0 alone (zero-copy views of device 0's replica of the state, no mesh).
    dp_check = None
    if jax.device_count() > 1:
        n_dp = jax.device_count()
        dp_host = jax.tree.map(lambda x: x[:n_dp], host_batch)
        dev0 = jax.devices()[0]

        def on_dev0(tree):
            return jax.tree.map(lambda x: next(s.data for s in x.addressable_shards if s.device == dev0), tree)

        t0 = time.monotonic()
        with sharding.set_mesh(mesh):
            dp_loss, g = jax.jit(functools.partial(official_loss_and_grads, config),
                                 in_shardings=(rep, state_sharding, ds))(rng, state, jax.device_put(dp_host, ds))
        # every device holds the same reduced gradient: per leaf, the sums of the N replicas are identical
        replicas_equal = all(len({float(jnp.sum(s.data)) for s in x.addressable_shards}) == 1 for x in jax.tree.leaves(g))
        dp_grads = to_host(g)
        del g
        one_loss, g = jax.jit(functools.partial(official_loss_and_grads, config))(
            jax.device_put(rng, dev0), on_dev0(state), jax.device_put(dp_host, dev0))
        one_grads = to_host(g)
        del g
        dp_rel, dp_max = host_rel_diff(dp_grads, one_grads)
        del dp_grads
        # floor: device 0 alone, the same n_dp windows with the batch shape doubled (same math)
        dbl_loss, g = jax.jit(doubled_loss_and_grads)(
            jax.device_put(rng, dev0), on_dev0(state), jax.device_put(doubled(dp_host, n_dp), dev0))
        dbl_rel, _ = host_rel_diff(to_host(g), one_grads)
        del g, one_grads
        # exactness on the real model: the same data-parallel vs one-device comparison with float32 compute (no TF32)
        st32 = f32_state(state)
        with jax.default_matmul_precision('highest'):
            with sharding.set_mesh(mesh):
                d32_loss, g = jax.jit(functools.partial(official_loss_and_grads, config))(
                    rng, st32, jax.device_put(dp_host, ds))
            d32 = to_host(g)
            del g
            o32_loss, g = jax.jit(functools.partial(official_loss_and_grads, config))(
                jax.device_put(rng, dev0), on_dev0(st32), jax.device_put(dp_host, dev0))
            f32 = f32_rel(d32_loss, d32, o32_loss, to_host(g))
            del g, d32, st32
        dp_check = {'devices': n_dp, 'windows': n_dp, 'loss_dp': float(dp_loss), 'loss_one_device': float(one_loss),
                    'loss_rel_diff': abs(float(dp_loss) - float(one_loss)) / abs(float(one_loss)),
                    'grad_rel_diff': dp_rel, 'grad_max_abs_diff': dp_max,
                    'grad_replicas_equal_all_leaves': replicas_equal,
                    'floor_batch_shape_doubled_one_device': {
                        'grad_rel_diff': dbl_rel,
                        'loss_rel_diff': abs(float(dbl_loss) - float(one_loss)) / abs(float(one_loss))},
                    'float32_compute': f32,
                    'tolerance': {k: GPU_TOL[k] for k in ('loss_rel', 'grad_rel', 'f32_grad_rel', 'f32_loss_rel')},
                    'seconds': time.monotonic() - t0}
        dp_check['ok'] = bool(dp_check['loss_rel_diff'] < GPU_TOL['loss_rel'] and dp_rel < GPU_TOL['grad_rel']
                              and replicas_equal and f32['ok'])
        print('DATA_PARALLEL_CHECK', json.dumps(dp_check), flush=True)

    probes, train_losses, grads, step_seconds, host_seconds = [probe(state.params)], [], [], [], []
    for step in range(1, args.steps + 1):
        # Training steps: the same windows every step, with this step's lighting draw (as a real run would augment).
        t0 = time.monotonic()
        train_batch = to_device(data.batch(ids, lighting=lighting.draw(len(ids))))
        host_seconds.append(time.monotonic() - t0)
        t0 = time.monotonic()
        with sharding.set_mesh(mesh):
            state, info = train_step(rng, state, train_batch)
        loss, grad = float(info['loss']), float(info['grad_norm'])
        step_seconds.append(time.monotonic() - t0)
        assert np.isfinite(loss) and np.isfinite(grad)
        train_losses.append(loss)
        grads.append(grad)
        probes.append(probe(state.params))
        row = {'step': step, 'train_loss': loss, 'grad_norm': grad, 'probe_loss': probes[-1],
               'learning_rate': float(schedule.create()(step - 1)), 'step_seconds': step_seconds[-1],
               'host_batch_seconds': host_seconds[-1], 'lighting_aug': lighting.summary()}
        append_jsonl(run / 'progress.jsonl', row)
        tb.scalars(step, {'train/loss': loss, 'train/grad_norm': grad, 'train/probe_loss': probes[-1],
                          'train/learning_rate': row['learning_rate'], **lighting_tb(row['lighting_aug'])})
        print('TRAIN', json.dumps(row), flush=True)
    memory_after_training = memory()
    windows = data.eval_windows(args.eval_windows)
    before = evaluate(sample, state.params, windows)
    t0 = time.monotonic()
    assert save_params(args.steps, state.params), 'params-only save refused'
    save_seconds = time.monotonic() - t0
    ckpt = run / 'checkpoints' / str(args.steps) / 'params'
    ckpt_gib = sum(p.stat().st_size for p in ckpt.rglob('*') if p.is_file()) / 2**30
    t0 = time.monotonic()
    graph, params = restore_params(args.steps)
    restore_seconds = time.monotonic() - t0
    after = evaluate(make_sampler(graph), params, windows)
    diffs = {t: {k: abs(after['per_task'][t][k] - before['per_task'][t][k]) for k in before['per_task'][t]}
             for t in data.tasks}
    max_diff = max(v for d in diffs.values() for v in d.values())
    del params
    full = evaluate(sample, state.params, data.eval_windows(args.final_windows))
    mem = memory()

    # v2: resumable checkpoint round trip (the --resume code path): save, keep a host copy, free the device state,
    # restore onto the devices with the run's shardings, compare every leaf bitwise, evaluate the restored parameters.
    t0 = time.monotonic()
    rdir = run / 'resume' / str(args.steps)
    rdir.mkdir(parents=True)
    leaves_record = save_train_state(rdir / 'train_state', state)
    resume_save_seconds = time.monotonic() - t0
    resume_gib = sum(p.stat().st_size for p in (rdir / 'train_state').rglob('*') if p.is_file()) / 2**30
    host_copy = [np.asarray(x) for x in jax.device_get(jax.tree.leaves(state))]
    for x in jax.tree.leaves(state):
        x.delete()
    del state
    t0 = time.monotonic()
    abstract, abstract_sharding = official_train.init_train_state(config, init_rng, mesh, resume=True)
    restored = restore_train_state(rdir / 'train_state', abstract, abstract_sharding, leaves_record)
    jax.block_until_ready(restored)
    resume_restore_seconds = time.monotonic() - t0
    r_leaves = jax.tree.leaves(restored)
    mismatched = [i for i, (a, b) in enumerate(zip(host_copy, r_leaves)) if not np.array_equal(a, np.asarray(jax.device_get(b)))]
    shard_ok = all(x.sharding == s for x, s in zip(r_leaves, jax.tree.leaves(abstract_sharding)))
    after_resume = evaluate(sample, restored.params, windows)
    resume_eval_diff = max(abs(after_resume['per_task'][t][k] - before['per_task'][t][k])
                           for t in data.tasks for k in SUMMARY_KEYS)
    resume_check = {'leaves': len(host_copy), 'restored_leaves': len(r_leaves), 'mismatched_leaves': mismatched[:10],
                    'identical': not mismatched and len(host_copy) == len(r_leaves), 'shardings_as_run': shard_ok,
                    'step': int(restored.step), 'eval_subset_max_abs_diff': resume_eval_diff,
                    'save_seconds': resume_save_seconds, 'restore_seconds': resume_restore_seconds,
                    'checkpoint_gib': resume_gib}
    resume_check['ok'] = bool(resume_check['identical'] and shard_ok and resume_check['step'] == args.steps
                              and resume_eval_diff == 0.0)
    print('RESUME_ROUNDTRIP', json.dumps(resume_check), flush=True)
    del host_copy

    tb.scalars(args.steps, flat(before, 'val'))
    readback = tensorboard_readback(tb)
    report.update({
        'steps': args.steps, 'batch_size': args.batch_size,
        'fixed_batch': [{'task': t, 'episode': e, 'frame': i} for t, e, i in ids],
        'prompt_mask_table': rows,
        'prompt_mask_ok': all(r['tokens_equal_own_prompt'] and r['tokens_differ_from_every_other_prompt']
                              and r['decoded_task_equals_prompt'] and r['decoded_ends_with_layer_suffix']
                              and r['zeroed_target_max_abs'] == 0 and r['active_target_equals_normalised_action']
                              and r['padding_zero'] for r in rows),
        'mask_routing_test': routing, 'sampler_check': sampler_check, 'sampler_ok': sampler_ok,
        'train_losses': train_losses, 'grad_norms': grads,
        'probe_losses_fixed_noise': probes,
        'loss_finite': bool(np.all(np.isfinite(train_losses + probes))),
        'probe_loss_decreasing': bool(probes[-1] < probes[0]),
        'probe_loss_monotone': bool(all(b < a for a, b in zip(probes, probes[1:]))),
        'seconds': {'model_init': model_seconds, 'step_1_including_compile': step_seconds[0],
                    'per_step_after_compile': float(np.mean(step_seconds[1:])) if len(step_seconds) > 1 else None,
                    'subset_eval_including_compile': before['eval_seconds'], 'save_params': save_seconds,
                    'restore_params': restore_seconds, 'full_eval': full['eval_seconds'],
                    'eval_seconds_per_batch_compiled': full['eval_seconds'] / full['eval_batches'],
                    'host_batch_with_lighting_mean': float(np.mean(host_seconds)),
                    'resume_save': resume_save_seconds, 'resume_restore': resume_restore_seconds,
                    'total': time.monotonic() - start},
        'lighting_batch_check': lighting_check, 'lighting_aug': lighting.summary(),
        # training steps + the forced check batch; every evaluation batch (before/after reload, full) was built clean
        'lighting_augmented_batches': data.lighting_batches, 'lighting_augmented_batches_expected': args.steps + 1,
        'eval_subset_before_save': before, 'eval_subset_after_reload': after,
        'reload_max_abs_diff': max_diff, 'reload_identical': max_diff == 0.0,
        'eval_full_final_windows': full,
        'grad_accum_check': accum_check, 'data_parallel_check': dp_check, 'resume_roundtrip': resume_check,
        'checkpoint_gib': ckpt_gib, 'free_gib_nvme4': free_gib(), 'free_gib_root': free_gib('/'),
        'memory_after_training': memory_after_training, 'memory_end': mem,
        'peak_gib': mem.get('peak_bytes_in_use_max_over_devices', 0) / 2**30,
        'bytes_limit_gib': mem.get('bytes_limit', 0) / 2**30,
        'tensorboard_readback': readback,
    })
    report['passed'] = bool(report['prompt_mask_ok'] and routing.get('passed') is True and report['loss_finite']
                            and report['probe_loss_decreasing'] and report['reload_identical'] and sampler_ok
                            and readback['ok'] and lighting_check['ok']
                            and data.lighting_batches == args.steps + 1
                            and (accum_check is None or accum_check['ok']) and (dp_check is None or dp_check['ok'])
                            and resume_check['ok'])
    print('PREFLIGHT', json.dumps({k: report[k] for k in ['passed', 'prompt_mask_ok', 'mask_routing_test', 'sampler_ok',
                                                          'loss_finite', 'probe_loss_decreasing', 'reload_max_abs_diff',
                                                          'peak_gib', 'seconds', 'data_ready_max_tokens', 'lighting_aug',
                                                          'lighting_augmented_batches', 'grad_accum_check', 'data_parallel_check',
                                                          'resume_roundtrip']}
                                  | {'tensorboard_readback_ok': readback['ok'], 'lighting_check_ok': lighting_check['ok']}),
          flush=True)


if __name__ == '__main__':
    main()
