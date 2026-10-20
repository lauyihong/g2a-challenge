# E5: deterministic inference modes (serve_v6) and the offline gate

Date: 2026-10-19. Plan: `PLACEMENT_PRECISION_PLAN_20261019.md`, item 1. Approval: `AGENTS.md`, 2026-10-19 supplementary approval, items 2 and 3.
Server directory: `/nvme4/tower-challenge-training/evaluation/precision_20261019/e5/`. Local mirror: `precision_20261019/e5/` (code and small reports only; no npz dumps, no obslogs).

**Status (2026-10-19 18:35 UTC).** (a) serve_v6 is done and passed its smoke and equivalence checks. (b) The offline gate on E1 final ran to completion and **zero1 FAILED it** (median 7.25 / 5.16 mm against ≤ 0.5 mm; events identical 72.9% against ≥ 95%). mean8 tracks the 128-draw mean (0.94 / 0.56 mm). Both GPU runs used GPU5 under `gpu5.lock`, before the 18:15 UTC GPU policy change.
**Revision 2 (18:15 UTC GPU policy).** GPU5 now hosts an official endpoint, so E5 must not use it. Revision 2 changes only the three shell launchers: GPU7 by default, under `gpu7.lock`, with MEM ≤ 0.22 and ≥ 30 GiB free; GPU5 is refused. The Python code is unchanged. Byte-identical rev1 launchers are kept in `history/rev1_gpu5_20261019/`. Nothing was run on any GPU after the policy change.

## What

| file | role |
|---|---|
| `e5_sampling.py` | Defines the four modes. `sample10` is the unchanged V2Predictor 10-step jit. `zero1` and `steps1` are a new jit around `pi0.sample_actions(num_steps=1, noise=zeros(B,16,32) or None)`. `mean8` is `V3Candidate(samples=8, selection='mean')`. Also redirects the XLA cache into `e5/jax-cache` (nothing is written to the shared `comparison/jax-cache`). |
| `serve_v6.py` | serve_v4 behaviour plus `--inference-mode {sample10,zero1,steps1,mean8}`. It imports `serve_v4` (camfix, Tap, CamFixCandidate), `V3Candidate` (event counters, done-hold) and the frozen adapter, and modifies none of them. `V6Candidate.metadata()` reports `seed_mode='deterministic'` with a matching `seed_mapping` for zero1 only. `freeze()` adds `inference_setting:inference_mode` and hashes all 7 sampling-path modules into `artifact_identity`. Plugin `task32-pi05-v6-events-camfix-infmode`, version `1-<mode>[-hold<N>]`. Binds 127.0.0.1 only. |
| `e5_gpu_policy.sh` | (rev2) The GPU guard that all three launchers source. It always refuses GPU5 (official endpoint), GPU6 (production) and GPU2 (another project). GPU7 is allowed with MEM ≤ 0.22, free memory ≥ max(30 GiB, MEM × total + 1 GiB) and an exclusive flock on `precision_20261019/gpu7.lock`. GPU4 needs `E5_ALLOW_GPU=4`, `GPU4_OPEN` and an idle card, and takes `gpu4.lock`. GPU0/1/3 need `E5_ALLOW_GPU=<gpu>` and an idle card. Lock files are never created here. Test hooks work only with `E5_DRY_RUN=1`. |
| `run_serve_eval6.sh` | (rev2) Launcher: `GPU KEY RUN CK PID PORT HOLD MEM MODE`. It validates the arguments, applies `e5_gpu_policy.sh` and checks that the port is free. On GPU7 or GPU4 the server holds the card's lock exclusively and non-blocking for its whole life, so it refuses at once if the lock is held. `E5_LOCK=none` skips the lock only when the caller already holds it. `E5_DRY_RUN=1` runs the checks and prints the command without starting anything. Writes `e5/serve/KEY.log`, `KEY_manifest.json` and `obslog/KEY.jsonl`. rev1 (refused GPU6/7, shared `gpu5.lock` on GPU5) is in `history/`. |
| `e5_common.py` | Split guard. Every HDF5 path goes through `val_hdf5()`, which asserts the episode is in `split['validation']` and not in `split['test']`. Loads static validation-demo observations in the official orientation. |
| `e5_ws_record.py` | Websocket client: one reset and 8 infer requests against a running endpoint. Saves actions, sample seeds and metadata. |
| `e5_equivalence.py` | In-process checks 1–8 (see docstring): serve_v6 vs serve_v4 and V3Candidate, sampler semantics, zero1 determinism, metadata, done-hold, websocket recordings, camfix in every mode. |
| `smoke_serve_v6.sh` | (rev2: `E5_GPU`, default 7, and `E5_MEM`, default 0.22; it holds that card's lock exclusively and waits ≤ 20 min for it; outputs go to `smoke/rev2_<tag>/` and keys are `e5smoke-<tag>-<mode>`, so the rev1 evidence is never overwritten. rev1 ran on GPU5 under `gpu5.lock`.) Starts serve_v6 for sample10, zero1 and mean8 in turn on 127.0.0.1:9291. For each it runs `evaluation/pi05_v2_20261013/local_protocol_check.py` (the protocol check used for v4), `deployment/task32_v4_20261016/episode_check.py` and `e5_ws_record.py`, then stops that server (own PID only). Ends with `e5_equivalence.py`. |
| `e5_offline_dump.py` | Offline gate stage 1 (GPU; rev1 ran it on GPU5). See the windows and draws below. |
| `e5_offline_fk.py` | Offline gate stage 2 (CPU, simulation venv, MuJoCo proxy FK in the world frame). Computes the metrics and the gate, and writes `*_results.json`, `*_summary.md` and `*_results.sha256.json`. |
| `run_offline_gate.sh` | (rev2: `E5_GPU`, default 7, and `E5_MEM`, default 0.22, under the card's lock (waits ≤ 20 min); it refuses to overwrite an existing dump or results tag; `E5_DRY_RUN=1` is supported. rev1 used GPU5 and `gpu5.lock`.) Runs stage 1 with a 2 h timeout, then stage 2 on CPU. |
| `history/rev1_gpu5_20261019/` | Byte-identical copies of the three rev1 launchers that produced the 17:19–17:56 UTC evidence (sha256 matches the rev1 SHA256SUMS: `run_serve_eval6.sh` b2814626…, `smoke_serve_v6.sh` 48485177…, `run_offline_gate.sh` 62f39de4…). |
| `review/` | Adversarial self-checks (CPU only). From the previous attempt: `event_count.py`, `rederive.py` → `rederive.json`, and `identity_check.py`. From this resume: `recheck_gate.py` → `recheck_gate.out`, `test_gpu_policy.sh` → `test_gpu_policy.out`, `event_count.out` and `identity_check_resume.out`. |
| `SHA256SUMS` | sha256 of every code file and result in this directory (written last). |

`deployment/task32_v4_20261016/test_camfix_equivalence.py` was deliberately not run. It opens all 55 HDF5s (`DATA.glob('*.hdf5')`), including the 8 test-split episodes, and it needs a serve_v3 endpoint. Its idea is covered by `e5_equivalence.py` check 1 (serve_v6 sample10 == serve_v4 on official-orientation inputs) and check 8 (every mode: serve_v6 on official orientation == plain V3Candidate on dataset orientation; serve_v6 on dataset orientation differs), using validation inputs only.

## Offline gate design

The gate uses the 7 validation demos from `comparison/prepared` (the 7 v007 scenes 21, 23, 32, 33, 40, 44, 46), opened through a guard; the test split is never opened. For each demo it takes the first two back-gripper close events (grasps) and open events (releases), as EventCounter sees them on the recorded commands (close below 50 mm, open above 70 mm). Each event gets chunk starts 15/12/9/6/3 steps before it, giving 140 windows (70 grasp, 70 release).

Draws per window (exactly as serve_v6 / V3Candidate draw them, unclipped in the dump, clipped to the published bounds in stage 2):
- plain sample10 and mean8: 16 seeds x 8 samples (sample 0 with the adapter key, samples 1..7 with `fold_in(key, 1)`); plain = sample 0, mean8 = mean of the 8.
- steps1: 16 seeds, using the same keys as plain sample 0.
- zero1: one call, checked bit-identical against a second key on every window.
- m128: 128 independent sample10 draws (8 batches of 16).

FK is the back-gripper centre (MuJoCo proxy, world frame) at the recorded event index of the chunk. Gate (pre-registered): median |FK(zero1) − FK(m128)| ≤ 0.5 mm for both window types, and zero1's events identical to m128's in at least 95% of windows. "Identical" means the same kinds at the same chunk indices; kinds-only and ±1-step agreement are reported too. The report also covers steps1-mean vs m128, zero1 vs steps1-mean, per-seed spread and distance to m128 for plain/steps1/mean8, bias against the recorded command, and two noise floors of the reference (m128 standard error and the split-half distance between draws 1–64 and 65–128).

## How to run (on the Aliyun box; rev2 launchers, GPU7 by default)

```
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/e5
# v007 eval server (main session), localhost only, GPU7 headroom next to e2hc, one E5 job on GPU7 at a time:
E5_DRY_RUN=1 sh $D/run_serve_eval6.sh 7 v007-e1-zero1 pi05v3_G_events_s42_cont7500_lr5e6_20261015 final \
    eval-pi05-E1-final-hold100-camfix-zero1 9281 100 .22 zero1        # checks only; prints GPU_CHECK_OK + DRY_RUN_OK
setsid nohup sh $D/run_serve_eval6.sh 7 v007-e1-zero1 pi05v3_G_events_s42_cont7500_lr5e6_20261015 final \
    eval-pi05-E1-final-hold100-camfix-zero1 9281 100 .22 zero1 > $D/logs/launch_v007-e1-zero1.out 2>&1 < /dev/null &
#   Refusals go to logs/launch_<KEY>.out. On start, serve/<KEY>.log gets "LAUNCH ... pid=<PID>" and later
#   "READY_LOCALHOST 9281". The launcher execs the server, which keeps that PID and holds gpu7.lock itself, so
#   kill -TERM <PID> (that PID only) stops it and releases the lock.
# re-run the smoke (new output folder smoke/rev2_<tag>/):
E5_GPU=7 setsid nohup bash $D/smoke_serve_v6.sh > $D/logs/smoke_rev2.out 2>&1 < /dev/null &
# gate on another checkpoint (rev1 E1-final dump/results are protected against overwrite):
E5_GPU=7 setsid nohup bash $D/run_offline_gate.sh <RUN> final e5_gate_<RUN>__final > $D/logs/gate_<RUN>.out 2>&1 < /dev/null &
# CPU-only guard tests (no GPU job is started):
bash $D/review/test_gpu_policy.sh
```

## Verification

Every number below comes from a file in this directory. Run times are UTC, 2026-10-19.

### (a) serve_v6 smoke and equivalence: PASSED

`smoke_serve_v6.sh` (rev1), 17:19:54–17:22:25 under the exclusive `gpu5.lock` (GPU5, mem fraction .25, port 9291; each server stopped after its checks, port closed afterwards). Log: `logs/smoke.out`.

| mode | `local_protocol_check.py` | `episode_check.py` (v4 tool) | greeting plugin / version / seed_mode | artifact identity |
|---|---|---|---|---|
| sample10 | passed (RTT 125 / 109 ms) | passed | task32-pi05-v6-events-camfix-infmode / 1-sample10-hold100 / sample_seed | sha256:6a00b225d325… |
| zero1 | passed (RTT 111 / 91 ms) | passed | … / 1-zero1-hold100 / deterministic | sha256:759f15d0fba3… |
| mean8 | passed (RTT 434 / 411 ms) | passed | … / 1-mean8-hold100 / sample_seed | sha256:823600831742… |

The manifests (`serve/e5smoke-*_manifest.json`) contain `inference_setting:inference_mode`, `inference_setting:done_hold_steps`, `inference_setting:camera_transforms` and the 7 sampling-path modules (serve_v6.py, e5_sampling.py, serve_v4.py, pi05_v3_candidate.py, pi05_v3_policy.py, pi05_v2_policy.py, openpi models/pi0.py) in `artifacts`, so all of them enter `artifact_identity`.

`e5_equivalence.py` (`smoke/equivalence.json`, `passed: true`), E1 final, validation episode 000046, frames 0..112 step 16, seed 7, done-hold 100:
1. serve_v6 sample10 vs serve_v4 CamFixCandidate: bit-identical (max_abs 0.0); the serve_v4 repeat is bit-identical too.
2. serve_v6 mean8 vs V3Candidate(samples=8, selection='mean') with camfix: bit-identical.
3. Against a separately written jit that passes `noise` explicitly: sample10, steps1 and zero1 all bit-identical.
4. zero1 with seed 7 vs seed 1234: bit-identical.
5. metadata: seed_mode 'deterministic' plus the zero1 seed_mapping only for zero1; the other three keep 'sample_seed' and the adapter's mapping; sample10 metadata equals serve_v4's apart from `policy_metadata.inference_mode`.
6. done-hold: with two releases and 111 still steps all four modes return the held command, identical to serve_v4 and equal to the last executed command; at 95 still steps nothing is held.
7. Websocket recordings from the running servers equal the in-process outputs bit for bit (sample10 against the in-process **serve_v4** reference); sample seeds match.
8. camfix in every mode: serve_v6(O) == plain V3Candidate(D) bit-identical for sample10, zero1 and mean8; serve_v6(D) differs by 0.0056 / 0.0093 / 0.0043.

For information (same 8 requests): mean |zero1 − sample10| over arm joints 0.0051 rad (max 0.065), steps1 0.0026, mean8 0.0016.

### (b) Offline gate on E1 final: FAILED (zero1)

`run_offline_gate.sh`; GPU stage 17:25:58–17:54:37 (1719 GPU5-seconds, 8120 model calls, 140 windows), FK stage on CPU to 17:56:06. zero1 was bit-identical across two keys on all 140 windows. Files: `offline/e5_gate_pi05v3_G_events_s42_cont7500_lr5e6_20261015__final_{results.json,summary.md,results.sha256.json}`, dump manifest `offline/e5_dump_…__final.sha256.json` (dump sha256 05966b0e36d8…; the 17.7 MB npz stays on the server).

| | release (70) | grasp (70) | gate |
|---|---|---|---|
| median \|FK(zero1) − FK(m128)\| 3D | **7.25 mm** | **5.16 mm** | ≤ 0.5 mm: fail |
| zero1 events identical to m128 (all 140) | 0.757 | 0.700 | 0.729 < 0.95: fail |
| zero1 events, same kinds within ±1 step | 0.971 | 0.986 | (reported only) |
| windows with \|zero1 − m128\| ≤ 2 mm | 0 / 70 (min 2.43) | 0 / 70 (min 2.54) | |
| mean (zero1 − m128) x, y, z mm | −4.5, −1.8, +4.2 | +0.4, −3.0, −3.9 | systematic, not noise |
| m128 noise floor: standard error / split-half (64 vs 64) | 0.27 / 0.45 | 0.15 / 0.27 | |
| median \|steps1 mean(16) − m128\| | 3.68 | 3.73 | |
| median \|zero1 − steps1 mean(16)\| | 8.77 | 3.83 | |
| median per-seed distance to m128: plain / mean8 / steps1 | 2.48 / **0.94** / 4.89 | 1.42 / **0.56** / 4.21 | |
| seed spread (sqrt tr cov): plain / mean8 / steps1 | 3.05 / 1.03 / 4.27 | 1.75 / 0.64 / 2.84 | |
| median bias vs recorded command: m128 / mean8 / zero1 | 2.40 / 2.47 / 7.42 | 1.40 / 1.54 / 5.01 | |
| events identical to m128: mean8 seeds / plain seeds | 0.859 / 0.604 | 0.900 / 0.709 | |

Reading: the one-step estimate is not E[a|o] for this learned velocity field. zero1 sits 5–7 mm from the 128-draw mean, in a consistent direction (release: about −4.5 mm x and +4.2 mm z), which is 15–25 times the reference noise floor. The steps1 outputs depend on the noise (spread 4.3 mm), so the t=1 prediction does not cancel the noise as the ideal field would. mean8 tracks m128 (0.94 / 0.56 mm median, spread 1.0 / 0.6 mm, bias against the recorded command equal to m128's), but it uses the sample seed and is not deterministic. The 95% "identical events" criterion is strict: even mean8 seeds reach only 0.88 exact agreement with m128 (0.99 within ±1 step). Offline and teacher-forced; not a closed-loop result.

A smaller run of the previous attempt (`offline/e5_gate_mini_*`: 1 episode, back 15 only, 2 seeds, 16 draws) had already shown 5.1 / 3.7 mm.

### Split hygiene

Only `split['validation']` episodes are opened (prepared arrays for the gate, one HDF5 for the static equivalence inputs), via asserting guards; the serve process reads 3 `split['train']` HDF5 attributes exactly as serve_v4 does. No test-split file is opened by any E5 script. Nothing was written outside this directory (checked with `find -newermt` over `comparison/jax-cache`, `deployment`, `closed_loop_20261012` and `__pycache__` folders after the runs).

### Resume review (18:16–18:35 UTC, CPU only, no GPU used)

- No E5 process was running at resume (`ps`, `nvidia-smi`, 18:16:56 UTC).
- `review/event_count.py` → `review/event_count.out`. It counts events with a hand-written hysteresis on the prepared validation actions. Every one of the 7 validation demos has exactly close, open, close, open (grasp 1 at step 106–109, release 1 at 247–254, grasp 2 at 357–365, release 2 at 485–494). The 28 event indices equal the `event_index` of the gate windows exactly, so "first two closes / opens" are the grasps and releases of block 1 and block 2.
- `review/recheck_gate.py` → `review/recheck_gate.out` is written from scratch and imports neither `e5_offline_fk.py` nor `pi05_v3_phase.py`. It confirms that the dump sha256 05966b0e… matches its manifest and the results file. It also reproduces the medians of 7.252 (release) and 5.157 (grasp) mm, the events-identical fractions of 0.7571 / 0.7000 / 0.7286, a per-window maximum deviation from the results file of 0.0 mm, and 0 event-flag mismatches. The recomputed verdict is the same: `gate_recomputed: false`. This agrees with the previous attempt's `review/rederive.json`.
- `review/identity_check.py` → `review/identity_check_resume.out`. All three smoke manifests recompute to their `artifact_identity`, and no artifact file has changed since the smoke (no stale hashes, 42 entries each). sample10 and zero1 differ only in `inference_setting:inference_mode`.
- `review/test_gpu_policy.sh` → `review/test_gpu_policy.out` tests the rev2 guards: **39 / 39 PASS**. The cases cover:
  - refusals: GPU5, GPU6 and GPU2; GPU0 without override; GPU3 or GPU4 busy or not opened; GPU7 with MEM .25; GPU7 with less than 30 GiB free; missing lock file; lock held; bad arguments; port in use; existing smoke output; the rev1 dump and results tag (overwrite guard).
  - acceptances: GPU7 at .22.
  - test hooks: ignored without dry-run mode.
  - lock hand-over (`E5_DRY_RUN=exec`): the exec'd process keeps the launcher's PID and holds the lock, a second launch is refused, and stopping the PID releases the lock.

  On the real box, GPU7 then had 62 852 MiB free, so it passed the check with 30 720 MiB needed. The real `gpu7.lock` was only probed (`flock -n … true`); its mtime is unchanged.

## PENDING_GPU

Nothing is required for E5. Part (a) and part (b) are complete; both ran on GPU5 before the policy change. Optional items, all on GPU7 only, run by the main session, one at a time under `gpu7.lock`:
1. A one-minute live check of the rev2 launcher (the Python server code is unchanged; only the shell lock and GPU handling changed and were tested on CPU):
   `E5_GPU=7 E5_SMOKE_MODES="zero1" setsid nohup bash /nvme4/tower-challenge-training/evaluation/precision_20261019/e5/smoke_serve_v6.sh > /nvme4/tower-challenge-training/evaluation/precision_20261019/e5/logs/smoke_rev2.out 2>&1 < /dev/null &`
2. The gate on other candidates (each about 30 GPU-min at batch 16; if 0.22 of GPU7 is not enough memory, add `E5_DUMP_ARGS="--mean-batch 8"`), for example E3:
   `E5_GPU=7 setsid nohup bash /nvme4/tower-challenge-training/evaluation/precision_20261019/e5/run_offline_gate.sh pi05v5_G_events_sf_s42_cont7500_lr5e6_20261015 final > /nvme4/tower-challenge-training/evaluation/precision_20261019/e5/logs/gate_E3.out 2>&1 < /dev/null &`
   The `config.json` files of E3 (`pi05v5_G_events_sf_…`) and E4 (`pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017`) both say `phase_input: events` and `state_mode: recorded`, which is what `e5_offline_dump.py` asserts. Loading those checkpoints through `V3Predictor` has not been tried.

## Open issues

- **zero1 fails its pre-registered gate on E1 final.** Under the plan it should not become the default deterministic evaluation mode as it stands. mean8 is the only mode tested that matches the 128-draw mean within about 1 mm, but it is seeded, not deterministic. The choice belongs to the main session or user. The options are: (i) mean8 as the evaluation mode, with seeds recorded; (ii) a deterministic mean8, i.e. mean8 with noise from a fixed key, which would need a new mode and its own gate; (iii) keep sample10.
- The gate has not been run on E3, E4 or any other candidate.
- The rev2 launchers have not run a real server on GPU7. Only the CPU dry-run and exec tests above were run.
- Interpretation, not tested: the zero vector has norm 0, while N(0, I) noise in 16 × 32 dimensions has norm about 22.6, so noise = 0 is far outside the training distribution of x_1. That fits zero1's consistent offset and the 4.3 mm noise dependence of steps1.
