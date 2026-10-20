# E6: goal-corrected release labels (2026-10-19)

Plan: `PLACEMENT_PRECISION_PLAN_20261019.md`, rank 2 (E6-first). Approval: `AGENTS.md`, section "补充批准" item 1.
The user approved both the action-label rewrite and the matching `state[:,8:15]` shift. Both must be declared in
the method description. The spec is the E6 verifier's corrected spec (workflow wf_51949181, agent af440aed4fc5db9bf).

Nothing here is an evaluation result. The paired replay is open-loop physics in the v007 replica, not a policy score.
No training has been launched; the E6 run is started later by the main session through `run_e6.sh train`.

**Status (2026-10-19 18:40 UTC).**
- Relabel, CPU parity check, independent review and GPU preflight: all passed.
- The paired replay precheck **failed** its pre-registered P1 (0.79 mm > 0.7 mm). P2–P4 passed.
- `run_e6.sh train` therefore refuses until the main session or the user decides (`E6_SKIP_PRECHECK=1`).
- Incident: the GPU preflight ran on GPU4 by accident, before `GPU4_OPEN` existed and without the real `gpu4.lock`. See "GPU preflight" below.

## Locations

| what | where |
|---|---|
| code, logs, checks (Aliyun) | `/nvme4/tower-challenge-training/evaluation/precision_20261019/e6/` |
| relabelled data (Aliyun, frozen read-only) | `/nvme4/tower-challenge-training/comparison/prepared_relabel_v6/` |
| paired replay precheck (AutoDL) | `/root/autodl-tmp/tower_sim/precision_20261019/e6_replay/` |
| local mirror (code and small reports) | `precision_20261019/e6/` in the local repo |

## Files

- `relabel_v6.py`: builds `prepared_relabel_v6`. It runs in the simulation venv (`evaluation/simulation/.venv/bin/python`, mujoco 3.15). The openpi venv's mujoco 2.3.7 cannot load `scene.mjb`.
- `train_e6.py`: E6 trainer wrapper. It imports `comparison_pi05_v3.py` unmodified and replaces only the data object:
  - training data comes from `prepared_relabel_v6/train`;
  - validation and checkpoint selection use `prepared_relabel_v6/validation_eval` (`--val-labels original` selects the original validation demos instead);
  - E1's `pi_normalization.npz` is pinned by sha256 (`b7af3aff…`);
  - the test split is never loaded.
  
  The recipe is E1's, hard-coded and re-checked against E1's `config.json`: G42@15000 init, seed 42, 7500 steps, lr 5e-6 → 5e-7, warmup 100, batch 8, events, best_and_final, eval every 500. The run's `config.json` gets an extra `e6` block (dataset manifest sha, wrapper sha, normalization sha).
- `check_e6.py`: CPU parity check, results in `e6_check.json`. Run it with `run_e6.sh check`.
- `preflight_e6.py`: summarises a GPU preflight. Run it with `run_e6.sh preflight 4 DEADLINE`.
- `run_e6.sh`: launcher with three modes, `check`, `preflight 4 DEADLINE` and `train GPU NAME DEADLINE`. It was updated 2026-10-19 18:20 UTC for the GPU policy change of 18:15 UTC; sha `cb9504ff…`.
  - `preflight` (a GPU smoke):
    - GPU4 only, and only when `precision_20261019/GPU4_OPEN` exists.
    - It holds `flock precision_20261019/gpu4.lock` (waits at most 20 min) for the whole preflight.
    - Env: `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`.
  - `train`: GPU0–3 only.
  - Both modes refuse a GPU that has a compute process or ≥ 1024 MiB in use. GPU5, GPU6 and GPU7 are never accepted.
  - `train` additionally requires `precheck_result.json` (the AutoDL precheck, copied back) to say `passed`. `E6_SKIP_PRECHECK=1` overrides this.
  - `train` runs under nohup with timeout 5 h. Logs go to `logs/`.
- `review/` (Aliyun `e6/review/`, AutoDL `e6_replay/review/`, local `review/`): an independent adversarial re-derivation written 2026-10-19 17:40 UTC. It is read-only on all inputs.
  - `review_relabel.py` (simulation venv, CPU) has its own lift/r detection with a threshold-sensitivity test, its own central-difference Jacobian with a quaternion orientation error, its own w(t) and its own array, symlink and events checks.
    - Result: `errors: []`. Δp is identical to 0.0 µm and Δq to 3.8e-12 rad.
    - All non-relabel columns and rows are bit-equal; the events features are identical; the windows never overlap.
    - The train and validation directories equal the split exactly, and no test name appears in the tree.
    - Max rotation change from Δq is 0.009°.
  - `review_replay.py` (AutoDL, numpy) recomputes P1–P4 from the raw npz and reproduces them exactly.
  - `review/gatetest/fake_busy/nvidia-smi` marks only GPU0 busy. It is valid for GPU0 tests only (see the incident below).
- `gatetest_v3/` (Aliyun): refusal tests of the updated `run_e6.sh`. They use a copy whose interpreter is `/bin/false`, so nothing can launch. Output is in `results/gatetest_v3.txt`.
- `replay_pair_v6.py` and `run_replay.sh` (AutoDL): the paired replay precheck.
  - `replay_pair_v6.py` is a copy-and-extend of `v007/replay_v007.py`, which is not modified.
  - `run_replay.sh` is the guarded single-Isaac launcher: flock on `precision_20261019/isaac.lock`, refusal at ≥ 2 GPU/Isaac processes, timeout, nice 19, no bytecode written into `v007/`.
- Post-hoc diagnostics (added 2026-10-19 17:15–17:40 UTC, after the precheck verdict; they never change it):
  - `make_null_inputs.py` (AutoDL): builds `e6_replay/inputs_null/` (Δq = 0 for the same 10 demos, own `MANIFEST.sha256`, sha `c572cd36…`). It is used for the null-pair noise-floor control `null_e6_v1`. The `precheck.json` written for that tag is meaningless, because Δp is not applied.
  - `analyze_pair_v6.py` (AutoDL, numpy only): writes `results/<tag>/decomposition.json`. It splits the paired block shift into the in-hand part (frame r and earlier) and the part that touchdown/release adds.
  - `fk_pair_v6.py` (Aliyun, simulation venv, CPU): writes `diag/<tag>/fk_decomposition.json`. It compares the replayed back-gripper-centre FK shift (hand), the Isaac block shift and the FK shift of the relabelled command itself with Δp.
- `precheck_result.json` (Aliyun `e6/`, also in `results/`): the precheck verdict for `run_e6.sh train`. It holds the pre-registered criteria verbatim (`criteria.passed: false`) and a separate `post_hoc_diagnostics` block.

## Relabel spec (as implemented)

Per demo, both moved blocks are relabelled. Block 7 is placed first and block 6 second, both by the back arm (`target_mapping`).

- **Lift and release frame.** `lift` is the first raw (30 Hz) frame where the block is more than 10 mm above its frame-0 height. `r` is the last frame before `leader/qpos[:,15] >= 0.06` after the lift. In all 47 demos, `sim/task_phase` at `r` is `release`.
- **Δp.** Δp = `goal_xy(target_mapping)` − `block_xy(r)` (`sim/block_poses`), in the world frame. This equals the MuJoCo proxy world frame; the eef/base frame is never used. Δp is clipped to a 6 mm norm; no demo was clipped.
- **Δq.** Δq = Jᵀ(JJᵀ + 1e-4·I)⁻¹(Δpx, Δpy, 0, 0, 0, 0). J is the 6×7 proxy Jacobian at `leader/qpos[r]`: the back gripper centre (mean of the `back_gripper_link1/2` origins, as in `local_release_fk.py`) and the `back_gripper_base` orientation, with respect to `back_joint1..7`. The analytic J is checked against finite differences (max diff < 1e-4).
- **Time profile w(t).** w ramps 0→1 by smoothstep over [r−2.0 s, r−0.5 s] and stays at 1 until retreat (first `sim/task_phase == 9` after r, 0.93–0.97 s after r in every demo). It then ramps 1→0 by smoothstep over 1.0 s. The time base is `sim/time`.
- **Applying it.** Δq(t) is summed over both blocks; the two windows never overlap (asserted). The prepared 10 Hz frame i takes Δq(`source_indices[i]`). Δq is added to `actions[i,8:15]` (= `leader/qpos` back arm) and `state[i,8:15]` (= `observations/qpos` back arm). Both identities were verified against the HDF5s.

Asserted for every episode:
- actions/state columns 0:8 and 15:18 are bit-identical (left arm, left gripper, back gripper, lifter);
- every row with Δq = 0 is bit-identical;
- the new−old difference equals Δq (< 1e-6);
- the `pi05_v3_phase` events features (E1 action scale) are bit-identical;
- images, phase, times, source_indices, features and audit are symlinks to `comparison/prepared/<ep>/`;
- state-token changes occur only in relabel rows;
- the HDF5 sha256 equals the `audit.json` sha of the prepared episode;
- FK check: |FK(q_r+Δq) − FK(q_r) − Δp| < 0.1 mm (observed max 0.038 mm).

**Deviation from the verifier spec (documented).** The spec's per-demo assert |(FK(q_obs,r) − block(r)) − train mean| < 1 mm is violated by the recorded demos themselves. This is natural in-hand grasp variation:
- block 1: train sd (0.24, 0.34, 0.40) mm, max deviation 1.43 mm, 2/40 demos above 1 mm;
- block 2: sd (0.60, 0.80, 0.26) mm, max 2.97 mm, 12/40 above 1 mm.

The 1 mm bound is therefore a soft check: every exceedance is listed in `relabel_summary.json`. The hard assert is a frame-consistency bound of 4 × the train RMS deviation, which is 2.31 mm (block 1) and 4.14 mm (block 2). A frame or sign error would be off by tens to hundreds of mm. Δp does not depend on this offset.

Split hygiene: file lists come only from `data_protocol.json` (sha `496fe9cf…`). The relabel, the wrapper and the check install a Python audit hook that raises if any path containing a test-episode name is opened, and `h5py.File` is only called through an explicit guard. `relabel_summary.json` records `test_split_opened: false`. The 10 replay demos are the first 10 of `split['train']`.

## Results (relabel, 2026-10-19 06:46 UTC)

| | train block 1 (n=40) | train block 2 | val-eval block 1 (n=7) | val-eval block 2 |
|---|---|---|---|---|
| Δp mean (mm) | (−2.06, −3.14) | (−0.36, −0.59) | (−2.59, −3.13) | (−0.96, −0.65) |
| |Δp| median / max (mm) | 3.91 / 4.50 | 1.40 / 3.79 | 4.13 / 4.34 | 1.44 / 2.43 |
| FK residual max (mm) | 0.036 | 0.038 | 0.031 | 0.011 |
| J4 state-token shift median / max (bins) | 5.30 / 6.46 | 1.37 / 3.39 | 5.30 / 6.29 | 1.50 / 1.77 |

- 3678 relabelled 10 Hz rows over 47 episodes.
- 3200 rows have a changed state token; tokenized shift max per back joint is (2, 2, 1, 7, 3, 3, 4) bins.
- The events features are identical in all 47 episodes.
- `MANIFEST.sha256`: 612 entries; its sha256 is `6b269755…`.

## Checks run

- `relabel_v6.py --dry-run`, then the real run. Exit 0 and `RELABEL_DONE` (see `relabel.log`).
- `run_e6.sh check` (CPU, 300 stubbed steps) passed (`e6_check.json`):
  - E1 normalization equals the train-only quantiles of the original data bit for bit, and also equals G42's.
  - All 612 manifest entries re-verify.
  - Window draws are identical.
  - Images, image masks, events features and padding are identical in all 2400 windows.
  - Actions and state are identical outside the relabel frames. Inside them the difference equals Δq/scale (max err 1.9e-7).
  - There are 0 token changes outside relabelled state rows.
  - The first batch has 7 of 8 windows identical to E1. The 8th (episode 000008, frame 250) lies in a relabel window.
  - The config recipe equals E1's `config.json`.
- `run_e6.sh` refusal tests (old launcher, before 18:20 UTC):
  - GPU4/5/6/7 were refused (exit 2).
  - With a fake `nvidia-smi` on PATH, GPU0 was refused when busy (exit 3) and when ≥ 1024 MiB was in use (exit 3). With no precheck result it was refused at exit 6.
  - No run directory was created.
- 2026-10-19 17:33 UTC: `sha256sum -c MANIFEST.sha256` in `prepared_relabel_v6` returned rc 0, so all 612 entries still verify. The dataset is read-only (`dr-xr-xr-x`).
- 2026-10-19 17:30 UTC: the precheck gate was tested. With the fake free `nvidia-smi`, `run_e6.sh train 0 …` exits 6 ("paired replay precheck has not passed") and no run directory is created. `run_e6.sh train 5 …` exits 2.
- 2026-10-19 18:21–18:26 UTC: the updated `run_e6.sh` was tested (`results/gatetest_v2_incident.txt`, `results/gatetest_v3.txt`).
  - Real script:
    - `preflight 5`, `preflight 0` and `preflight 7` exit 2.
    - `train 4`, `train 5` and `train 6` exit 2.
    - `train 0` with a fake free GPU exits 6 (precheck).
    - `train 0` with a busy fake, `train 2` with an all-busy fake and `train 1`/`train 3` with a memory fake each exit 3.
  - Safe copy (`gatetest_v3/run_e6_copy.sh`, interpreter `/bin/false`, test `GPU4_OPEN` and lock under `gatetest_v3/p/`):
    - `GPU4_OPEN` missing: exit 7. `preflight 5`: exit 2.
    - All-busy fake: exit 3. Memory fake: exit 3. Lock held: exit 8.
    - Free fake: the copy reaches the run step, which `/bin/false` fails, so exit 4.
  - No directory was created in `comparison/runs/` in either test round.

### GPU preflight (ran 2026-10-19 18:21:32–18:23:40 UTC on GPU4): passed, but outside the GPU4 gate (incident)

**What happened.**
- The first test round of the updated launcher used a copy of `run_e6.sh` that kept the real interpreter, `review/gatetest/fake_busy/nvidia-smi` and a test `GPU4_OPEN`.
- That fake marks only GPU0 busy, so the copy's GPU4 "busy" test passed the gates and ran the real preflight on the real GPU4.
- At that time the real `precision_20261019/GPU4_OPEN` did not exist, and the real `gpu4.lock` was not held. This violated the 18:15 UTC GPU policy.

**Extent.**
- 2 min 8 s of GPU4 time, peak 57.3 GB, 3 + 3 optimizer steps in scratch.
- Nothing was written to `comparison/runs/`. The scratch checkpoints were removed and the remaining scratch is 1.7 MB.
- GPU4 was idle before (132 MiB, no process) and idle after. No process was left behind.
- MT v2 (`evaluation/mt_v2_20261019/logs`, read only) ran CPU tests and argument-level GPU5/GPU7 refusal tests in that window. Nothing shows it probing GPU4.

**Fix.**
- Every later gate test uses a copy whose interpreter is `/bin/false` and fakes that cover all GPUs.
- The preflight was not repeated.

**Result** (`preflight_preflight_20261019T182132Z.json`, sha `8b9424d7…`; log `logs/preflight_20261019T182132Z.log`, sha `a29adf69…`):
- `e1ref` (the wrapper with E1's own data and normalization) reproduces E1's recorded losses **bit for bit**:
  - step 1: 0.000263832276687026;
  - step 2: 0.002160985255613923.
- The learning rate at step 1 is identical in E1, e1ref and e6 (4.95e-8).
- `e6` step-1 loss is 0.000252349185757339. It is expected to differ, because batch 1 has 1 of 8 windows in a relabel window (`e6_check.json`).
- The `e6` losses are finite. The run's `config.json` carries the `e6` block (dataset manifest `6b269755…`, normalization `b7af3aff…`, `test_split_loaded: false`).
- `passed: true`.
- Measured memory with `PREALLOCATE=false` and `MEM_FRACTION=0.9`: peak 57.3 GB, limit 91.9 GB, pool 68.7 GB. The earlier README estimate of "about 88 GB" was the 0.9 fraction, not a measurement.

## Paired replay precheck (AutoDL): FAILED on P1 (0.79 mm vs 0.7 mm). P2–P4 passed.

Run `pair_e6_v1`: 2026-10-19 06:57–07:04 UTC, one Isaac Sim 5.1 process on AutoDL GPU0, 4 envs, `--no-render`, rc 0.
- The 10 demos are the first 10 of `split['train']`. Each is replayed in the same batch with its recorded `leader/qpos` (orig) and with `leader/qpos[:,8:15] + Δq30` (relab).
- Code sha: `replay_pair_v6.py` `80dbb35b…`; inputs manifest `57753ee8…`.
- v007 code is unchanged: `v007_env.py` `b059f108…`, `replay_v007.py` `7e684d77…`, `configs/v007_frozen.json` `380c55ac…`.

| criterion (pre-registered in the script docstring) | value | limit | pass |
|---|---|---|---|
| P1 median over demos of \|paired final block-1 shift − Δp\| | 0.792 mm | ≤ 0.7 mm | **no** |
| P2 median relabelled block-1 xy error to goal | 0.671 mm (orig 4.28 mm) | ≤ 1.5 mm | yes |
| P3 \|mean relabelled block-1 signed xy error\| | 0.478 mm; mean (0.39, −0.28) mm, orig (2.39, 3.19) mm | ≤ 1.0 mm | yes |
| P4 hold-window tracking of q_obs + Δq: median RMS residual / median β | 0.50 mrad (bound 1.16 mrad) / 0.977 | ≤ 0.1·RMS(Δq), β ∈ [0.9, 1.1] | yes |

- Per-demo \|shift − Δp\|: 0.79, 0.97, 0.42, 0.49, 1.42, 0.15, 1.13, 0.80, 1.06, 0.53 mm.
- Second block (reported only): median xy error 1.53 → 1.32 mm.
- 5 mm / 5° task success: 10/10 orig and 10/10 relab.

**Verdict.** The precheck has not passed. `precheck_result.json` on Aliyun says `passed: false`, so `run_e6.sh train` refuses with exit 6. This was tested with a fake free `nvidia-smi`; no run directory was created. Launching E6 anyway needs an explicit `E6_SKIP_PRECHECK=1`. That decision belongs to the main session and the user and was not taken here.

The criterion wording has a second reading: the norm of the componentwise median shift minus the componentwise median Δp. That reading gives 0.45 mm. It was not the pre-registered implementation, so it is reported here only.

### Post-hoc diagnostics (what the 0.79 mm consists of)

These were run after the verdict.

**Null pair `null_e6_v1`.** 17:18:48–17:25:42 UTC, one Isaac process, GPU0. Both slots get identical recorded commands.
- Batch 0 (000001, 000002) is bit-identical across slots.
- Later batches are not: the settled block-1 shift has median 0.27 mm and max 2.67 mm (000003); block 2 has median 0.55 mm and max 3.95 mm.
- At r − 3 the hand (FK of replayed q) agrees to 0.0015 mm median. The airborne block agrees to 0.06 mm median (max 0.38 mm).
- The nondeterminism therefore enters mostly at touchdown and release. The paired measurement has its own noise floor of about 0.3 mm median with a heavy tail.
- Added 18:30 UTC from the same files: batch 0 is noise-free in both runs.
  - In `pair_e6_v1` the orig and relab slots of 000001 and 000002 diverge exactly at the ramp start (frames 690 and 709 = r − 58).
  - Their P1 values are 0.79 and 0.97 mm, so both exceed 0.7 mm. Replay noise alone therefore does not explain the P1 failure.
  - 000001: the in-hand shift is within 0.31 mm of Δp. The original block then slides 0.81 mm between r and rest, while the relabelled, centred block slides 0.05 mm. That slide makes up the rest.
  - 000002: the shortfall is in-hand (0.62 mm at r − 3).
  - A determinism-controlled re-run (one batch per process) is therefore not expected to pass P1 and was not run.

**Decomposition of `pair_e6_v1` block 1.**

| quantity | median or mean |
|---|---|
| FK(cmd + Δq) − FK(cmd) vs Δp (the label itself) | 0.024 mm median |
| replayed hand shift vs Δp, r − 3 frames (block 9 mm above rest) | 0.43 mm median; mean vector (+0.37, −0.18) mm; LS gain 0.98 |
| block shift vs hand shift while airborne (r − 3) | 0.07 mm median |
| added by touchdown and release | 0.34 mm median |
| final shift: LS gain on Δp; mean residual vector; SD | 1.03; (+0.15, −0.25) mm; (0.73, 0.43) mm |

**Reading.**
- The labels and the state rewrite do what they should: the command is exact, β is 0.98, and the block follows the hand.
- The PD-controlled back arm realises the shifted command with a consistent ~0.37 mm shortfall in world x. A closed-loop policy that outputs the relabelled commands goes through the same controller, so this shortfall would also appear in closed loop.
- On top of that comes touchdown/release scatter, part of which is replay nondeterminism.
- On average the block-1 landing moves by Δp (gain 1.03; mean residual 0.30 mm).

Any compensation, such as an x gain, would be tuning labels to the replica's controller response. It was not done and would need a separate decision.

Files:
- AutoDL `e6_replay/results/{pair_e6_v1,null_e6_v1}/` (npz, summary, precheck, decomposition) and `e6_replay/logs/`.
- Aliyun `e6/diag/{pair,null}_e6_v1/` (copies plus `fk_decomposition.json`).
- Local `results/*_{pair,null}_e6_v1.json`.

## PENDING_GPU

- **E6 GPU smoke/preflight: nothing pending.** It ran and passed at 18:21–18:23 UTC, outside the GPU4 gate (see the incident above).
  - If the main session wants it repeated under the proper gate, run this command on Aliyun once `precision_20261019/GPU4_OPEN` exists.
  - It is foreground and takes about 2.5 min wall. It holds `gpu4.lock`, uses `PREALLOCATE=false` and `MEM_FRACTION=0.9`, and writes `e6/preflight_<tag>.json`:

  ```
  sh /nvme4/tower-challenge-training/evaluation/precision_20261019/e6/run_e6.sh preflight 4 2026-10-31T00:00:00Z
  ```
- **E6 training: pending a decision, then GPU0–3.** The precheck failed P1, so `run_e6.sh train` exits 6.
  - If the main session or the user decides to train anyway, run on Aliyun with a free GPU0–3. E1 took 2.56 h; the deadline argument is a stop time.
  - Launch command:

  ```
  E6_SKIP_PRECHECK=1 sh /nvme4/tower-challenge-training/evaluation/precision_20261019/e6/run_e6.sh train <0|1|2|3> pi05v6_G_events_relabel_s42_cont7500_lr5e6_<YYYYMMDD> <ISO deadline, e.g. 2026-10-21T12:00:00Z>
  ```
  - The log goes to `e6/logs/<name>.log` and the run to `comparison/runs/<name>/`. Its `config.json` has an `e6` block.
  - The offline gate in the plan applies on the relabelled validation labels:
    - the first-block release command shifts by ≥ 60 % of Δp;
    - the second-block shift is ≤ 0.5 mm.
  - After that comes v007 in E5 mode.
