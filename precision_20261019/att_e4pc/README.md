# ATT-census + E4-PC (2026-10-19)

Component 4 of `PLACEMENT_PRECISION_PLAN_20261019.md`. Server directory:
`/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc/` (`D` below). The local mirror holds the same
code, the frozen manifests and the small reports. Census `.npz` arrays and smoke run directories stay on the server.

Two parts:

* **(a) ATT-census** (diagnostic only). For each of the 18 layers it measures how much attention the 16
  action-expert (suffix) queries pay to each camera's 256 image tokens, the text tokens, the discretised-state
  tokens and the action tokens. The operating point is zero1: t = 1 with zero noise, one Euler step. Frames come
  from the 7 **validation** demos and are compared across three windows (block k = 1, 2):
  * approach: t_g−4.5…−2.5 s (pre-convergence)
  * transport: t_r−7.5…−5.5 s (pre-convergence)
  * place: t_r−2.5…0 s (post-convergence)

  The census covers E1, E3 and E4 (done), plus G42-final (pending, see PENDING_GPU).
* **(b) E4-PC trainer** (`train_e4pc.py`). It is E4 (`comparison_pi05_v5_placeloss.py`, imported, never edited,
  sha256-pinned) with W=3 moved from the place/release target steps to the pre-convergence frames (approach and
  transport, both blocks, **train split only**). The mask normaliser c is computed as in E4. The recipe is E1/E4 exactly:
  * init G42@15000, data seed 42
  * 7500 steps, batch 8
  * lr 5e-6 → 5e-7 (cosine, warmup 100)
  * events counters, uniform sampler (E1's batches)

**Decision rule (pre-registered):** train E4-PC only if E1's camera-attention share on approach frames is NOT
higher than on post-convergence (place) frames. **Outcome: do NOT train E4-PC** (see Results).

## GPU policy (2026-10-19 18:15 UTC)

GPU5 is now an official evaluation endpoint and is never used again. From that time all census and smoke GPU work
runs on **GPU4 only**, and only once the main session has created
`evaluation/precision_20261019/GPU4_OPEN`. It runs under `flock evaluation/precision_20261019/gpu4.lock` with no JAX
preallocation and Triton GEMM off:

* census and forward-only smokes: memory fraction 0.25, at least 25 GiB free
* real-optimizer smokes: memory fraction 0.9, at least 60 GiB free

E4-PC training itself may only use GPU0, 1, 3 or 4. GPU2 may belong to another project. The E1, E3 and E4 census
and the forward-only smokes ran on GPU5 under the previous rule. The earlier scripts are kept in
`code_rev1_gpu5_20261019/`. In the current scripts, only the device checks and the new `--smoke-real` mode differ.

## Files

| file | sha256 (prefix) | role |
|---|---|---|
| `pc_windows.py` | e6efa797 | Window definitions. Event anchors come from HDF5 `sim.attrs['events_json']` (last `grasp_center_verified` / `released` per block). Split lists come from `data_protocol.json`. **Test guard**: an audit hook plus a guarded `h5py.File` raise on any open of a path that names a test-split episode |
| `build_windows.py` | 3b4ca39d | Freezes `e4pc_windows_train.json` (train, 40 demos) and `census_frames_val.json` (validation, 7 demos, plus a timeline of every 5th frame), each with a `.sha256` |
| `e4pc_windows_train.json` | 065d2069 | Frozen E4-PC training-mask windows (train split only). This file defines a training label weight |
| `census_frames_val.json` | 3bfd45ab | Frozen census frame list (validation split only). This file defines the evaluation set |
| `census_attention.py` | 79341d4f | `CensusAttention`, a runtime subclass of `openpi.models.gemma.Attention`. The body is a verbatim copy, and gemma.py/pi0.py are sha256-pinned. In the kv-cache-reading (suffix) pass it exports the f32 softmax through the discarded cache slot. `patched()` rebinds `gemma.Attention` only while tracing. `zero1_core` / `zero1_census` are the zero1 forward and the per-group mass (einsum at HIGHEST precision) |
| `run_census.py`, `run_census.sh` | a446ddfc, 09d37f3d | Census for one run: GPU4 after GPU4_OPEN, under gpu4.lock, at least 25 GiB free, memory fraction 0.25, 30 min timeout, persistent compilation cache off. Writes `results/census_<L>.{json,npz}` (+ .sha256). The default label is G42 |
| `census_report.py` | 45d0b685 | Aggregates the census results and applies the decision rule. Adds a paired (episode, block) bootstrap CI, per-layer and per-camera numbers, and a prefix-normalised share. CPU only |
| `train_e4pc.py` | d8dc06b3 | The E4-PC trainer. Smoke modes are `--smoke-steps` (forward-only stand-in) and `--smoke-steps --smoke-real` (real optimizer path, redirected to `smoke/`, stopped before step 3) |
| `run_smoke.sh` | 209ef11a | GPU4 smokes. The default is `rw1 re4 rpc3` (real path); `w1 e4 pc3 w1nc e4nc` are forward-only |
| `run_e4pc.sh` | 6c506fff | Launcher for the MAIN session only. Accepts GPU0/1/3/4 and refuses a busy GPU or an active `tower-mt2-*` unit. **MT v2 has priority**: GPU0–3 need MT v2 main stage-2 `complete.json`, and GPU4 needs control stage-2 `complete.json`, unless `E4PC_MT2_PRIORITY_WAIVED=yes`. It also refuses unless `results/census_report.json` says `train_E4_PC: true` or `E4PC_CENSUS_OVERRIDE=yes` (explicit user decision). `preflight` mode runs 3 real-optimizer steps, then `check_preflight_e4pc.py` |
| `check_preflight_e4pc.py` | 7329d42f | After the preflight it checks that the settings equal E1's, that the **step-1 unweighted loss == E1 bitwise**, that the mask stats equal the CPU test, and that restore parity is < 1e-6 |
| `test_cpu.py` | 7ad0a9d6 | CPU tests: the guard, window re-derivation against the frozen manifests, patch bit-equality on a tiny gemma, key groups on real tokens, and the mask statistics |

## How to run

```sh
PY=/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
cd /nvme4/tower-challenge-training
# CPU tests (no GPU, ~15 s):
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu $PY $D/test_cpu.py
# Census report (CPU):
CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu $PY $D/census_report.py
# GPU work: see PENDING_GPU.
```

## Results

### (a) Census

Results are in `results/census_report.json`, sha256 df04a464 (E1+E3+E4). Each model covers 1559 validation frames:
approach 284, transport 284, place 354, plus the timeline.

The camera share is the attention mass of the 16 action queries on all 3 cameras' image tokens. It is taken as a
fraction of all keys, averaged over heads, queries, the 18 layers and the frames:

| model | approach | transport | place | approach − place, paired (14 episode×block) | layers A>P |
|---|---|---|---|---|---|
| E1 | 0.1851 | 0.1902 | 0.1685 | +0.0166, CI95 [+0.0126, +0.0206], 14/14 | 13/18 |
| E3 | 0.1628 | 0.1693 | 0.1596 | +0.0032, CI95 [−0.0008, +0.0071], 7/14 | 12/18 |
| E4 | 0.1893 | 0.1956 | 0.1721 | +0.0172, CI95 [+0.0131, +0.0213], 14/14 | 13/18 |
| G42-final | pending (GPU4) | | | | |

E1's per-camera breakdown, as approach / place:
* left_back (base_0_rgb): 0.0283 / 0.0211
* left_wrist: 0.0372 / 0.0405 (the only camera that is lower on approach)
* back_wrist (right_wrist_0_rgb): 0.1196 / 0.1069

The prefix-normalised share (cameras / (cameras + text + state)) for E1 is 0.2023 on approach and 0.1800 on place.

**Decision: E1 approach 0.1851 > place 0.1685, so `train_E4_PC = false`.** The result holds under every
robustness view: paired CI, 14/14 pairs, 13/18 layers, and the prefix-normalised share. G42-final is a reference only
and does not enter the rule.

Bit-equality (zero1 x_0, every batch, E1/E3/E4):
* (a) census (patched) == official `sample_actions(num_steps=1, noise=0)` unpatched: 195/195 batches
* (b) the replica unpatched == census: 195/195
* (c) official 10-step sampling inside vs outside the patch: 2/2
* (d) official zero1 inside vs outside the patch: 2/2

Sanity: the group masses sum to 1 within 8.3e-7, and the pad mass is 0. An earlier E1 run with the TF32 default
einsum summed only to within 3.7e-4. It is superseded and kept in `results/superseded_tf32_einsum/`.

### (b) E4-PC trainer

* Mask (CPU test, `results/test_cpu.json`, re-run 2026-10-19 18:2x UTC, ALL_PASSED):
  * anchor obs: 3253 of 22973 train windows carry weighted steps
  * step share 0.14160, c = 1.28320, weight share at W=3 0.33105
  * zero overlap with E4's place/release steps (E4's step share is 0.09881)
* Forward-only smokes (GPU5, before the policy change; `smoke/gpu5_forward_only_20261019T172305Z/`):
  * the normaliser arrays equal E1's and E4's bitwise
  * the settings equal E1's
  * the batch weight and c equal E4's bitwise (harness check with E4's mask)
  * the E4-PC c (1.2832020197623273) matches the CPU test within 2.4e-15
  * the host recomputation of the weighted loss matches within 2.9e-8
  * **The step-1 loss matches E1 only to 8.8e-7 relative, not bitwise.** The forward-only program is a different
    XLA program from the training step.
* The bitwise W=1 vs E1/E4 check needs the real optimizer path (`--smoke-real`, about 53 GB peak). It is
  **pending GPU4**. E4's own real-path preflight on 10-17 reached a relative difference of 0.0 against E1.

## PENDING_GPU

Nothing below has run yet: `GPU4_OPEN` did not appear within the 20-minute wait. Each script refuses to start
without `GPU4_OPEN`, takes `gpu4.lock`, checks free memory, and writes only inside `D`.

```sh
cd /nvme4/tower-challenge-training
D=/nvme4/tower-challenge-training/evaluation/precision_20261019/att_e4pc
# 1. G42-final census (~4 min on GPU4, mem fraction 0.25), then the report is regenerated automatically:
nohup timeout 9000 sh $D/run_census.sh G42 > $D/logs/run_census_G42.out 2>&1 &
# 2. Real-optimizer smokes (~3 x 3 min on GPU4, mem fraction 0.9, needs >= 60 GiB free):
#    rw1: W=1 steps 1-2 train_loss + grad_norm bitwise == E1; re4: E4 mask W=3 bitwise == E4;
#    rpc3: E4-PC mask, step-1 unweighted loss bitwise == E1, mask stats == CPU test.
nohup timeout 9000 sh $D/run_smoke.sh rw1 re4 rpc3 > $D/logs/run_smoke_real.out 2>&1 &
# Pass evidence: logs/smoke_<UTC>.log lines "E4PC_SMOKE ... verdict ... passed: true" and "smoke <mode> exit 0";
# reports smoke/smoke_{rw1,re4,rpc3}.json (+ .sha256), field verdict.passed.
```

E4-PC training (only on an explicit user override of the census decision, after MT v2 frees the GPU):
`E4PC_CENSUS_OVERRIDE=yes sh $D/run_e4pc.sh <0|1|3|4> <NAME> preflight` (must exit 0), then the same command without
`preflight` (7500 steps, nohup + timeout 8 h).

## Verification log

* Guard refusals, 2026-10-19 ~18:25 UTC, `logs/guard_tests_*.log`. Each case exited at the guard and created no GPU
  process and no run directory:
  * `run_e4pc.sh` on GPU 2, 5 and 6: rc 2
  * `run_e4pc.sh` on GPU4 against the census decision: rc 3
  * `run_e4pc.sh` with the override, against MT v2 priority on GPU 4 and 0: rc 3
  * `run_census.sh` and `run_smoke.sh` without GPU4_OPEN: rc 3
  * `train_e4pc.py` smoke on GPU5, smoke without GPU4_OPEN, real run on GPU2 and on GPU5: AssertionError
  * `run_census.py` on GPU5 and without GPU4_OPEN: AssertionError
* All sha256 manifests (frozen windows, census json/npz, report, CPU test) were re-verified against their `.sha256`
  files.
* Incident: the previous attempt's chained census (`E3 G42 E4`) started E4 on GPU5 at 18:13:34 UTC. That was 1.5
  min before the policy change. The job ran until about 18:17 UTC after its parent shell was stopped, finished
  normally, and released GPU5. No GPU5 job has been started since.
