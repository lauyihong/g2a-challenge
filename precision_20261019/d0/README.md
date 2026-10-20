# D0: image-swap gain g (reusable gate tool)

Component D0 of `PLACEMENT_PRECISION_PLAN_20261019.md`. It measures how much a checkpoint's predicted actions follow
image content on **pre-convergence** frames, under the deterministic `zero1` inference
(`sample_actions(num_steps=1, noise=0)`).

- The zero1 call is implemented locally in `d0_swap.py`. D0 does not depend on the E5 component; E5's dump is used
  only, optionally, as a cross-check.
- Everything here is offline on recorded demonstrations. **It is not a closed-loop result.**

Server directory: `/nvme4/tower-challenge-training/evaluation/precision_20261019/d0/`. The local folder
`precision_20261019/d0/` mirrors the code, this README and the small reports (`results/*`, dump `.json` and manifests).
Dumps (`dumps/*.npz`, about 8 MB each), labels `.npz` and the JAX cache stay on the server.

## Results

Validation is the 7 held-out demos, which are also the v007 scenes. Full tables are in `results/d0_E1_E3_G42.md` and
`.json`. Values are g pooled over both blocks and both world axes, with 95% demo-level cluster-bootstrap CIs.
g = slope of the chunk-end FK change on the donor-minus-recipient regressor.

| model | window | all cameras | back_wrist only | left_wrist only | left_back only | expert (recorded) |
|---|---|---|---|---|---|---|
| E1 | approach (on d src) | +0.12 [-0.03, +0.21] | +0.10 [+0.01, +0.15] | +0.00 [-0.03, +0.04] | +0.01 [-0.05, +0.05] | +1.02 [+0.82, +1.26] |
| E3 (SF) | approach (on d src) | +0.15 [+0.03, +0.23] | +0.14 [+0.04, +0.23] | +0.00 [-0.02, +0.02] | +0.02 [+0.00, +0.03] | same |
| G42-final | approach (on d src) | +0.13 [-0.05, +0.24] | +0.09 [-0.02, +0.17] | +0.01 [-0.00, +0.03] | +0.02 [-0.04, +0.07] | same |
| E1 | transport (on d goal) | -0.03 [-0.24, +0.23] | +0.00 [-0.13, +0.20] | +0.00 [-0.11, +0.10] | +0.00 [-0.03, +0.06] | +0.90 [+0.54, +1.24] |
| E3 (SF) | transport (on d goal) | -0.00 [-0.15, +0.24] | +0.01 [-0.07, +0.11] | -0.02 [-0.13, +0.09] | -0.01 [-0.04, +0.03] | same |
| G42-final | transport (on d goal) | +0.04 [-0.13, +0.29] | +0.03 [-0.14, +0.26] | -0.01 [-0.05, +0.04] | -0.01 [-0.04, +0.04] | same |

The `none` variant gives g = 0 by construction. Its measured noise floor (same inputs in another batch order) is
0.0 mm for every model, over 308 validation and 352 train_ref inputs each.

**Reading** (offline; mechanisms, not success rates):

1. **Images alone move the chunk end little.**
   - On approach frames, swapping all three cameras moves the chunk end by about 0.12-0.15 per mm of source-block
     difference. The expert reference is about 1.0.
   - Nearly all of that comes from `back_wrist`. The static `left_back` camera and `left_wrist` add about 0.
2. **Most of the following goes through the state.** With image and state changing together (`model_consistent`:
   the model's own unswapped predictions across the same pairs), the approach slope on d src is 0.62 [0.35, 1.12] (E1),
   0.61 [0.34, 1.09] (E3) and 0.54 [0.28, 0.93] (G42). So most of the source following goes through the arm state, or
   through image and state together, and not through the image alone.
3. **No goal following through images during transport.**
   - g on d goal is about 0 ± 0.2 for all models; the expert reference is 0.90.
   - The goal xy varies by only about 1 mm (SD) across the validation demos, so this window resolves little.
     In the official scenes the target base is fixed anyway.
4. **E3 (Spatial-Forcing alignment) does not follow images more than E1.** Paired dg vs E1 on
   `validation|approach|both|all` is +0.03 [-0.05, +0.13], and G42-final vs E1 is +0.01 [-0.04, +0.05]. This matches
   the closed-loop finding that E3 gained nothing.
5. **The models react to the arm's appearance in the swapped image.** The slope on d tcp (the arm-pose difference
   the donor's images show) is negative, -0.05 to -0.08 on approach. A mismatch between the arm seen in the image and
   the state is corrected in the opposite direction, as a relative visual servo would do.
6. **Per block** (validation, approach, all cameras; partial coefficient on d src with d goal and d tcp controlled):
   - Block 1 y: E1 +0.38 [+0.09, +0.50], E3 +0.42 [+0.17, +0.80], G42 +0.35 [-0.07, +0.52].
   - Block 2 is not resolved; for example E1 y gives +0.20 [-0.59, +0.87]. At block 2's approach the arm pose differs by
     8-9 mm (SD) across demos at the same phase, while the source block differs by only 1.7-1.9 mm, so the d tcp
     confound swamps it.
   - The AUX target (block 2 source-y following) therefore cannot be gated precisely on the natural demo jitter. Use
     the pooled gate below, and for block 2 use the pose dev set (8-15 mm shifts) or the closed-loop slope from the
     plan.
7. **train_ref gives the same picture.** On the 8 train demos (reference only, trained on), approach g with all
   cameras is 0.19-0.27.

**Gate** (plan section 1, AUX/E4-PC): `validation | approach | both blocks | all`, g >= 0.4 and paired dg vs E1 >= 0.3.

| model | g pooled [95% CI] | dg vs E1 [95% CI] | pass (point) | pass (CI lower bounds) |
|---|---|---|---|---|
| E1 (reference) | +0.12 [-0.03, +0.21] | - | - | - |
| E3 | +0.15 [+0.03, +0.23] | +0.03 [-0.05, +0.13] | fail | fail |
| G42-final | +0.13 [-0.05, +0.24] | +0.01 [-0.04, +0.05] | fail | fail |

The paired CI half-width is about 0.05-0.10, so a real AUX gain of +0.3 is resolvable.

## Method

### Frames

For each demo, each placed block (1 = `source_l2_center`, placed first; 2 = `source_l1_center`) and each delta on a
0.2 s grid (labels are built on 0.1 s), D0 takes the 10 Hz prepared frame nearest to `t_event - delta`.

- **approach**: delta 2.5-4.5 s before the block's last `grasp_center_verified`. Primary regressor: d source xy.
- **transport**: delta 5.5-7.5 s before the block's last `released`. Primary regressor: d goal xy (`target_mapping`).
  In every train and validation demo the release comes 15.1-17.2 s after the grasp, so these frames are mid-carry.

These are the windows where, in the demos, the image carries mm information that the arm state does not. The verifier
(wf_51949181, `verify:aux-attention`) measured that the state already fixes the grasp xy from about t_g-2 s
(R² 0.75-1.0) and the release xy from about t_r-5 s (R² 0.87-1.0).

### Why release-frame swaps are invalid (verifier note)

On the last request before release, the recipient's state already encodes its own goal, and the donor's back_wrist
always shows an aligned block (the demos are always aligned there). A correct relative visual servo would give g≈0
there, so "expert ≈ 1" is not a valid reference.

- `d0_labels.py` refuses any window that reaches post-convergence frames (approach < t_g-2.0 s, transport < t_r-5.0 s).
- With `--allow-post-convergence` such a window can still be built, but every output labels it diagnostic-only.

### Pairs and swap variants

Pairs are ordered (recipient r, donor d), d ≠ r, within one evaluation set, with the same block, window and delta.
Each pair is phase-aligned on the donor's own event.

- The recipient keeps its state, its gripper-event phase features (`pi05_v3_phase.episode_features`, in the run's
  mode) and the prompt. The default prompt is the official track instruction, which is what serve_v4 receives.
- Swap variants say which camera slots come from the donor: `all`, `back_wrist`, `left_wrist`, and the extra
  `left_back` (the static third-person camera).
- `none` is the recipient's own images. It is the reference: dFK is identically 0.
- `none_repeat` is the same inputs again, in reverse batch order. It gives the numerical noise floor.

### Measurement and estimators

- **dFK** = the proxy FK of the chunk end (16th action) under the swap, minus the same under `none`. FK uses MuJoCo
  `scene.mjb`, back-gripper centre, world frame, mm.
- **g** = the through-origin slope `sum(dFK_a·dR_a)/sum(dR_a²)`, per world axis and pooled over x and y.
- **simple**: the same one-regressor slope on each of d src, d goal and d tcp, for both windows. So slopes on both
  d source xy and d goal xy are reported everywhere.
- **partial**: per-axis OLS without intercept of dFK on [d src, d goal, d tcp] (approach) or [d goal, d inhand, d tcp]
  (transport).
- **CIs**: 95%, from a demonstration-level two-way cluster bootstrap with 2000 draws. A draw resamples demos, and every
  ordered pair of distinct draws gets weight m_r·m_d. The draws are shared across models, so `paired_vs_reference`
  gives paired differences, with 90% and 95% CIs.
- **References from the same pairs**:
  - `expert`: the recorded commands' chunk end.
  - `model_consistent`: the model's unswapped predictions.

### Gate and evaluation sets

- **Gate** (`d0_analyze.py --gate-set/--gate-window/--gate-block/--gate-variant/--gate-min/--gate-margin`): reported on
  the point estimate (`pass_point`) and, more strictly, on the 95% CI lower bounds (`pass_ci`).
- **Sets**: `validation` is the 7 validation demos, the held-out evaluation. `train_ref` is 8 train demos,
  `split['train'][::5]`, reference only.
- **Test split**: never opened. Every file open goes through `d0_common.Split`, which raises on a test episode. The
  lists of opened episodes are recorded in every output.

## Files

| file | what |
|---|---|
| `d0_common.py` | constants, windows, `Split` guard, manifest helper |
| `d0_labels.py` | CPU (simulation venv): `labels/d0_labels_v1.{npz,json,sha256.json}` for the 40 train + 7 validation demos |
| `d0_swap.py` | GPU (openpi venv): loader (any run dir; `best`, `final` or an integer step), zero1, swap jobs → `dumps/<tag>.{npz,json,sha256.json,params_sha256.json}`; `--parity` (stored V3Predictor sample), `--e5-check` (E5 zero1 dump) |
| `d0_analyze.py` | CPU (simulation venv): FK, g, simple and partial slopes, bootstrap, expert / model_consistent / noise floor, gate → `results/<name>.{json,md,sha256.json}` |
| `d0_check_run.py` | CPU (openpi venv, no JAX): static check that a run/checkpoint is loadable by `d0_swap.py` (use before spending GPU on AUX / E4-PC) |
| `d0_selftest.py` | CPU self-tests: split guard, no-test audit of labels and dumps, estimators on synthetic data, post-convergence guard |
| `run_d0.sh` | runner: `labels`, `swap RUN CKPT [args]`, `analyze DUMPS -- [args]`, `default` (E1, E3, G42-final, then the joint analysis), `pending` (E5 cross-check + E4, then the joint analysis) |
| `results/d0_E1_E3_G42.{md,json,sha256.json}` | the results above |
| `dumps/*.json`, `dumps/*.sha256.json` | per-model dump metadata and manifests (the `.npz` stay on the server) |
| `labels/d0_labels_v1.{json,sha256.json}` | label metadata and manifest (the `.npz` stays on the server) |

## How to run (Aliyun)

```bash
cd /nvme4/tower-challenge-training/evaluation/precision_20261019/d0
./run_d0.sh labels                       # once; already built (labels/d0_labels_v1.*)
/nvme4/tower-challenge-training/comparison/vendor/openpi/.venv/bin/python -I d0_check_run.py RUN CKPT   # CPU, before GPU
./run_d0.sh swap RUN CKPT --variants all,back_wrist,left_wrist,left_back --parity
#   RUN: name under comparison/runs or an absolute run directory (config.json, pi_normalization.npz,
#        checkpoints/<step>/params, <best|final>_metrics.json); CKPT: best | final | <step>, e.g. 2500 for the AUX gate
./run_d0.sh analyze dumps/pi05v3_G_events_s42_cont7500_lr5e6_20261015__final.npz dumps/<RUN>__<CKPT>.npz \
    -- --reference pi05v3_G_events_s42_cont7500_lr5e6_20261015__final --out results/d0_<NAME>
#   gate options (defaults shown): --gate-set validation --gate-window approach --gate-block both
#                                  --gate-variant all --gate-min 0.4 --gate-margin 0.3
/nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python -I d0_selftest.py --dumps dumps/*.npz
```

**GPU policy** (rules of 2026-10-19 18:15 UTC). It is enforced by `run_d0.sh` and asserted again in `d0_swap.py`
before JAX is imported.

- D0 uses GPU4 only, and only once `precision_20261019/GPU4_OPEN` exists.
- Each job holds `flock precision_20261019/gpu4.lock`, with `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.25` and `--xla_gpu_enable_triton_gemm=false`, and is wrapped in `timeout`.
- A job is refused unless GPU4 has >= 25 GiB free.
- GPU2, GPU5, GPU6 and GPU7 are always refused.
- GPU0, GPU1 and GPU3 are refused unless the main session sets `D0_ALLOW_GPU0_3=yes-main-session` after MT v2 has
  released them, and then only when that GPU has no compute process.

**Cost.**

- On GPU5, an H20 shared with the MT test server, the loop ran at about 26.9 inputs/s at batch 16.
- One checkpoint (stride 0.2 s, 4 swap variants, validation + train_ref) is 18,568 inputs: about 11.5 min of GPU loop
  plus about 20 s of loading.
- With `--sets validation`, about 5 min.
- The analysis is CPU only, about 40 s for three dumps.

**AUX / E4-PC usage.**

1. Run `d0_check_run.py`, then `swap` on the new checkpoint.
2. Run `analyze` on it together with the E1 dump, with `--reference` set to E1.
3. Read the `## Gate` section, then the `partial` coefficient on d src (d tcp controlled), the `back_wrist` variant and
   the per-block rows.

## PENDING_GPU

The previous attempt queued two GPU jobs on GPU5, which were stopped on purpose at the 18:15 UTC policy change:

- the E5 zero1 cross-check;
- the E4 swap.

Neither has run. Once `GPU4_OPEN` exists, one command runs both in the background (about 14 GPU-min in total), then
the joint analysis on CPU:

```bash
cd /nvme4/tower-challenge-training/evaluation/precision_20261019/d0 && ./run_d0.sh pending   # log: logs/pending.log
```

Equivalent individual commands:

```bash
cd /nvme4/tower-challenge-training/evaluation/precision_20261019/d0
# 1) zero1 cross-check vs the E5 component's B=1 zero1 (140 validation windows) + a 64-job smoke (about 1 min)
./run_d0.sh swap pi05v3_G_events_s42_cont7500_lr5e6_20261015 final --sets validation --limit 64 \
    --e5-check ../e5/offline/e5_dump_pi05v3_G_events_s42_cont7500_lr5e6_20261015__final.npz \
    --tag e5check_E1 --out-dir scratch --no-hash-params
# 2) E4 (place-loss) full swap (about 12 min)
./run_d0.sh swap pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017 final --variants all,back_wrist,left_wrist,left_back --parity
# 3) joint analysis (CPU, about 1 min)
./run_d0.sh analyze dumps/pi05v3_G_events_s42_cont7500_lr5e6_20261015__final.npz dumps/pi05v5_G_events_sf_s42_cont7500_lr5e6_20261015__final.npz \
    dumps/pi05v3_G_events_s42_20261014__final.npz dumps/pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017__final.npz \
    -- --reference pi05v3_G_events_s42_cont7500_lr5e6_20261015__final --out results/d0_E1_E3_G42_E4 --cross-check-json scratch/e5check_E1.json
```

The `--e5-check` code path has not been executed yet. Expect `max_abs_rad` near 0, but not necessarily bitwise
equality: E5 calls with B=1 and D0 with B=16 padded batches.

## How it was verified

| check | evidence |
|---|---|
| Self-tests | `d0_selftest.py --dumps dumps/*.npz`: 17/17 SELFTEST_PASS, `failures=0` (`logs/selftest_20261019T18.log`). Covers the split guard (24/24 test-episode refusals, unknown episode refused), labels and the 3 dumps opening no test episode, estimators recovering a known slope 0.7 (0.695 [0.68, 0.72]) and partials (0.699 / 0.004 / 0.192 for 0.7 / 0 / 0.2), and the post-convergence window guard. |
| Determinism | First batch repeated bitwise in every swap run. `none_repeat` (all 660 recipient inputs per model, reverse batch order) gives 0.0 mm max \|dFK\|. |
| Parity with the serving predictor | For G42-final, D0's loader, observation path and de-normalisation reproduce a stored V3Predictor `sample10` chunk (sampling_offline dump, episode 46 frame 237) bitwise (max_abs 0.0 rad). E1 and E3 have no stored dump (skipped). |
| Reproducible analysis | Re-running `d0_analyze.py` on the same dumps reproduced `results/d0_E1_E3_G42.{md,json}` byte-identically (`cmp` against the earlier test output). |
| GPU-policy refusals (2026-10-19 18:20 UTC) | `run_d0.sh` refused GPU4 without `GPU4_OPEN`, GPU5, GPU2 and GPU1 (exit 3). `d0_swap.py` raised AssertionError for `CUDA_VISIBLE_DEVICES` 5, 4 (no sentinel), 7 and 2 before importing JAX. |
| Run compatibility | `d0_check_run.py` returned D0_RUN_OK for E1, E3 (best), G42@15000 and E4 final, and D0_RUN_BAD for a missing step (G42@2500). |
| Split hygiene | Labels open the 40 train + 7 validation demos. Each dump opens the 7 validation + 8 train_ref demos (15). The test split is never opened, and its count is recorded as 0 in every json. |

Manifests: `labels/d0_labels_v1.sha256.json`, `dumps/<tag>.sha256.json` (+ `.params_sha256.json`, the per-file sha256
of the checkpoint), `results/d0_E1_E3_G42.sha256.json`.

GPU time used: about 36 GPU-min on GPU5 before the policy change (64-job smoke 29 s, then 3 × about 712 s). No GPU
since.
