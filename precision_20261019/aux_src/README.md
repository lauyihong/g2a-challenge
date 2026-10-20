# AUX-src: SF-motivated auxiliary supervision on the action expert (2026-10-19)

Plan: `PLACEMENT_PRECISION_PLAN_20261019.md`, rank 3 (AUX-src). Approval: AGENTS.md, 2026-10-17 exception item 2
(simulator poses as training-time teacher labels only; never shipped) and the 2026-10-19 supplement.
Server directory: `/nvme4/tower-challenge-training/evaluation/precision_20261019/aux/` (B = training root).
Local mirror: `precision_20261019/aux/` (code + small reports only).

**Status:** code, labels, ridge baseline, gate script, compatibility checker and launcher are written and tested.
**No training run has been launched.** The real run is launched later by the main session on a free GPU0-3 card.
See "Verification" for what has actually been run.

## What it does

The run uses E1's recipe exactly:
- trainer: `comparison_pi05_v3.py`, copied into `train_aux.py`;
- initialisation and data: G42@15000 init, data seed 42, batch 8, events counters;
- schedule: 7500 steps, lr 5e-6 decaying to 5e-7, warmup 100, validation every 500 steps, best_and_final checkpoints.

The trainer adds the following, during training only:

- **Head** on the action expert output `suffix_out[:, -16:]` (pi0.py 209-212; 16 tokens x 1024, the input of
  `action_out_proj`):
  - architecture, applied per token: LayerNorm(1024) -> Dense(1024, 256) -> GELU(erf) -> Dense(256, 3) = (dx, dy, dyaw) of the SOURCE block;
  - supervision: all 16 tokens get the frame's label; the evaluation prediction is the token mean;
  - storage: a separate pytree with its own AdamW (lr 1e-4, b1 .9, b2 .95, eps 1e-8, wd 1e-10, warmup 100, cosine to 1e-5), never in the openpi TrainState;
  - pre-fit: 500 steps on the frozen G42@15000 (lr 1e-4, batch 8).
- **Head input pass, without x_t leakage:** the aux batch goes through the computation of the first step of
  `sample_actions(noise=0, num_steps=1)`, i.e. a prefix pass building the KV cache, then the suffix at t = 1 with x_t = 0
  (the E5 'zero1' operating point). The training x_t = t*noise + (1-t)*actions contains future commands and never
  reaches the head. The CPU test checks this pass against `sample_actions(noise=0, num_steps=1)`: exact equality.
- **Loss:** Huber(delta 1) on normalised labels.
  - Model gradient: grad(L_action + beta * L_aux).
  - Head gradient: grad_head(L_aux), unweighted, via a stop-gradient split (`aux_jax.split_aux_losses`).
  - Deviation from `sf_jax.sf_train_step`, which gives its projector weight * grad. With Adam the update is the same up to eps.
    Unlike SF, the head also learns at beta = 0, so a beta = 0 run is E1 plus a probe that follows E1's features.
  - At beta == 0 (static), the aux term is not part of the model loss at all.
  - L_action uses E1's batch and E1's rng, unchanged. The aux batch (4 labelled train frames per step) has its own numpy and jax
    RNG streams, so E1's sampler is untouched.
- **beta:** ONE number, calibrated once after the pre-fit (`--aux-beta auto`):
  - rule: beta = target * rms||g_action|| / rms||g_aux|| over 4 fixed calibration batches;
  - shared set: **all parameters except action_out_proj**. That is the only parameter L_aux cannot reach; `sf_jax.shared_mask` does not fit here;
  - target: 0.35 (allowed 0.2-0.5, asserted).
- **Not shipped:**
  - `save_inference_params` refuses any tree whose keys differ from the model's own parameter keys;
  - the head is saved apart in `RUN/aux_head/{prefit,best,step2500,final}.npz`;
  - checkpoints have E1's format, and `check_ckpt_compat.py` loads them through serve_v4 / serve_v6.
- **Recipe guard:** `--aux-compare-run E1` asserts:
  - every hyperparameter in CONTROL_KEYS equals E1's config.json;
  - pi_normalization equals E1's bitwise;
  - the step-1 action loss equals E1's logged step-1 loss (`run_aux.sh train` passes `--step1-rtol 1e-4` and records `bit_identical`).

  It also applies a stop rule: stop if validation exceeds 2x E1's at the same step at two consecutive validations from step 1000.

## Labels (`labels/aux_src_labels_v2.{npz,json}`, manifest `labels/SHA256SUMS_v2`)

- **Source of the time and pose:**
  - t_grasp = the block's `close` phase event (sim events_json, cross-checked with task_phase/active_block);
  - frames = the 10 Hz prepared frames with t - t_grasp in [-4.5, -2.5] s, about 20 per block;
  - label = the block's world pose at that frame minus the train-split nominal pose: (dx, dy) in mm, world frame (fixed axes; y is the block's long axis); dyaw in degrees.
- **Splits:**
  - train: 40 episodes, 1625 frames, 80 block instances;
  - validation (the 7 v007 scenes, evaluation-only copy built with the train nominal and normaliser): 284 frames, 14 instances.
  - The **8 test episodes are never opened**. `aux_common.TestSplitGuard` wraps `h5py.File` and `numpy.load` process-wide; the labels build recorded 236 guard checks and none refused.
- **Normaliser (train only):**
  - mean ~0; SD (dx, dy, dyaw) = (1.683 mm, 1.611 mm, 0.5 deg floor; the raw yaw SD is 0.0086 deg, i.e. simulator noise).
  - v1 used the raw yaw SD, which would amplify noise about 60x. v1 is superseded and unused.
- **Label variation:**
  - The label is constant within a block instance: the block does not move during approach (within-instance SD 0).
  - So the validation R^2 rests on 14 distinct targets (SD 1.67 mm in y). Treat it as noisy.
- **Nominal poses:**
  - block 0 (source_l2_center, grasped first): (0.17410, -0.52478, z 0.0731) m, yaw -90.014 deg;
  - block 1 (source_l1_center): same xy, z 0.0440.

## Ridge baseline (`ridge/ridge_baseline.json`, manifest `ridge/SHA256SUMS`)

The baseline maps the 20 model state numbers (18 clipped normalised states + 2 events counters, exactly the policy's
state input) to the normalised label, on the same approach frames.
- Alpha is chosen per dimension by 5-fold episode-grouped CV on the train split.
- Validation R^2: dx -0.003, **dy -0.043**, dyaw -0.363. The state carries no information on the source offset during approach.
- Gate threshold for the head: R^2_y >= max(0.3, -0.043 + 0.2) = **0.3**.

## Gate at step 2500 (`gate_2500.py`, rule in `aux_common.GATE`)

- **Pass condition:** held-out validation approach frames, source y, pooled over both blocks; head R^2_y >= 0.3 AND >= ridge R^2_y + 0.2.
- **What the trainer does at step 2500:**
  - evaluates the head;
  - writes `RUN/gate_2500.json`;
  - keeps `checkpoints/2500/params` and `aux_head/step2500.npz`.
  - With `--aux-gate-action stop` it would end the run on failure. The default, `record`, does not.
- **Re-checking:**
  - `run_aux.sh gate RUN_DIR` re-applies the rule to the recorded value and checks label/ridge provenance (CPU);
  - `--recompute` recomputes R^2 from the step-2500 checkpoint and head on GPU5.
- **Exit codes:** 0 pass, 1 fail, 2 undecided.

## Files

| file | purpose |
|---|---|
| `aux_common.py` | test-split guard, label/window definition, R^2, ridge, gate rule, manifests (numpy/h5py only) |
| `build_aux_labels.py` | builds `labels/` (CPU; refuses to overwrite) |
| `ridge_baseline.py` | builds `ridge/` (CPU; refuses to overwrite) |
| `aux_jax.py` | head, zero-noise suffix pass, stop-gradient split, train step, pre-fit step, gradient norms / beta |
| `train_aux.py` | the trainer (copy of comparison_pi05_v3.py + AUX-src; TrainValData never opens test arrays) |
| `gate_2500.py` | step-2500 gate (record check on CPU, `--recompute` on GPU5) |
| `check_ckpt_compat.py` | checkpoint -> V3Predictor / serve_v4 / serve_v6 compatibility proof (GPU5) |
| `smoke_gpu5.py` | real-model smoke on GPU5 |
| `test_aux_cpu.py` | CPU tests: `numeric`, `model` (openpi dummy pi0.5), `trainer` (train_aux.py end to end, dummy model) |
| `run_aux.sh` | launcher (below) |
| `SHA256SUMS` | sha256 of the code files and this README |

## How to run (`run_aux.sh`, from anywhere on the server)

```
run_aux.sh cpu-tests [numeric model trainer]       # CPU
run_aux.sh smoke5                                  # GPU5 (flock gpu5.lock; >= 25 GiB free checked with the lock held)
run_aux.sh compat5 RUN_DIR final [--reference-run NAME]
run_aux.sh preflight GPU                           # 30 full steps on an idle GPU0-3 card, no checkpoint
run_aux.sh train GPU [NAME] [extra args]           # the real run, detached; refuses GPU4-7 and busy cards
run_aux.sh gate RUN_DIR [--recompute]
```

- `train` and `preflight`:
  - refuse any GPU other than 0-3;
  - refuse a card that has a compute process or >= 1 GiB in use;
  - use E1's environment (triton gemm off, default memory fraction 0.90);
  - run under `flock -n tmp/gpu<N>.lock` and `timeout 6 h`.
- Runs, logs and the XLA cache stay inside this directory (`runs/`, `logs/`, `jax-cache/`). They never go to comparison/runs or comparison/jax-cache.
- Expected cost: about 3.2-3.8 GPU·h (E1 took 2.56 h; the aux batch adds a second forward/backward on 4 frames).

## Verification

(filled in below from the result files; see `results/`)
