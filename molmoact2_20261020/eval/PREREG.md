# MolmoAct2-E1 ("MOLMO"): pre-registered mechanism metric and adoption rule

- Registered: 2026-10-20, about 17:00 UTC, by the molmo_eval task (Claude). It was written before training finished
  and before any closed-loop (v007) or official result of any MolmoAct2 checkpoint existed.
- Results seen at registration time: only the offline parity replay of checkpoint 002000 on the 7 validation demos
  (eval/parity/002000/). That replay measures action error, not placement.
- Rules applied: AGENTS.md, 2026-10-19 supplementary approval item 2 (E5 mode is the default evaluation mode; the
  primary metric is the E5-mode scene-paired mean 3D error plus a pre-registered mechanism metric; PSR@5 is only a
  non-inferiority check, at most 2/42 below the control; v007 seed 0 is not used for selection), and
  PLACEMENT_PRECISION_PLAN_20261019.md.
- Status: a proposal by the assistant, not a user decision. The thresholds below are fixed from this point. Changing
  them after MOLMO results exist would void the registration.
- Mechanical evaluation: `eval/prereg_verdict.py` holds the same constants as this file.
- All numbers are v007 local-replica results, not official scores.

## 1. What is compared

| | Candidate MOLMO | Control E1 |
|---|---|---|
| Model | run `molmo_e1_lora_b16_s42_20261020`, **final checkpoint 006000**. Fixed in advance; checkpoints 002000/004000 are not candidates. | `pi05v3_G_events_s42_cont7500_lr5e6_20261015` final |
| Server | `serve/serve_molmo.py`, camfix, done-hold 100 | `serve_v6.py`, camfix, done-hold 100 |
| Inference (E5 mode) | **mean8** | mean8 |
| Serving dtype | chosen by the parity gate (`eval/parity/002000/PARITY_REPORT.md`; default fp32-amp, the training numerics) | JAX default |
| Nominal tags (v007 validation scenes, 7 per seed) | `cl_MOLMO_mean8_official_s0`, `_s42`, `_s43` | `cl_E1_mean8_official_s0`, `_s42`, `_s43` |
| Pose dev-set tag (frozen manifest e96fb204…, 21 scenes, seed 42) | `dev_MOLMO_mean8_s42` | `dev_E1_mean8_s42` |

The environment is the frozen v007 with official image orientation and unchanged runners. The queue is in `eval/v007/`.

Analysis command (read-only; base E1; selection seeds 42 and 43):

```
ssh <AutoDL> '/root/autodl-tmp/envs/isaacsim62/bin/python -I - --cand MOLMO --mech MOLMO=none --print-json' \
  < precision_20261019/analysis/compare_v007.py > compare_MOLMO.out
python3 -I -B eval/prereg_verdict.py compare_MOLMO.out
```

E1 mean8 reference values, from `precision_20261019/analysis/results/compare_E6_AUX_partial_20261020T1642Z.txt`, E1
block complete:
- Nominal, all 3 seeds: PSR5 31/42, PSR10 40/42, TSR 10/21.
- Nominal, selection seeds 42/43: PSR5 21/28.
- Dev set: PSR5 18/42. The shifted class is the weakest at 4/14.
- Dev-set source-following slope: block 1 is 0.767 (95% CI 0.68–0.86); block 2 is 0.902 (95% CI 0.86–0.96).

## 2. Mechanism metric (registered for MOLMO)

**Hypothesis.** MolmoAct2 should locate the source block from the cameras better than E1, for two reasons:
- each view is fed at native 640×480 and resized to 378×378, where E1 used 224×224;
- the VLM was pretrained for spatial grounding.

If so, the grasp follows the actual source block instead of a memorised position.

**Metric.** The source-following slope, as defined in `compare_v007.py` (the AUX family):
- Per block, the OLS slope of the block's in-hand y offset at lift on the block's pre-grasp source y, both in world
  coordinates and mm.
- Lift t0 is the first frame where the block z has risen more than 15 mm. The pre-grasp frame is t0 − 10.
- The in-hand offset is the block position minus the FK back-gripper centre at t0.
- A slope of 0 means the grasp re-centres fully on the block. A slope of 1 means the grasp ignores the block's
  displacement.

**Set.** The pose dev set (`block1:dev_all`, `block2:dev_all`). It has 21 scenes, which are the bootstrap clusters,
and seed 42. Source y sd is about 6 mm there, against about 1.2–1.6 mm on the nominal scenes, so the slope is
resolved.

**Statistic.** The paired difference slope(MOLMO) − slope(E1) on the same scenes, with a 95% cluster-bootstrap CI
(B = 4000, as in the script).

**Pass (A3).** Both conditions must hold:
- the point difference is ≤ −0.10 for both blocks;
- for at least one block, the 95% CI of the difference lies entirely below 0.

**Reported only.** The same slopes on the nominal selection seeds, the dev shifted class, latency, and block-1 mean
signed world y.

## 3. Adoption rule ("ADOPT" replaces E1 as the Task3-2 candidate)

All five conditions must hold. All four tags of each set must be complete; a queue `_try2` retry counts.

- **A1, primary.** The scene-paired mean 3D placement error difference (MOLMO − E1), over both blocks, must be
  **≤ −0.5 mm** (point estimate; the 90% CI is reported).
  - The set is the pooled selection set `selection_pooled_nominal+dev`: 28 units, one unit per scene.
  - The 7 nominal scenes use seeds 42/43; each unit is the mean over 2 seeds × 2 blocks.
  - The 21 dev scenes use seed 42; each unit is the mean over 2 blocks.
- **A2, no nominal regression.** On the nominal selection set alone (seeds 42/43, 7 units), the same difference must
  be ≤ +0.5 mm (point).
- **A3, mechanism.** As defined in section 2.
- **A4, PSR5 non-inferiority (veto).** On nominal seeds 0/42/43, MOLMO PSR5 must be ≥ E1 − 2, that is
  **≥ 29/42** (E1 mean8 has 31/42).
- **A5, safety (veto).**
  - Nominal grasp success must be 42/42.
  - Nominal PSR10 must be ≥ 40/42 (≥ 0.95).
  - Every episode must complete.

**STOP the MolmoAct2 line** (return the GPU) if any of the following happens:
- A1 ≥ +1.0 mm, meaning clearly worse;
- A4 fails;
- A5 fails.

**KEEP_E1** applies in every other case. E1 stays the candidate, and the MOLMO result is recorded as inconclusive.
Any further MolmoAct2 training or evaluation round needs a new user decision.

## 4. Seed 0 and other exclusions

- Seed 0 never enters selection. It is excluded from A1–A3, from every choice among MolmoAct2 variants (checkpoint,
  dtype, mode), and from any ranking.
- Seed-0 results appear in only two places:
  - they are reported separately;
  - they enter the A4 and A5 vetoes. That follows the registered "−2/42" rule, which counts 3 seeds. A veto can only
    block adoption, never favour MOLMO.
  - If the user reads AGENTS item 2 as excluding seed 0 from the vetoes too, the fallback is A4′: on seeds 42/43,
    MOLMO PSR5 ≥ E1 − 2 (E1 has 21/28). The assistant asks the user to confirm which reading applies.
- Never used for this decision:
  - official-site results or videos;
  - the test split (8 Task3-2 demos, or any multitask test episode);
  - the checkpoint-002000 parity numbers, which only gate whether serving is correct.
- No re-runs to "improve" a seed. Only the queue's single start-up segfault retry (`_try2`) is allowed.

## 5. What is fixed and what may still change

- **Fixed:**
  - checkpoint 006000, mean8, done-hold 100, camfix;
  - the tags and seeds;
  - the analysis script (`compare_v007.py`, unchanged) and `prereg_verdict.py`;
  - all thresholds above.
- **Decided by the parity gate before launch:** the serving dtype (fp32-amp unless the gate fails). This is recorded
  in `eval/parity/002000/PARITY_REPORT.md` before the chain starts.
- **If the main session evaluates a second MOLMO variant** (for example bf16 or checkpoint 004000):
  - only the variant named here (006000, the gate's dtype) is the registered candidate;
  - other variants are exploratory, labelled as such, and may not replace it without a new registration made before
    their results are seen.
