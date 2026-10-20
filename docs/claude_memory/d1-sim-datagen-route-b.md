---
name: d1-sim-datagen-route-b
description: "2026-10-20 user chose route B (sim teacher data D1 + one DAgger round, no RL in delivery) and the rebuilt render profile for generated data; where the D1 code and runs live"
metadata:
  node_type: memory
  type: project
  originSessionId: 1f4011b9-c3db-4f6c-9762-b855b4bf12cc
  modified: 2026-10-20T02:43:23.072Z
---

User decisions made on 2026-10-20 in the RL/environment conversation:
- 01:46 UTC, "不需要对比了 直接用这个就行": generated data and RL use `rebuilt_wood_ao_off_preview_v1`. The frozen v007 evaluation environment is unchanged.
- ~01:50 UTC, "选B，D1现在开工写代码": route B.
  - Before the deadline, AutoDL mainly runs D1, the privileged-teacher demonstrations.
  - One DAgger round runs if F1 passes its gates by 10-24.
  - RLinf PPO is not on the delivery path; it stays Codex's task.
- The user also said this conversation discusses only RL and the environment.

**Why:** the official failures are mm-level placement errors, and E1 cannot generate positives in shifted scenes. A scripted teacher in v007 covers that, while RL throughput and fidelity do not.

**How to apply:**
- Code is in `sim_datagen_20261020/`, with the same directory name on AutoDL (`tower_sim/`) and on Aliyun (`evaluation/`).
  - Isaac jobs go through `run_gen.sh`, which uses its own `datagen.lock`. Physics-only jobs may run beside evaluations; rendering jobs refuse when ≥2 GPU processes are running.
  - Scenes are `train_rand_v1`: 319 frozen, MANIFEST 0f441f71, seeds 920000+, train bases only.
- Still pending user approval: DART noise, the AutoDL→Aliyun data transfer, and the pass-2 rendering of the real data.
- Key findings:
  - The I3 rebuild is physics-neutral: replays are bit-identical.
  - The pre-place gate is harmful because of tracking lag, so it is OFF.
  - Pilot keep rate is 11/16 at ≤2 mm, with block-1 median 0.47 mm.

Related: [[placement-precision-plan-20261019]], [[official-videos-allowed-for-calibration]], [[rented-sim-server-autodl]], [[v007-replica-calibrated]]
