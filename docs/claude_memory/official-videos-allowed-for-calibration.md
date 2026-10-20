---
name: official-videos-allowed-for-calibration
description: "2026-10-20 the user relaxed AGENTS exception 4, citing the organisers - official eval videos/results may be used to calibrate the local sim and diagnose failures, \"as long as the strategy is not explicitly exposed\""
metadata:
  node_type: memory
  type: project
  originSessionId: 1f4011b9-c3db-4f6c-9762-b855b4bf12cc
  modified: 2026-10-20T00:36:20.585Z
---

On 2026-10-20 the user wrote: "AGENTS.md 第 4 条明确禁止用官网录像和成绩反推场景参数。这个是可以的 不要明文暴露策略即可 来自组委会的说明".

The 2026-10-17 exception 4 used to forbid using official videos, gateway logs or results to infer official scene layouts or parameters for training or model selection. That ban is now lifted. Official videos and results may be used for:
- calibrating the local sim (rendering, physical behaviour, perturbation types and ranges);
- diagnosing failures;
- guiding data generation.

The condition is "不要明文暴露策略". My working reading is that the delivered policy must not hard-code test-case-specific logic, such as recognising a scene and looking up a scripted response. **This reading is still unconfirmed with the user.**

**Why:** the user is relaying an organiser clarification, so it overrides our stricter self-imposed rule.

**How to apply:**
- Calibration and diagnosis from official videos are fine.
- Still keep the frozen v007 evaluation env unchanged; build any calibrated env as a separate, versioned env.
- Never read the test split.
- The delivered policy still reads only official observations.
- The declaration duty in exception 5 still applies; the user decides the wording.
- The amendment is recorded at the end of AGENTS.md. Older records and verifier notes that call official-video use "prohibited" are superseded.

Related: [[official-eval-unavailable-use-local-sim]], [[v007-replica-calibrated]], [[placement-precision-plan-20261019]]
