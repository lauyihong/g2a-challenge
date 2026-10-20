---
name: placement-precision-plan-20261019
description: "10-19 placement-precision plan (E5 deterministic inference, E6 relabel, AUX-src, E4-PC, pose dev set); what the user approved and the evaluation rule now in force"
metadata:
  node_type: memory
  type: project
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-19T06:31:34.876Z
---

The plan is in `PLACEMENT_PRECISION_PLAN_20261019.md` at the repo root. The approvals are recorded in AGENTS.md under "补充批准：放置精度实验（2026-10-19 用户批准）".

**User decisions, 2026-10-19**
- **E5:** zero1, plus mean8 as its control. Start now.
- **GPU5 headroom:** usable for E5 offline, diagnostics, and v007 eval servers. GPU0–4 are reserved for MT v2. GPU6/7 hold production.
- **E6:** both items approved: rewriting action labels, and the matching state[:,8:15] shift. Train split only. Declare both in the method note.
- **Pose-only dev set:** build it, as a separate manifest, frozen before batch 1.
- **Batch 1 cards:** E6, AUX-src, and E4-PC. E4-PC runs only if the attention census supports it. The user left card 4 unassigned.

**Why:**
- Error decomposition: seed is about 25% of xy MSE; systematic error (label bias plus scene) is about 69%.
- The first-block bias is inherited from the demos at (2.13, 3.21) mm. The second-block bias arises in closed loop.
- In the demos the arm state fixes the release xy from about 5 s before release. The image only carries extra mm-level information at t_r−7.5…−5.5 s and t_g−4.5…−2.5 s. This explains why E2/E2b/E4 failed.

**How to apply:**
- Evaluate every new candidate in E5 mode.
- Primary metric: scene-paired mean 3D error, plus the candidate's pre-registered mechanism metric. PSR@5 is a non-inferiority check only (≥ −2/42).
- Never select on seed 0.
- Every candidate starts from G42@15000 with data seed 42.
- Demo statistics come from split['train'] (40) only. Never read the 8 test demos; a 10-19 diagnostic once did.

Related: [[v007-replica-calibrated]], [[official-eval-unavailable-use-local-sim]]

**GPU allocation update (2026-10-19, user):**
- GPU4 runs the precision trainings E6 and AUX first. The MT v2 control run starts on GPU4 after them.
- MT v2 main keeps GPU0–3 and has priority: launch it as soon as its preflight passes.
- The legacy e2h was retired (unit stopped, weights kept). The free memory on GPU7 is for the E5 v007 eval servers. e2hc on GPU7 stays untouched.
