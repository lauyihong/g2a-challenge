---
name: v007-replica-calibrated
description: "The v007 Isaac replica, fed the official raw camera orientation, reproduces the official behaviour of A, G42+hold and ACT; the user chose it on 2026-10-16 as the local evaluation environment"
metadata:
  node_type: memory
  type: project
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-18T00:39:42.825Z
---

On 2026-10-16 the user chose v007 as the local evaluation environment (decision relayed by the peer session). v007 runs Isaac 5.1 on the AutoDL server and is owned by the peer session "Isaac环境配置与RL训练". Results live under `/root/autodl-tmp/tower_sim/v007/results/`. Each model is run on 7 validation nominal scenes, seed 0, 210 s, fed the official raw orientation.

**Calibration against the official runs**
- A15000 as delivered matches the official gateway logs point by point: release times, 5 closes after the 2nd release, first empty close at about 72 s, and continuous motion until 210 s.
- G42+hold reproduces the official run: GSR 1.00, low PSR, still after about 60 s.
- ACT also matches.
- One mismatch: the final back-gripper width.

**v007 results (PSR at 5/10 mm, LHPR)**

| Model | PSR 5 mm | PSR 10 mm | LHPR |
|---|---|---|---|
| E1+hold camfix | 0.50 | 1.00 | 0.75 |
| E2+hold camfix | 0.29 | 1.00 | 0.64 |
| E3+hold camfix | 0.29 | 0.86 | 0.64 |
| MT30000 camfix, Task1–3 multitask, no hold (2026-10-17) | 0.07 | 0.86 | 0.54 |
| E2+hold as delivered | 0.14 | 0.93 | 0.57 |
| G42+hold | 0.00 | 0.50 | 0.50 |
| A15000 | 0.00 | 0.29 | 0.50 |
| A15000 camfix | 0.00 | 0.36 | 0.50 |

**3-seed paired run (2026-10-18, seeds 0/42/43, 21 episodes and 42 placements per model)**

| Model | PSR 5 mm | PSR 10 mm | LHPR |
|---|---|---|---|
| E1+hold camfix | 0.52 | 0.98 | 0.76 |
| E4 (place-loss weighting) | 0.48 | 0.98 | 0.74 |
| E2b (place-only sampling) | 0.36 | 0.86 | 0.68 |

- E4 shows no difference from E1 (xy p=0.65).
- E2b is worse than E1 (xy Wilcoxon p=0.013).
- Per-seed 5 mm PSR swings between 0.14 and 0.79, so never rank candidates on a single seed.

GSR is 1.00 everywhere. Each group has only 14 placements, and RTX render noise of about 0.01 in actions from step 0 means small gaps are not significant.

**v006 vs v007:** v006 (dataset orientation, 22 pairs) ranked E2 clearly above E1 at 5 mm. v007 does not. Prefer v007 for anything that is compared with the official runs.

**How to apply:**
- When a new candidate needs evaluating, start an eval-only endpoint on a free Aliyun GPU (GPU6 is ours) on a 9240+ port and tunnel it to an AutoDL port from 18800 upward. Use a camfix endpoint: serve_v4 for events models, or rot_proxy in front of the server for others.
- Tell the peer session the port, policy_id and identity, and coordinate GPU use with it: at most 2 Isaac processes on the machine.
- Never point v007 at a production endpoint.

Related: [[official-camera-orientation-task13]], [[rented-sim-server-autodl]], [[calibrated-env-allowed-as-second-eval]]

**Where placements fail (per-block reanalysis, 2026-10-19)**
- Failures are almost entirely xy position errors of 5–8 mm. Angle error is about 1°, and the 10 mm PSR is about 1.0.
- target_mapping[0], source_l2_center, is the block placed **first**.
  - E1: the first-placed block passes 9/21 (median xy error 5.7 mm); the second-placed block passes 13/21 (3.9 mm).
  - E1 bias in the goal frame: about (−3.3, −0.3) mm for the first block and (+1.7, +3.2) mm for the second, each with roughly 3 mm sd.
  - Every model shows a z offset of −1.0 mm (first block) and −2.2 mm (second block).
- The official E1/E2 videos agree: 18/20 stacks look fine by eye. The only gross failures are E1 r07, where the second block stood on edge beside the stack, and E2 r05, where the top block is rotated.
