---
name: calibrated-env-allowed-as-second-eval
description: 2026-10-13 用户批准把 10 月 12 日的校准仿真环境作为第二评测环境（只读使用、不再调参），冻结环境仍是第一环境
metadata:
  node_type: memory
  type: project
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-13T07:39:03.894Z
---

2026-10-13 用户在计划提问中选择“允许，仅作第二环境”：`evaluation/simulation/controller_debug_20261012/calibrated_env.py`（960Hz + 用训练示范拟合的后臂控制器）可以用来评测策略的抓取与堆叠。

**Why:** 冻结环境里示范自己也抓不起木块（专家重放 0/8），没有它就无法在本地看抓取/堆叠；这版校准环境曾让 3 条验证示范的专家重放完成堆叠。

**How to apply:**
- 只读使用，不修改它的任何参数；用之前先用验证示范复核专家命令重放。
- 冻结环境（`policy_only_20261012/PROTOCOL.json` 指定的 5 个文件）仍是第一环境，不变。
- 校准环境的结果在报告里单独成列并标注，是否采信由用户看过复核证据后决定。
- 这不等于放开“可以调模拟器”：AGENTS.md 里禁止为提高成绩修改模拟器的规定仍然有效，任何新的环境改动都要先问用户。
- 相关：[[official-eval-unavailable-use-local-sim]]。
