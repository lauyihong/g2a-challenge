---
name: official-eval-unavailable-use-local-sim
description: TOWER 官网评测可用但只给结果和视频；已有 ACT 与 G15000events-hold100 两条完整结果；官网结果用来校准本地仿真，模型在官网评测跑完前不能下线
metadata:
  node_type: memory
  type: project
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-19T05:17:22.347Z
---

当前状态（2026-10-15，以官网 Evaluations 页截图为准）：
- 官网评测已经能跑。ACT 10/10 evaluated；A15000 只被接受 4/10，6 条 unfinished；Y30000 提交过两次，都是 0/10 failed。
- Y 失败的原因：10-14 07:08 UTC 我们把 Y 下线了（停服务、删权重），官网 15:06 UTC 才开始跑 Y，网关连后端被拒绝。
- 主办方的仿真不开放，用户只能看到每条的关键统计和抽样视频。
- 历史：10-13 用户曾说官网测不了，先只做本地。这条已经过时。

**Why:** 官方闭环结果是唯一的真值，但很稀缺：每队最多 6 个同时排队或运行；每条约 15–16 分钟，其中每步约 6.5 秒耗在官方仿真加隧道上传。两套本地仿真对模型排序的结论还相互矛盾，只有官网结果能判断该信哪一套。

**How to apply:**
- 官网注册、Check、排队、Retry 都由用户本人操作（网页或 [[tower-submit-cli]] 加 `--execute`）。我负责排查、自检端点、解读结果，不代为提交。
- 2026-10-15 G15000events-hold100 已评完（TSR 0、GSR 1.0、PSR 0.1、LHPR 0.55）：抓取全成，放置几乎全失败；10 条都在 57–76 秒后完全静止，剩余时间没用上。ACT 为 GSR 0.65、PSR 0.05、LHPR 0.35，到 210 秒都在动。官网结果和视频用 [[tower-submit-cli]] 拉取，在 official_results/。
- **2026-10-19 首次 TSR > 0**：
  - E1+hold camfix：TSR 0.30、PSR 0.45、LHPR 0.725。
  - E2+hold camfix：TSR 0.10、PSR 0.50、LHPR 0.75。
  - 两者 GSR 都是 1.00，ODR 都是 0。
  - E1 与 v007 的 3 种子预测吻合（PSR 0.52、TSR 0.19），说明 v007 可信。
  - 结果文件在 official_results/result-E1hc.json 和 result-E2hc.json。结果里的 episode id 与录像的 attempt_id 对不上，要对应到具体录像只能逐条看。
- 有官网评测在排队或运行时：对应模型服务不得下线；网关不得重启（`enable_public_route*.py` 会重启网关）。
- 每次官网出结果后，请用户提供逐条统计和抽样视频。拿去和 Isaac 复刻、MuJoCo 的同模型结果对照，用来判断本地仿真的保真度。
- 提交用的 URL 见 [[task32-official-endpoint-urls]]；本地第二评测环境见 [[calibrated-env-allowed-as-second-eval]]。
