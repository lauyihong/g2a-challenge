# 任务：Task4 进度、困难与方案讨论（t4-discussion-20261025）

- **任务 ID**：t4-discussion-20261025
- **负责端/会话**：Claude 桌面 Code 会话（e48b7283…），用户新开的 Task4 专题主对话。
- **接入共享协作机制**：开工前读了 AGENTS.md、docs/COLLABORATION.md、PROJECT_LOG.md 10-24～10-25 条目，以及 t45-20261023、rax-policy-20261024、rax-research-20261023、isaaclab-t45-20261024、eval-latest-t12345-20261025、full-replica-t12345-20261025、grip-state-cls-20261025 任务记录和 rax_policy_20261024/REPORT.md、eval_latest_20261025/t4/RESULTS_T4.md。
- **用户请求（2026-10-25，原话）**：“我要和你开一个新的main conversation 单独讨论Task4的进度， 困难以及我们的方案”
- **范围**：讨论与汇报。在用户明确排任务前只做只读检查；本记录中的方案都是**讨论提案，未批准**。
- **状态**：讨论中（2026-10-25 23:5x UTC 登记）。

## 现场核对（2026-10-25 23:51Z，Aliyun 只读）

- 在线的 Task4 后端：
  - RAX v3：tower-rax-t4-{2,3}i30-v3（9462/9463，CPU），active，NRestarts=0。公网路由 rax-t4-{2,3}i30-v3 自 10-24 20:38Z / 20:43Z 起在线。
  - T4 v2 final（16800）：tower-task45-t4-{2,3}n30pt（GPU5，9300/9301），10-25 22:25Z 起由协调会话启动（见服务器 deployment/task_t45_20261023/SERVE_NOTES.md §0a）。路由 pi05-t4-{2,3}n30pt 已在 routes.json，网关 22:30Z、23:04Z 两次重启。本条尚未写入 PROJECT_LOG。
  - RAX v1（9460/9461）无路由，仍在跑。
- **RAX v3 至今没有收到任何官网评测请求**：shim obslog（rax_policy_20261024/shim/serve/obslog/t4-{2,3}i30-v3.jsonl）里每个连接都是 requests=0、resets=0，连接时刻都与路由脚本探测或网关重启对得上（10-24 08:28Z、16:04Z、20:38Z、20:43Z，10-25 22:30Z、23:04Z）。
- 本地 official_results/ 里没有 Task4 结果。

## 接手记录
- 2026-10-25 23:5xZ：登记；只读核对如上；未改动任何服务、路由或文件（本记录除外）。
- 2026-10-26 00:xxZ：用户决定（原话）：“好，我先在官网提交 RAX v3 的 4-2 和 4-3（30 Hz 入口，每个变体单独一条）。提交后请你盯 obslog 确认请求到达，并准备好拿结果和本地 dev 预测逐局对照。”
  - 提交由用户本人在官网操作，本会话不碰网关、路由和 v3 两个单元。
  - 本会话本地起了一个只读轮询，每 60 s 经 ssh 读一次两个 v3 的 obslog 和单元状态；服务器上不留任何进程或文件。
  - 对照工具：`t4_official_compare_20261025/`（README、compare_official_t4.py、fetch_obslog.sh、local/ 本地逐局结果）。
    - v0b 重算在 AutoDL CPU 上执行（nice 19），只用自己的目录 `/root/autodl-tmp/tower_sim/t4_official_compare_20261025/`，不占 Isaac 槽，没改 rax 目录。
  - 本地预测（v3，10 局）：4-2 v0 期望 7.4（90% 区间 6–8）、v0b 7.9（6–9）；4-3 v0 5.8（4–7）、v0b 7.3（5–9）。
- 2026-10-26 04:3xZ：用户批准（原话）：“批准，按方案 A（推程计数）开始第 0 步：写特征模块、CPU 测试、离线门槛和预登记。训练用 4 卡还是 2 卡等第 0 步完成后再定。”
  - 范围：只做第 0 步，不占 GPU、不起 systemd 单元、不碰端点和路由。新代码放 `t45_20261023/`（本地）与 `$B/t45_20261023/`（Aliyun），对 train_t45.py / train_t45_torch.py 只做默认关闭的增量改动，不改已有 run 的行为。
  - 现场（04:14Z）：GPU2,3 为 tower-train-t5cpt（约 06:10Z 结束）；GPU0/1 为 eval-latest 的 T1–3 评测服务；GPU6 为 grip-state 的 tower-grip-t5ab-*；GPU4/5/7 为官网端点。
- 2026-10-26 05:2xZ：第 0 步完成，**离线门槛按冻结规则 FAIL**（G3 判据写错：要求换阈值后完成时刻逐帧不变，按定义不可能通过）。G0/G1/G2/G4/G5 均 100/100；事后诊断（post_hoc）显示阈值 0.06 / 0.18 m 下每推归属 100/100 不变；CPU 测试 PASS。详见 PROJECT_LOG 同时段条目。
  - 待用户决定：是否写补充预登记 AMEND1（G3 改为“每推归属不变”，在门槛结果之后写，属事后修正），并据此放行第 1 步；若放行，再定 4 卡（GPU0–3，需等 eval-latest 让出 GPU0/1，约 08:30Z）或 2 卡（GPU2,3，T5 续训约 06:00Z 结束后）。
  - 未占 GPU、未起单元、未碰端点与路由。服务器上新增 t45_20261023/{mt_phase_t4.py, gate_strokes_t4.py, diag_g3_strokes_t4.py, PREREG_T4S.md(.sha256), kin_t4/, tests/test_mt_phase_t4.py}，改动 train_t45.py、pytorch/train_t45_torch.py（备份 *.bak_20261026）。
- 2026-10-26 05:3xZ：用户批准（原话）：“批准写补充预登记 AMEND1：把 G3 改成‘阈值换成 0.06 / 0.18 m 时每一推的归属不变’，并如实注明是看过门槛结果后的事后修正。据此放行第 1 步，用 GPU2,3 两卡，T5 续训结束后先跑 GPU preflight，再开训。”
  - AMEND1 `t45_20261023/PREREG_T4S_AMEND1.md`（sha d1a0df61…，05:36:21Z 冻结，0444）。按 AMEND1，门槛 PASS。
  - 启动脚本 `t45_20261023/pytorch/launch_t4s_torch.sh`（run pi05t45n30pt_t4s1_strokes_mt2ptinit_s42_20261026，单元 tower-train-t4spt / -pf）；dry-run 与 launch_t4v2_torch.sh 逐项对比，只差 run 名、单元名和 phase input。
  - **资源冲突（待用户协调，未启动任何 GPU 作业）**：rax-t5-20261026 记录写明 T5 续训结束后用 GPU2/3 起 BC T5 评测服务（其 E2 / 5-2 对比）。05:35Z 现场 GPU6 已空（grip-state 05:23Z 停服务）。本会话不抢占，等用户决定。
- 2026-10-26 05:4xZ：用户决定（原话）：“可以。GPU2,3 给 T4 推程计数训练；rax-t5 的 BC T5 评测服务改用 GPU6。请你给 rax-t5 会话发消息说明这是我的决定，并登记到共享记录；T5 续训结束、GPU2,3 确认空出后先跑 preflight 再开训。”
  - 已给 rax-t5 会话（“Task5 进度与方案讨论”）发消息，并在 rax-t5-20261026.md 末尾追加了一条协调记录。
  - 下一步：等 tower-train-t5cpt 结束，确认 GPU2,3 全空（无计算进程、≤1 GiB），先跑 preflight `launch_t4s_torch.sh --preflight 3`（单元 tower-train-t4spt-pf），通过后 `launch_t4s_torch.sh`（tower-train-t4spt）。
- 2026-10-26 06:1xZ：rax-t5 会话回复确认改用 GPU6。T5 续训 06:00Z 结束；preflight tower-train-t4spt-pf passed（与 T4 v2 preflight 参数、冻结项、窗口数一致）；**06:05Z 开训 tower-train-t4spt**（GPU2,3，run pi05t45n30pt_t4s1_strokes_mt2ptinit_s42_20261026，16,800 步，约 3.5 s/步，预计约 22:30Z 完成）。config 记录 phase_input strokes / mt_phase-t4s1 / 模块 sha 23981d9b…。
  - 资源：Aliyun GPU2,3 由本任务占用到训练结束。下一步：best 检查点 → 评测服务与离线检查 → 12 个标称场景闭环（AutoDL 一个槽，届时再核对槽位）。
