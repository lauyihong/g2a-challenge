# TOWER / G2A Challenge 交接文档（Codex → Claude Code）

交接时间：2026-10-13 00:25 America/New_York
来源：Codex 会话「g2a挑战讨论」（研究讨论线程）+ 本目录 PROJECT_LOG.md（执行线程的权威记录）。
本文件只总结与指引；事实以 PROJECT_LOG.md 与服务器权威记录为准。冲突时以较新的、有证据的记录为准。

---

## 0. 接手后第一件事

1. 阅读 `AGENTS.md`（协作硬性约束）和 `PROJECT_LOG.md`（尤其 2026-10-12 之后各节）。
2. 验证服务器连接（只读）：
   ```powershell
   ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" -o BatchMode=yes root@101.132.253.253 "hostname; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; df -h /nvme4; systemctl --no-pager --type=service --state=running | grep -i tower"
   ```
3. 读服务器权威记录：`/nvme4/tower-challenge-training/comparison/PROJECT_LOG.md`、
   `/nvme4/tower-challenge-training/evaluation/policy_only_20261012/RESEARCH_NOTES.md`、同目录 `REPORT.md`。
4. 向用户汇报当前实时状态，**等待用户排任务**，不要自行启动训练或修改服务。

## 1. 硬性约束（摘自 AGENTS.md + 用户口头要求）

- 始终中文回复。完成阶段后更新 PROJECT_LOG.md（状态与证据）。
- 不写入/输出 API key、VNC 密码、SSH 私钥内容；只记录路径。
- 不覆盖服务器上其他项目。新训练工作目录：`/nvme4/tower-challenge-training`。
- 保持 hold endpoint、VNC :1、现有 ACT/π0.5 公网接口（GPU0/1）与报告服务运行；不要停止未知进程。
- **环境固定，只改 policy**：禁止为提高成绩修改模拟器控制器、动力学、摩擦、接触、物理频率、几何、相机或成功阈值。评测时 policy 不得读取示范后续动作/状态/物体位姿/任务阶段。允许改权重、推理、chunk 调度、版本化的动作后处理。
- 官网注册、检查、排队由用户本人手动操作；不代为提交、不购买资源、不向第三方上传数据/权重。
- 接口自检 ≠ 仿真成绩；本地 MuJoCo 代理成绩 ≠ 官方成绩；离线 RMSE ≠ 成功率。

## 2. 比赛要点（已核实）

- 官网 https://actiongapworkshop.github.io/challenge.html ；仓库 https://github.com/yqi19/corl_challenge ；数据 https://huggingface.co/datasets/tower-benchmark/TOWER-SimData ；提交站 https://challenge.tower-benchmark.com/
- 六任务：Task1 Tower Transfer、Task2 Cross Tower Transfer、Task3 Vertical Stacking，各 2 层/3 层。
- 评价：主指标 Task Success Rate；排名草案 = 六任务成功率平均 → 平均进度 → 更少非目标积木扰动 → 更早提交。另有 Grasp/Place 成功率等诊断指标。
- 时限：每 episode 210 秒仿真时间，每任务 10 个 episode（来自用户提交页截图）；推理期间仿真暂停；单次推理 60 秒无响应即失败；接口检查报告须 24h 内；截止 2026-10-31 AoE。
- **线上新协议**（官网 Actions 页，已浏览器核实）：16 维绝对动作，每次执行 H=1..16 步，10 或 30 Hz。旧 GitHub 的 18 维/固定 16 步不再适用。升降轴在 benchmark 不执行。
- 数据：331 条示范，30Hz，约 9.1 小时，225 GiB；Task1 两变体约占一半帧数（需任务平衡采样）。完整 evaluator/runtime 未公开。

## 3. 资源

- 本机：Windows，RTX 4080 Super 16GB。
- 阿里云：`root@101.132.253.253`，私钥 `C:\Users\arche\.ssh\aliyun_tower_deploy`；8×H20（~95.6GiB），Alibaba Cloud Linux 3，Python 3.11.13 并行安装；/nvme4 余量有限（以实时 df 为准）。
- 报告 GUI：SSH 端口转发后 `http://127.0.0.1:16007/`（simulation.html、chunk_diagnostics.html、policy_only.html、validation_actions.html）。VNC :2 经 `-L 15902:127.0.0.1:5902`。

## 4. 当前进度（截至 2026-10-12 晚）

- 离线：ACT、DP、π0.5 LoRA、π0.5 全量（step1750）均完成；全量 π0.5 与冻结 ACT(seed43) 为两个候选，已适配官网新接口并部署公网端点（GPU0/1）。
- 本地 MuJoCo 代理闭环（服务器 `evaluation/simulation`、`policy_only_20261012`）：固定环境下两候选**有效抓取 0、完整堆叠 0**。修改控制器得到的抓取结果已撤回。
- 关键诊断：
  - ACT 相邻 chunk 方向互相抵消约 99%（π 约 85%），夹爪在原地徘徊；
  - 录制图像 vs 渲染图像存在视觉域差，同状态下预测明显变差；
  - 51 个开合过渡窗口（11%）贡献约 61% 夹爪误差，闭爪时机普遍偏晚；
  - 当前训练与代理环境仍为 10Hz/16 步；30Hz 不能靠改 dt 冒充。
- 研究建议的下一步：先审计动作语义与 30→10Hz 时间对齐、视觉域差、抓取局部精度，再决定针对性训练；或用官网对两个候选各跑一轮 Task3-2 拿官方闭环证据（需用户手动提交）。

## 5. 研究讨论中已形成的路线判断

- 模型：ACT / 标准 DP / 预训练 VLA 同条件闭环竞争；若加更大基座首选 OpenVLA-OFT 7B，其次 RDT2-FM，GR00T N1.7 为不同预训练路线对照。
- 先追求限时内完整成功率 → 减少扰动/重试 → 最后速度。
- 记忆、阶段检测、成功检测、几何辅助：等闭环失败证据指向时再加；不要一次引入多个模块。
- 不用最低 validation loss 自动选 checkpoint；每任务 10 episode 时 1 次成功 = 10 个百分点，注意方差。

## 6. 本地重要文件

`PROJECT_LOG.md`、`AGENTS.md`、`closed_loop_20261012/`（新协议适配 tower_current_adapter.py、PREPARATION_REPORT.md）、`PI05_FULL_ACCEPTANCE_REPORT.md`、`discussion_20261012/`（9 页验证动作分析 PDF）、`submission/`（私密连接单，已 gitignore，勿外传）。
