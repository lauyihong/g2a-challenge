# PREREG_T4S：T4 推程计数阶段输入（mt_phase-t4s1）——离线门槛、训练与本地评测（t4-discussion-20261025）

在离线门槛对全部示范运行之前写定并冻结。所有本地数字都是复刻里的代理分数，不是官方成绩。

## 0. 背景与授权

- 用户 2026-10-26 04:3xZ 批准（原话）：“批准，按方案 A（推程计数）开始第 0 步：写特征模块、CPU 测试、离线门槛和预登记。训练用 4 卡还是 2 卡等第 0 步完成后再定。”
- 动机：T4 v2（无阶段输入）在复刻里 0/12（eval_latest_20261025/t4/RESULTS_T4.md）。4-2 推完第 1 块后跳过第 2 块；4-3 带出下层块。Task4 夹爪全程闭合，基于夹爪事件的阶段计数（mt_phase-1/2/3）不起作用。
- 本文件只覆盖第 0 步的门槛，以及第 1、2 步的固定规则。第 1 步（GPU 训练）用几张卡、何时开始，由用户在第 0 步完成后决定；第 3 步（端点、路由、官网提交）另行征得用户同意。

## 1. 特征（t45_20261023/mt_phase_t4.py，VERSION mt_phase-t4s1）

定义以模块 docstring 为准，要点：
- 只读策略自己已执行的手臂关节指令（左 0–6，后 8–14），用固定的机器人模型运动链（kin_t4/nero_{left,back}_chain.json，sha256 写死在模块里）算工具点，再投影到推送方向（左 +x、后 +y）。
- 每只臂一个滞回状态机：比锚点（空闲时的最低点）前进超过 0.12 m 进入外推；从峰值退回超过 0.12 m 计完成一推。
- 特征为 `[since/1800*2−1, strokes_left/6*2−1, strokes_back/3*2−1]`。服务端同步规则与 mt_phase-3 的 EpisodeHistory 相同。
- 写模块之前看过的数据（如实登记）：train 划分里每个变体前 2 条示范的指令工具路径和推送分段（共 4 条），用来定推送方向和阈值。validation 示范没有看过。

## 2. 离线门槛（第 0 步，gate_strokes_t4.py）

范围：prepared30_t4（protocol 010b19e9…）每个变体全部 44 条 train 和 6 条 validation 示范，共 100 条。

真值只用于门槛，不进模型：RAX 低维导出（rax_policy_20261024/out/lowdim，同一批示范的 leader/qpos、sim/active_block、sim/block_poses）。

| 门 | 判据 |
|---|---|
| G0 对齐 | 训练用的 actions[:, :16] 与导出的指令逐位相同；升降柱指令全为 0 |
| G1 计数 | 每只臂最终推数 = 示范中这只臂的推送次数。一个推送 = 一段 sim/active_block；推送臂 = 指令工具点在这一段里移动的那只臂 |
| G2 时刻 | 每次推送恰好完成一推，顺序和臂都对。完成时刻 c 落在该推送分段内，且晚于被推块中心水平位移首次超过 20 mm 的帧，即块离台之后计数才加一 |
| G3 余量 | 阈值换成 0.06 m（一半）和 0.18 m（1.5 倍）时，事件序列（时刻、臂）完全不变 |
| G4 流式 | EpisodeHistory 按随机长度（1–16，rng 20261026）的 chunk 喂入，每次同步后的特征都等于 episode_features 的对应行，异常数 0；逐条推入的参考实现在每条示范 5 个位置上也相等；特征都在 [−1, 1] 内 |
| G5 运动学 | 每条示范每只臂随机取 200 条指令，Chain.tool 与 rax kin2.Arm.fk 之差 ≤ 1e-12 m |

**通过规则**：100/100 条示范全部门都通过。任何一条不过就不开训，把失败的示范和原因报给用户。门槛不过时不调阈值重试；若要改规则，必须另写补充预登记，并在新的、未看过的数据上重验，而 Task4 没有这样的数据，所以实际上就是停下来。

**与之前口头计划的差别（如实登记）**：给用户的计划里写的是“≥99% 的帧计数正确”。写模块时发现，计数在推杆退回途中才加一，比块离台晚 1–3 s，而逐帧比对的真值没有自然的定义（以离台为准，每推都有几秒“错帧”）。所以改为事件级判据 G1+G2（每推恰好计一次、顺序对、在离台之后、在下一推开始之前），这比逐帧判据更严。

## 3. 训练（第 1 步，用户定卡数后执行）

- run：`pi05t45n30pt_t4s1_strokes_mt2ptinit_s42_20261026`。
- 配方与 T4 v2（launch_t4v2_torch.sh）逐项相同，只有 `--phase-input none` 改成 `--phase-input strokes`：
  - `--tasks t4`，protocol data_protocol_n30_t4.json，norms norms_n30_t4.npz，加 `--norms-override norms_n30_t4_v2.npz --norms-override-dims 7,15`，`--eval-noise-per-task`；
  - batch 32、grad-accum 1、lr 2e-5→2e-6、warmup 100、eval 每 2000 步（4 窗口）、final 16 窗口、光照 0.5、seed 42、fp32_autocast、resume 每 6000 步；
  - 起点 pytorch/mt2_stage2_19200_pt（MT2 stage-2 final 的 PyTorch 转换），共 16,800 步。
- 4 卡（GPU0–3，每卡 8）或 2 卡（GPU2,3，每卡 16），global batch 都是 32。卡数不改变配方。
- 开训前：CPU 测试（trainer 的 phase_parity 用 strokes 通过；dummy 模型 4 步跑通）和 GPU preflight 都通过。

## 4. 本地评测（第 2 步）

- 检查点：**best**，按训练器预先约定的规则（mean normalized active MSE 最低）。final 不评，除非用户另行要求，且单独报告。
- 服务：新的评测服务文件，只在 T4 v2 的服务路径上加 strokes 特征（每次请求先 sync(step_index)，再算特征；返回后 returned(chunk)）；mean8，identity 朝向，官方 30 Hz track，16 行；仅 127.0.0.1，不加路由。
- 闭环之前先做离线服务检查：回复有限、在界内；验证窗口的 nMSE 与训练器 best_full 同量级；用一条 validation 示范的指令流经真实服务路径回放，服务端特征与 episode_features 逐行相等。
- 环境与场景：与 PREREG_T4（eval_latest_20261025/t4，sha e7983d24…）完全相同。
  - v007t4（not_replay_validated），runner rehearse/closed_loop_t4.py 不改，reset seed 0，210 s，envs 3。
  - 每个变体 6 个 validation 标称场景：4-2 为 episode_000080/081/093/097/105/111，4-3 为 episode_000024/025/037/041/049/055。
  - 这个 runner 基于 v007 的 Sim，不是 Isaac Lab DirectRLEnv，不受 10-26 rax-t5 发现的多局自动重置缺陷影响。每局仍检查关节和方块没有跳变。
- 指标：
  - 主指标：t4_proxy_v0 每局成功，每个变体 k/6。
  - 次要指标：v0b 成功、按序推出块数、倒塔、完成时间、首个失败点。
  - 机理指标：4-2 跳过第 2 推的局数（T4 v2 为 push_failed@1 ×5）；每局服务端记录的推数特征轨迹。
- 对照：T4 v2 和 RAX v3 在同一 12 个场景上的已有结果（eval_latest_20261025/t4/results），不重跑。
- **进入第 3 步（起端点、交给用户决定是否上官网）的条件，两条都要满足**：
  1. 至少一个变体 v0 成功 ≥ 3/6；
  2. 该变体的按序推出块数 ≥ T4 v2 的 2 倍（4-2 ≥ 14/36，4-3 ≥ 42/54）。
  - 不满足就不起端点，报告结果和机理。
- 固定规则：第一局开始后不改环境、场景、runner、计分器、模型和服务。崩溃的局按相同设置重跑一次并报告，其余不重跑。

## 5. 不做的事

不碰冻结的 v007 / v007t4 文件、T5 续训、eval-latest 的评测服务、官网端点、网关和路由；不读 test 划分（Task4 没有 test）。示范的方块位姿只用于门槛 G2 和评测计分，不进模型。
