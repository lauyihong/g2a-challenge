---
name: v007-official-config-replica-approved
description: 2026-10-15 用户批准按官方 HDF5 配置新建 Isaac 复刻环境 v007（只照抄、不拟合），开工前要先给出详细方案；本机只适合开发调试
metadata:
  type: project
---

2026-10-15 用户在聊天中说"可以，完全按照官方的配置做"，并要求开工前先详细解释要做什么、评估本机能否承担。

**Why:** v005/v006 的控制器参数是拟合出来的，和官方 HDF5 读回的 kp/kd 差一到两个数量级；渲染也没用官方设置。用户希望得到尽量复刻官方评测、之后能用来做 RL 训练的环境。

**How to apply:**
- v007 放在新目录，不改 v005/v006 及其结果。参数只从 HDF5 `sim.attrs` 照抄并逐项记录来源，不拿示范去拟合；官方没写的部分要列成"未知项"，并说明选了哪种解释。
- 官方运行时 stage 就是我们的 `assets/station/aliyun-rtx-training.usdz`（sha256 5c96b410… 完全一致）。v005/v006 加载的是 `station.usdz`。
- 验收沿用官方 `replay_comparison_json` 的容差：关节 0.01 rad、TCP 2 mm、木块 2 mm、姿态 1°。
- 本机配置为 RTX 4080 SUPER 16 GB、i9-14900F、32 GB 内存、Windows 11 Home，适合开 GUI 看场景和调单个环境。正式验收、批量评测和 RL 仍在 AutoDL 上做，见 [[rented-sim-server-autodl]]。
- 参数来源见 [[official-sim-config-in-hdf5]]。

**进度（2026-10-15 21:50 UTC）**：回放验收完成（手臂 RMSE 0.000088 rad，木块全程 ≤ 2 mm 为 6/7）；渲染验收未通过，卡在两件需要用户拍板的事上：
1. 容器缺 NGX，DLAA 不可用（6.2 也一样）。要么从 NVIDIA 下载 580.82.09 驱动包只抽出 NGX 库，要么接受没有 DLAA。
2. 官方运行时另加的环境光没有记录。要么用训练示范首帧标定，要么保持 stage 原样。

5.1 在这台服务器上踩过的坑（再次搭建时要注意）：
- 缺 libGLU/libXt 会导致 RTX 起不来。
- pip 默认装的 torch 不支持 Blackwell，要换成 cu128 版本。
- `suppressReadback=False` 时，张量接口只接受 CPU 数据。
- 要设置 `/physics/fabricEnabled=False`，物理结果才会写回 USD。
- Replicator 1.12 在仿真时间不前进时，`step` 会卡死。

同一台服务器上常有其他会话在跑 6.2 的评测，渲染测试要用 nice 19，并限制 CPU 核数。

**更新（2026-10-15 22:30 UTC）**：两项都已按用户批准完成：
- NGX 库已从官方 580.82.09 驱动包中抽出安装，DLAA 生效。
- 环境光用常见默认值、只在训练集上选定为白色 DomeLight 500，标注为非官方。

渲染验收：三路 SSIM 0.94–0.97，后腕运动中 0.78–0.89。冻结配置 sha256 380c55ac…。

DLAA 的坑：截图时仿真暂停，DLAA 会沿用旧画面。每次截图前先切到 FXAA 渲染 1 帧，清掉历史，再渲染 64 帧收敛。

**闭环校准（2026-10-16 05:00 UTC）**：按官方原始朝向喂图时，v007 在 7 条标称场景上复现了官网的结果模式。
- G-hold：GSR 1.0，5 mm 下几乎放不准，约 60 s 后静止（官网是 57–76 s 后静止）。
- ACT：GSR 0.79（官网 0.65），一直在动。
- 因此 v007 可以作为比 v005/v006 更可信的本地评测环境。

官网静态相机相对训练数据是倒置的（官方原始 display_rotation 为 [180, 180, 0, 0]），复刻时要按官方原始朝向喂图。朝向修正对 G 几乎没有影响。

Aliyun 上的 `tower-v007-act-tunnel`（18796→9106）是 v007 会话建的 transient 单元。

**本地评测（2026-10-16 07:30 UTC）**：A15000 原样 + 官方朝向的行为与官网网关日志逐项吻合，v007 至此已对官网三个模型完成校准。

候选 5 mm 放置率：E1 camfix 0.50、E2 camfix 0.29、E3 0.29、G42h 0、A 0（每组 14 次，差距不显著）。

运行要点：
- 闭环用 `closed_loop_v007.py --video`（每条 episode 一个 mp4），批次脚本自动重试启动段错误。
- RTX 渲染噪声使闭环在运行间不可逐位复现。
- AutoDL 机时要先与 G2A 主会话协调，全机最多 2 个 Isaac 进程。
