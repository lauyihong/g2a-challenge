---
name: official-sim-config-in-hdf5
description: "The organisers' simulator configuration (Isaac Sim, drive gains, delays, gripper, success/collapse thresholds) is embedded in every official demo HDF5 under sim attrs; where to read it and what it says"
metadata:
  node_type: memory
  type: reference
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-15T16:07:11.738Z
---

主办方没有公开仿真器代码和评分代码，但官方示范 HDF5 的 `sim.attrs` 里带着生成该示范的仿真器（schema `jenga_sim_v1`，Isaac Sim）的完整配置。2026-10-15 读取。

**在哪读**
- `config_json`：74 个键。
- `provenance_json`：其中 `calibration.runtime_readback.{left,back}.readback` 是每个关节的 kp、kd、armature、friction、max_efforts、max_velocities。数值是舞台单位（`target_meters_per_unit` 0.001，角度量缩放 1e6）。夹爪 kp 800、kd 20。
- `motion_choices_json`：按阶段给出的 `equilibrium_command_compensation` 偏置，单位 rad。左臂为 [-0.0027, -0.00265, 0.0004, -0.0026, 0, 0.0012, -0.00285]。
- `replay_comparison_json`：回放容差。
- 另有 `target_mapping`（目标位姿）、`initial_block_poses`、`events_json`，以及时序数据 `sim/success`、`sim/collapse` 等。

**关键数值**
- 物理 120 Hz，动作 30 Hz，零阶保持。
- 命令延迟：后臂 10 ms，左臂 5 ms。
- 夹爪：力上限 22 N；张开 0.1 m，接触 0.045 m，闭合 0.03 m；速度 0.09 / 0.03 / 0.16 m/s；保持力 2.5 N。
- 判定：`placement_m` 0.005（5 mm），`placement_degrees` 5°；倒塌为 30° / 15 mm / 0.25 s；终态静置 2 s。55 条 Task3-2 示范的终态 xy 误差为 0.18–4.70 mm，`sim/success` 只在最后一帧为真。
- 渲染：RaytracedLighting + DLAA，640×480。随机抖动：塔 3 mm，中心块 2 mm。

**没有给**：仿真器和评分代码（GitHub 上的仿真仓库链接 10-04 已删除）；鲁棒性场景中质量、摩擦的取值分布；校准原始文件（只给了 sha）。

关联：[[official-eval-unavailable-use-local-sim]]，[[rented-sim-server-autodl]]

**和 Isaac 复刻环境（v005/v006）的差异（2026-10-15 只读核对）**
- 复刻用的 kp/kd 来自旧 replay profile 再拟合，不是上面的官方读回值；kd 差一到两个数量级（官方后臂 J3/J5/J7 的 kd 约 350/303/108，复刻都是 10–20）。复刻用一阶滤波（后臂 tau 26–146 ms）去凑响应，官方只有 5/10 ms 纯延迟。复刻代码里没有设置 armature 和关节摩擦。
- 官方还写明：grasp_attachments=false（纯接触抓取）；渲染 RaytracedLighting + DLAA（/rtx/post/aa/op=4、dlss execMode 2）、4 子帧、各采样数 16；envs_per_gpu=4，场景路径 /World/envs/env_N。复刻用的是 PathTracing，当初测 RTX 时没有套用这些 /rtx 设置。
- 官方版本：55 条示范全部用 Isaac Sim 5.1.0（torch 2.7.1+cu128）。生成器代码有两个版本：52 条为 65d14464，3 条为 92ae7034。我们服务器上装的是 6.2。
- 官方 stage 的 metersPerUnit 是 0.001。stage 里写了材质摩擦、质量、articulation 迭代次数（32/1）和 maxJointVelocity，但**没有 PhysicsScene**：求解器、重力、GPU/CPU 动力学等都是官方代码在运行时设的，具体值未知。
- replay_mode 为 recorded_native_substep_targets，即生成示范时按 120 Hz 子步下发目标，而 HDF5 只存了 30 Hz 的 leader/qpos，所以 30 Hz 回放本身就带误差。
