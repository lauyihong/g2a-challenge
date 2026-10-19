# TOWER Task3-2 Isaac Sim replica

运行位置：用户授权的 AutoDL `/root/autodl-tmp/tower_sim/replica`。Python 为数据盘现有 Isaac Sim 6.2 venv。原始 `assets/`、`data/`、`reference/` 只读。

本实现是基于公开资产和录制示范标定的本地副本，不是官方 evaluator。官方未公开的控制器、场景生成器和 scorer 身份不能由本副本替代。

## 接口与单位

`Replica(app, config)`；`reset(scene)`、`command(q)`、`step(q, dt)`、`state()`、`blocks()`、`eef()`、`images()`、`status()`。关节输入 `[左7关节,左夹爪宽度,后7关节,后夹爪宽度]`，rad / m；世界坐标与冻结清单相同，单位 m；四元数 block 输出 xyzw。

机器人关节由 PhysX articulation drives 控制。八个木块仅在 reset 设置位姿，之后 6 个底座为 kinematic，2 个活动块自由接触运动。专家回放脚本与策略 runner 分开；环境本体不打开 HDF5。

交付的 replay.py 强制从场景清单初始化：七验证使用原始 reference/closed_loop/scenes，额外五训练使用 replica/scenes。五训练的初始清单是把已完成诊断回放使用的录制第0帧归档，不能把它们描述为独立采样场景。replay_recorded_runs.py 为验收时源码快照，仅供溯源，不作为运行入口。

SI 转换处理了 USD 的 resetXformStack；夹爪线性限位/状态从 mm 转成 m。辅助 gripper DOF 保留但 stiffness=0，两真实手指目标为 +/-width/2。关节限位使用公开 track 的 +/-2pi。保留官方网格与接触材料，未对学习策略成绩标定。

物理采用CPU PhysX、120 Hz、TGS与标准9.81 m/s²重力；articulation位置/速度迭代32/4，自碰撞保持关闭。手指驱动kp=800 N/m、kd=20 N·s/m、最大力22 N。原始机器人和木块质量、碰撞网格和材料来自资产；旧profile的armature/Coulomb等字段未自动移植。v005的臂PD增益与时间常数完整列于JSON。接触报告显式保持stabilization设置不变。

## 运行

```bash
cd /root/autodl-tmp/tower_sim/replica
bash run.sh validate_m1.py --tag verify_m1_01
bash run.sh replay.py --config configs/v005_response_filter.json --episodes validation --tag verify_validation_01
bash run.sh test_reset.py --config configs/v005_response_filter.json --tag verify_reset_01
bash run.sh closed_loop.py --dummy --seconds 210 --video-fps 1 --tag verify_hold_01
# 后续用户在本机 localhost 上提供真实策略服务后：
bash run.sh closed_loop.py --port 18787 --seconds 210 --video-fps 5 --tag real_policy_01
```

输出 tag 必须是尚不存在的目录。完成以 `results/<tag>/summary.json` 中每条 `completed=true` 为准；启动日志和接口自检不算任务成绩。

`v005_response_filter` 包含固定 PD 增益和因果一阶目标响应（每个物理子步更新），所有场景和后续策略使用同一配置。响应参数只源自录制示范。`v001` 旧 profile、`v002` 原始增益假设、`v003` 静态增益估计、`v004` 训练轨迹 PD 拟合均保留用于溯源；推荐版本与验收数字以最终 REPORT_codex.md 为准。

## 渲染依赖

四视角 640x480 RGB。新相机继承原始镜头畸变 API；外相机输出旋转180°，腕相机近裁剪10 mm。PathTracing + OptiX 去噪；白色主光3000和Dome400根据示范首帧标定。

容器重启后若缺 Vulkan/GL 分派库，安装 `libegl1 libgl1 vulkan-tools`。若缺 `/usr/share/nvidia/nvoptix.bin`，运行 `bash render_dependencies.sh`：只提取数据文件，不替换驱动库。该文件来自 Ubuntu 580-server 软件包，版本信息保存在 results/render_dependencies.log。

`boot.py` 将隐私 consent 关闭、匿名遥测关闭，遥测输出设置为本地 cloud 文件。所有新入口使用它。缓存和临时文件位于数据盘；用户私钥不在代码或产物中。

## 验收口径

报告 5/10/15 mm 三档水平误差，目标中心为冻结场景目的底座3块的平均中心；按高度排序的两块目标z为45/75 mm，z误差<10 mm，upright_z>0.94，线速度<0.03 m/s。抓取要求双指接触力均>0.01 N且抬升>20 mm连续>=0.5 s。该口径为透明的本地诊断，非未公开的官方 scorer。

资产版权：官方 TOWER 任务与积木资产 CC-BY-4.0，组合机器人模型的许可见原始 assets/LICENSE-ASSETS 与 assets/THIRD_PARTY_NOTICES.md。公开资产来源和 SHA 见 results/input_manifest.json 与原始 manifest；本项目的单位、控制和渲染修改在代码与 PROGRESS.md 中记录。
