# TOWER Task3-2 Isaac Sim 副本交付报告

生成时间：2026-10-14T19:46:33.940232+00:00。工作开始：2026-10-14 18:52 UTC。

**M1、M2、M3 已完成。推荐冻结参数 `v005_response_filter`。7/7 验证示范完成双块抓取与堆叠，14 块结束时水平误差均小于 5 mm。** 这是本地专家回放验收，不是官方成绩或学习策略成功率。

代码：`/root/autodl-tmp/tower_sim/replica/`，本地镜像为本报告旁 `replica/`。完整原始轨迹与日志留在服务器 `replica/results/`。输入清单与哈希见 `replica/results/input_manifest.json`；过程见 `PROGRESS.md`。

## M1：复位、运动学与图像

7 个冻结场景的初始关节值与清单完全一致。两臂 EEF（link7、各自机器人基座坐标系）位置最大误差 **0.01096 mm**，姿态误差约 0.00164°。四路输出均为 480×640×3 RGB。数值比较使用各自匹配示范第 0 帧，JPEG 解码后直接比较，不做图像配准。

| 相机 | 平均 SSIM | 最低 SSIM | 平均 MAE /255 |
|---|---:|---:|---:|
| left_back_camera | 0.9491 | 0.9450 | 5.45 |
| right_front_camera | 0.9643 | 0.9533 | 8.26 |
| left_wrist_camera | 0.9688 | 0.9595 | 4.51 |
| back_wrist_camera | 0.9797 | 0.9698 | 4.92 |

推荐配置的持位检查：将录制测量姿态直接用作目标后运行 4 秒，最大关节变化 0.09000 rad；末 1 秒逐帧最大变化 0.0000005 rad。低刚度关节存在重力静差，持位不等于零漂移；未见爆炸或木块飞散。初始观测在设置关节状态、目标和块位姿后立即获取，不额外执行暖机物理步。

关键修复：站点毫米坐标与机器人内部米坐标混合，且存在 `resetXformStack`；统一到 SI 并处理独立变换栈。保留无驱动力辅助 gripper DOF，真实两指按 ±width/2 驱动。站点仅有六底座，另外生成同源木块实例。显式同步 PhysX→USD，避免复位后读到旧变换。观察相机继承原始镜头标定 API，外相机旋转 180°，腕相机近裁剪改为 10 mm。

渲染采用 PathTracing + OptiX。容器缺失的 nvoptix.bin 已从 Ubuntu NVIDIA 580-server 包提取；驱动库未替换。根据录制首帧，主光设白色、强度3000，Dome白色补光400。仍存在微小纹理、阴影和渲染版本差异。

下图左侧为示范、右侧为副本：

![左后相机对比](report_images/left_back_camera.png)

![后腕相机对比](report_images/back_wrist_camera.png)

另两路：[右前](report_images/right_front_camera.png)、[左腕](report_images/left_wrist_camera.png)。

## M2：专家回放验收

逐帧执行 `leader/qpos`，30 Hz 零阶保持；物理为120 Hz。行 t 的观测在该行动区间之前，终止行命令不执行。七条验证回放从原有冻结场景复位，之后木块位姿只由 PhysX 接触积分更新；没有用示范木块后续位姿、阶段或末端轨迹推动物体。

7/7 双块抓取，7/7 双块最终堆叠；5 / 10 / 15 mm 三档均为7/7。14关节合并RMSE为 **0.0016789 rad（0.0962°）**。后臂夹爪宽度RMSE为 0.0413 mm。

| 验证示范 | 两块XY误差 mm | 按高度排序Z误差 mm | 最低upright_z | 关节RMSE rad | 两块连续双指抬升 s |
|---|---|---|---:|---:|---|
| 000021 | 1.928 / 1.996 | 1.260 / 2.554 | 0.999939 | 0.001670 | 10.933 / 10.900 |
| 000023 | 1.974 / 2.263 | 1.060 / 2.344 | 0.999947 | 0.001656 | 11.067 / 10.933 |
| 000032 | 1.752 / 2.007 | 1.260 / 2.338 | 0.999963 | 0.001687 | 10.867 / 11.067 |
| 000033 | 1.731 / 2.003 | 1.258 / 2.340 | 0.999964 | 0.001683 | 10.700 / 10.367 |
| 000040 | 1.493 / 2.490 | 1.258 / 2.430 | 0.999922 | 0.001685 | 10.900 / 11.033 |
| 000044 | 2.077 / 2.103 | 1.258 / 2.353 | 0.999900 | 0.001678 | 10.633 / 10.933 |
| 000046 | 1.669 / 2.284 | 1.055 / 2.134 | 0.999983 | 0.001693 | 10.633 / 11.067 |

逐关节合并RMSE（rad）：

| 手臂 | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 左 | 0.000233 | 0.000125 | 0.000001 | 0.000026 | 0.000062 | 0.000124 | 0.001129 |
| 后 | 0.002998 | 0.001781 | 0.001196 | 0.004323 | 0.000776 | 0.001955 | 0.001181 |

同一参数另检查 5 条训练示范（1、2、3、8、41）：5/5 在5 mm档完成双块堆叠；连同验证共12条不同示范。没有使用保留test划分。额外检查不再修改参数。这五条诊断最初使用各自录制第0帧初始化；已将完全相同的初始状态归档到 `replica/scenes/`，交付回放入口强制使用场景清单。历史运行源码保留为 `replay_recorded_runs.py`，仅用于溯源。

本地验收：目的中心取冻结场景目标底座三块中心均值；两活动块按高度排序目标z=45/75 mm，z误差<10 mm、upright_z>0.94、线速度<0.03 m/s；报告独立5/10/15 mm水平容差。抓取要求双指接触力>0.01 N、抬升>20 mm持续至少0.5秒。官方完整 scorer 未公开，因此这些阈值不能称为官方规则。

![专家回放最终四视角](report_images/expert_final.png)

## 参数版本与推荐

| 版本 | 依据与结果 |
|---|---|
| v001_profile | 旧公开profile的120 Hz和增益基线；scene46 RMSE0.02164 rad，堆叠失败。 |
| v002_authored_runtime | 原始USD增益直接作为runtime/rad的假设；RMSE0.15355 rad，失败。 |
| v003_static_ratio | 录制静态力矩/关节误差估计PD；验证5/7堆叠，两个场景搬运掉块。 |
| v004_train_trajectory | 训练示范1接触前9秒PD拟合，93次评估；该片段后臂RMSE0.00246 rad，未作最终整段验收。 |
| **v005_response_filter** | 保留v003的PD，加入固定逐关节因果一阶响应；验证7/7，两块均<5 mm。推荐冻结。 |

配置文件：`replica/configs/v005_response_filter.json`，SHA256 `33a2c332c3e1c83a444459747e407db2fc13781a2db04c16d01bd63bb6adc6fa`。后臂时间常数为 `[0.037,0.032,0.026,0.061,0.076,0.068,0.146]` 秒，夹爪不滤波。每个物理子步只使用当前目标与内部历史状态。未拟合接触摩擦或物理频率来提高策略成绩；没有运行学习策略。

此标定观察过验证示范，验收表说明对录制轨迹的复现能力，不能作为独立held-out泛化评估。后续比较策略应固定此配置、源代码版本、场景清单和判据。

## M3：210秒闭环runner

`closed_loop.py` 已用 localhost WebSocket hold dummy 跑满 **210秒、2100个10 Hz动作、132次推理请求**，chunk=16，末块只执行剩余4步。四相机/状态/种子序列/动作边界已校验；渲染前后关节状态一致。录像为四视角1280×992、1 FPS、210帧，墙钟 19.1分钟。runner默认支持5 FPS，本次为缩短测试选1 FPS。

210秒结束时才判定成功；hold未转移木块，结果为失败，符合预期。该结果仅证明闭环接口、执行、记录和终止逻辑，不能当作正式仿真成绩。运行期间HDF5/示范目录访问由审计hook拒绝；没有连接真实策略端点。同步WebSocket避免了Kit嵌套event loop问题，第一次有loop错误的预检已排除。

产物：`replica/results/m3_hold_210s/{trajectory.npz,requests.json,events.json,rollout.mp4,config.json,summary.json}`。只连接 localhost；后续用户可在这台服务器本地提供策略服务或自行建立合法转发。

## 复现

```bash
cd /root/autodl-tmp/tower_sim/replica
bash run.sh validate_m1.py --tag rerun_m1_01
bash run.sh replay.py --config configs/v005_response_filter.json --episodes validation --tag rerun_validation_01
bash run.sh test_reset.py --config configs/v005_response_filter.json --tag rerun_reset_01
bash run.sh closed_loop.py --dummy --seconds 210 --video-fps 1 --tag rerun_hold_01
# 真实策略在本机指定端口就绪后，不加 --dummy：
bash run.sh closed_loop.py --port 18787 --seconds 210 --video-fps 5 --tag policy_01
```

每次使用新的tag，脚本拒绝覆盖已有结果。依赖和容器重启修复见 `replica/README.md`。输入文件仍按原目录读取；不需要拷贝或改动其它服务器。

## 剩余边界与工作范围

- 未验证学习策略、扰动分布、长期接触恢复或官方隐藏场景；M4扰动hooks未实施。按任务约定在M2通过并完成M3后停止。
- Isaac Sim版本为6.2，官方录制与评测运行时的完整版本/控制器实现未知；本副本不是官方源代码。
- 额外训练示范是同一参数的复现检查，未训练任何模型；未使用独立test划分。
- 仅连接指定AutoDL服务器；原始assets/data/reference未修改，无git提交。本地写入只在isaac_sim_20261014目录；根PROJECT_LOG.md已读，阶段更新放在本目录PROJECT_LOG.md。
- NVIDIA SDK早期默认启动过匿名遥测进程，发现后已停止；后续入口禁用隐私consent/匿名上报并使用本地cloud输出。没有主动上传任务数据、权重或日志；早期SDK遥测是否实际发送无法确认。

公开TOWER资产遵循其CC-BY-4.0及第三方许可；原始授权见assets/LICENSE-ASSETS、assets/THIRD_PARTY_NOTICES.md。修改内容与依据见代码和PROGRESS.md。