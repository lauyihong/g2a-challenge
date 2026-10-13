# Task3-2 当前协议离线准备报告

日期：2026-10-12。用户本轮明确选择“继续保持离线，先完善闭环准备”。

**已完成 ACT 与全量 π0.5 的当前协议适配、真实数据接口检查、实际服务启动检查和独立 CPU 复算。两者具备进入后续官网资格检查的本地准备条件；尚未测得闭环任务成功率。**

全程仅用已有 GPU0，两个模型顺序运行，没有新增训练或公开新模型端点。模型验收约 ACT 11.05 秒、π0.5 60.72 秒；另执行启动入口检查。临时进程已停止、GPU 已释放，旧 hold 服务不变。

## 发现并修复的问题

先前接口验收依据 GitHub 仓库 `tower-openpi-v1` 模板，使用 18 维动作。当前官网文档和下载的 Task3-2 track 使用 `tower-infer-v1`，两者不能直接互通。此前权重、预测和离线统计仍有效，但旧接口通过不能证明符合当前官网协议。

当前官方依据：[WebSocket 协议](https://challenge.tower-benchmark.com/docs/websocket/)、[Python 工具包](https://challenge.tower-benchmark.com/docs/downloads/tower-policy-example.zip)。原版工具包保存在 `official/`，协议 helper 未修改。

| 项目 | 本轮实现 |
|---|---|
| 发布版本 | `20261010-v2-ood`；policy track `20261008-v1` |
| 任务与频率 | `task3-2_vertical_stacking_2`；10 Hz；`dt_s=0.1` |
| 编码 | 二进制 MessagePack，NumPy ExtType 42；禁用 WebSocket 压缩 |
| 当前观测 | 4 路 RGB uint8 480×640、关节 `[2,7]`、夹爪全宽 `[2]`、当前指令 |
| 模型输入 | 按名称取 left_back / left_wrist / back_wrist，直接 bilinear 到 224×224；拼回 18 维状态 |
| 缺少的升降轴 | 全部 55 episodes、32,378 个 prepared 状态的两维均为 0，因此显式补零；原始数据与缓存逐位匹配 |
| 模型输出 | 原生 16×18 绝对动作；去掉末尾两个升降轴，返回 `<f4[16,16]` |
| 输出边界 | 关节 ±6.2832 rad，夹爪全宽 0–0.1 m，按 track 原值裁剪；无训练集范围裁剪 |
| 身份 | 固定 policy_id、artifact_identity、plugin_version；manifest 包含实际文件 SHA 与代码 SHA |
| reset | 每个连接独立 session/trial/index；相同种子重新 reset 后可复现 |
| π0.5 种子 | 按官方 SHA256 规则产生 64 位 sample_seed，使用 `jax.random.fold_in(jax.random.key(low32), high32)`，实测高位会影响输出 |
| ACT 种子 | 确定性 ACT，z=0；仍正确回传官方 seed 字段 |
| 指令 | π0.5 使用本次 observation.instruction；ACT 是任务专用模型，不使用语言输入 |
| 监听与启动 | 仅 localhost；先加载、检查文件、预热，再接收连接；GPU 访问串行化，episode 状态不共享 |

官方场景版本包含 OOD；本轮数据仍为既有示范验证轨迹，不能把本地通过外推为 OOD 能力。模型训练数据仅后臂及后夹爪发生明显动作；适配器保留原推理中“非活动维度固定为训练均值”的处理。新场景若要求左臂调整，这可能限制两个候选，须在闭环录像中检验。

## 验收实测

每模型都完成：独立客户端 codec、metadata 与身份回显、reset/infer、两连接交错和并发请求隔离、同连接相同种子再次 reset、重连复现、官方 sample_index/seed、实际模型输出与线上解码结果逐位一致，以及 25 类非法请求返回错误并关闭连接。

非法请求覆盖未 reset、无效 seed、重复 request/trial、session 切换、身份错误、无效关节/图像/指令、错误 schema/task、非法时间、文本帧及损坏 MessagePack 等。最初测试中的“未 reset”请求也有空 trial_id，修订为有效身份后验证明确返回 `reset_required`；保留首轮与最终日志，没有用错误原因不匹配的首轮代替最终验收。

| 最终结果 | ACT 冻结视觉 seed43 | 全量 π0.5 seed42 step1750 |
|---|---:|---:|
| 真实原图验证请求 | 112 | 112 |
| 非法请求类型通过 | 25/25 | 25/25 |
| 动作输出与直接推理一致 | 逐位一致 | 逐位一致 |
| 同 seed 重置/重连 | 逐位一致 | 逐位一致 |
| localhost RTT p50 | 17.47 ms | 79.81 ms |
| localhost RTT p95 | 20.21 ms | 81.60 ms |
| localhost RTT 最大值 | 24.32 ms | 82.13 ms |
| metadata 含连接耗时 | 0.91–1.76 ms | 0.97–2.63 ms |
| 实际 CLI 加载、启动及两次推理 | 5.85 s | 32.24 s |

延迟包含客户端编码、localhost 通信、原始 RGB 缩放和推理；不含公网、不含从 HDF5 读取及 JPEG 解码，不是官网往返时延。CLI 启动时间包含预热，不能与单请求时延混为一谈。当前 track 允许每请求 180 秒，metadata 在连接接受后 10 秒内返回；模拟时间在推理等待期间暂停。

## 新指令与动作裁剪对预测的影响

统一使用 7 条验证轨迹 × 16 窗口，单样本推理，每条轨迹固定 base seed 42，窗口按调用序号取官方 sample_seed。旧/新指令使用相同观测与完整种子，候选权重不变；ACT 不使用语言，指令变化输出一致。

训练时指令：`Transfer 2 aligned single blocks onto the destination foundation, keeping their centers vertically aligned.`

当前官网指令：`Use both arms cooperatively to stack the Jenga blocks vertically at the designated target position.`

π0.5 活动关节 RMSE 从旧措辞的 **0.0242471 rad** 变为官网措辞的 **0.0245690 rad**，约增加 **1.33%**。这是该固定样本的配对诊断，不是对所有指令改写的保证；适配器按官网当前指令执行，不偷偷替换为训练文本。

采用官网指令和物理边界后的实测：

| 同批 112 窗口 | ACT | 全量 π0.5 |
|---|---:|---:|
| 活动关节 RMSE | 0.0256450 rad | 0.0245690 rad |
| 后夹爪 MAE | 0.4752 mm | 0.2564 mm |
| 统一 normalized_active_mse | 0.00469617 | 0.00393994 |

只有后夹爪触发裁剪：ACT 为 936/1792 个后夹爪动作点，π0.5 为 580/1792；最高分别预测 0.101296 m、0.100738 m，裁剪最大幅度 1.296 mm、0.738 mm。所有关节均未触发物理边界裁剪。相对于全部 28,672 个动作标量，两模型裁剪比例分别约 3.26% 和 2.02%。因此裁剪不是一个可以省略的接口细节，也不能只用全部维度占比掩盖夹爪上的集中影响。

保存了原始/裁剪后两组预测；夹爪 MAE 由 0.7503→0.4752 mm（ACT）、0.3398→0.2564 mm（π0.5）。这种离线 MAE 改善不证明抓取成功率提升。

本次 sample seed 和 batch size 与早先 112/448/512 窗口评估不同。这组结果用于验收实际新接口候选，不能与旧报告数值直接拼接为训练进步曲线。未使用这组结果重新选 checkpoint、调学习率或训练；继续保留两个冻结候选。

## 证据与复现

最终服务器目录：

```text
/nvme4/tower-challenge-training/comparison/current_interface/20261012T175303_422795814
```

本机：当前报告同目录的 `results/`。服务实现及一键脚本位于服务器 `/nvme4/tower-challenge-training/closed_loop_20261012/`，本机同名目录。

ACT policy_id：`task32-act-s43-v1`；π0.5 policy_id：`task32-pi05-s42-v1`。

ACT 多文件推理资产 identity：`sha256:c15dc8686ff1ebc00feb111019d759ec08f0234fd2221c2ff826c7108067d30a`。

π0.5 多文件推理资产 identity：`sha256:f9409d29b0c2e388ffe95452b42c198ba754be8da06faa8cd7527cf9fb9b0b2d`。

Identity 是候选文件、必要归一化/视觉编码/分词器资产的规范 JSON 清单之 SHA256，文件路径均相对于 comparison 目录，算法写入 manifest。不是把一个随意的标签伪装为权重哈希；ACT 单个 checkpoint 的原始 SHA 仍为 `9573ab6d506d21ef81e48bf8e5d27245d95b5c57f194dee427d87a965fce51d5`。

CPU 核验已在服务器和 Windows 本机各通过一次：ACT 18 文件、π0.5 17 文件；每模型独立重算 30 个汇总指标；两候选的样本身份、目标和状态完全一致。实际 CLI 冒烟测试也通过并停止进程。具体命令见 `ACCEPTANCE_GUIDE.md`，全流程图见 `PREPARATION_FLOW.mmd`。

结论：模型 → 当前协议 → 本地真实观测回放 → 可复核档案这一段已完成。官方仿真执行、回看失败录像和用闭环成绩选路线仍待以后授权；此处没有已完成的官网资格检查或比赛成绩。
