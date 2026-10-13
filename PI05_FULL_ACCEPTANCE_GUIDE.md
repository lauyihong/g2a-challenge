# 全量 π0.5：如何自行验收

> 当前官网接口请使用 `closed_loop_20261012/ACCEPTANCE_GUIDE.md`。本文件保留全量模型的历史离线权重/预测验收；其中 WebSocket 对应旧 `tower-openpi-v1` 模板。新的 16 维 `tower-infer-v1` 已另行完成本地验收，尚未提交官网。

本轮对象固定为 `pi05_full_s42_20261012/checkpoints/1750`。验收只恢复和评估已有模型，不进行训练、不提交官网、不修改公网 hold 服务。完整流程图见同目录 `PI05_FULL_ACCEPTANCE_DIAGRAM.mmd`。

## 1. 登录服务器

本机 PowerShell：

```powershell
ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" root@101.132.253.253
```

以下 bash 命令在 SSH 登录后的服务器终端运行。

## 2. 快速检查已经交付的结果：只用 CPU

```bash
bash /nvme4/tower-challenge-training/run_pi05_full_acceptance.sh --verify-only /nvme4/tower-challenge-training/comparison/full_ft_acceptance/20261012T165517_024248201
```

预期：命令退出码为 0，打印 JSON 中 `passed: true`、`prediction_sets_recomputed: 8`。它会校验交付文件哈希、数据划分、预测形状与有限值，并从 NPZ 重新计算 8 组关节 RMSE、夹爪 MAE 和共同归一化 MSE。

这证明交付记录内部一致；它不会加载模型，所以应结合下一步的完整复验，不能将 CPU 检查称为重新推理。

下载的本地结果也可用安装了 NumPy 的 Python 运行：

```powershell
python "C:\Users\arche\Documents\Codex\2026-10-11\https-actiongapworkshop-github-io-challenge-html\outputs\tower-challenge\verify_pi05_full_acceptance.py" --results "C:\Users\arche\Documents\Codex\2026-10-11\https-actiongapworkshop-github-io-challenge-html\outputs\tower-challenge\pi05_full_acceptance_results"
```

不要求本机有 CUDA；若本机 Python/NumPy 未配置，直接使用服务器的 CPU 命令。

## 3. 从 checkpoint 开始完整复验：一张 H20

先确认所选 GPU 空闲：

```bash
nvidia-smi
```

然后执行：

```bash
CUDA_VISIBLE_DEVICES=0 bash /nvme4/tower-challenge-training/run_pi05_full_acceptance.sh
```

执行过程中保持 SSH 会话连接。脚本创建新的 UTC 时间戳目录，不覆盖既有结果。结束时应打印 `ACCEPTANCE_PASSED: /nvme4/.../新目录`，退出码为 0；目录内 `complete.json` 和 `delivery_verification.json` 均为 `passed: true`。GPU 作业结束后自动释放模型，本地临时接口自动关闭。

该命令包括：checkpoint 全部 49 文件哈希检查、严格参数恢复、112 窗口复现、448 窗口验证、512 窗口回归、5 条件输入扰动、本机协议验收、静态图表及 CPU 独立复核。无需再次设置训练环境或下载基座；依赖现有服务器数据、vendor/openpi 和两个已安装虚拟环境。

脚本固定单 GPU、10 步采样、batch8、保存参数精度、同一随机序列。不要为了复验改 batch、采样 seed、图像缩放或 bf16 权重转换，否则不再是同一数值实验。训练原生计算精度配置不变，保存权重为 FP32。

## 4. 逐关判断是否通过

| 关卡 | 看什么文件 | 通过条件 |
|---|---|---|
| 保存完整性 | checkpoint_hash_check.json | 49 个文件均与原始保存哈希一致 |
| 模型恢复 | restore_check.json | 无基座回退、严格树形状匹配、3,353,433,872 个参数全部有限 |
| 数值复现 | reproduction_check.json | 112 窗口指标在预先固定的 rtol=1e-4、atol=1e-8 内复现；本轮实际完全相同 |
| 比较可信 | comparison.json | episode/frame 完全相同；所有模型按同一原始目标重算，逐 episode 统计保留 |
| 输入扰动 | robustness.json | 同样本、同噪声和输入哈希，预测有限；退化幅度用于质量判断，不用临时改阈值让模型通过 |
| 推理接口 | interface_check.json | 正确 16×18 float32 输出、离线/接口一致、401 鉴权、连接隔离与重置、错误关闭、100 请求无失败和持续显存增长 |
| 可复核交付 | delivery_verification.json | 文件哈希与 8 组独立指标复算通过 |

112 窗口参考值：活动关节 RMSE **0.02161806449 rad**；夹爪 MAE **0.00041798182**；共同归一化 MSE **0.00368714542**。

接口使用官方本地模板，初次连接发送 metadata；每个连接对应一条 episode。每个连接的采样 seed 为 `100 + 当前请求序号`，新连接从 100 开始；固定观测和相同 seed 可以复现输出。新状态每次重新编码 tokens。没有模型历史状态、跨 episode 动作缓存或隐式夹紧动作。

接口延迟是服务器 loopback 的实际往返，包含 msgpack 编解码、原始 RGB 缩放、tokenization 和推理；不包含公网通信或 HDF5/JPEG 读取。协议的 10 Hz 是执行频率，模拟器在推理期间暂停，单次回复超时为 60 秒。测试日志中的一次 `Expected finite 18-D state` 是故意发送错误输入后的预期结果，需看整体服务退出码和 JSON 判断结果。

## 5. 人工看图

结果目录中的 `model_comparison.png` 看总体误差；`input_sensitivity.png` 看扰动后的绝对误差；`chunk_error.png` 看误差如何随未来动作步数增长；`median_window.png` 和 `worst_window.png` 看代表性与最差窗口的关节、夹爪曲线。

曲线中的黑线是真实示范动作，蓝线是模型对这些记录观测的预测。这里没有运行机器人或仿真环境，因此图和演示视频都不能作为模型任务成功的录像。

## 6. 离线验收完成后的下一道边界

工程通过不等于架构胜出。全量模型只有一个训练 seed，与 LoRA 的学习率和日程不同；7 条验证轨迹用于选 checkpoint，8 条旧测试已在此前查看过。不能把窗口数当作独立 episode 数，也不能把输入置黑测试当作真实成功率。

下一步真正要验收“能不能完成积木任务”，需要在已冻结的全量 π0.5 与 ACT 对照间做闭环 rollout，统计成功率及失败原因。本轮保持离线，没有执行该阶段；现有公网 hold endpoint 未替换。
