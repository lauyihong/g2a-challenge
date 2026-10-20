# RLinf 接入：权重与数值验证

这份目录对应用户 2026-10-19 授权的第一阶段：把现有 π0.5 接到 RLinf 的模型实现，并验证转换是否保留行为。它不代表 RL 已训练、v007 闭环已跑通或新策略可以替换官方服务。

**当前结论（2026-10-19）：权重、输入、纯协议桥接和 FP32 数值验证通过；BF16 未通过预注册门槛。** 原版 RLinf 的 GELU 与原 JAX 默认公式不一致，`jax_gelu_tanh_v1` 修正后，4 个固定输入的 1/10 步采样均通过。BF16 原版、仅修 GELU 和进一步修正 embedding/norm 精度的三个版本均未通过；诊断版本不能用于部署。源服务使用 BF16，因此不能声称当前 FP32 核心已经与生产服务行为等价。具体数值及限定见 `reports/summary.json`。

## 固定对象与隔离

- RLinf：`196d40b6dec6f7a4063edee31cfeaa6ca0ee435a`。
- 第一份源：`comparison_mt/runs/pi05mt_t123_s42_20261015/checkpoints/30000`。这份 MT30000 已完成训练，覆盖六个 Task1–3 变体；没有 E1/E2 的阶段计数扩展。
- 远程工作目录：`/nvme4/tower-challenge-training/rlinf_integration_20261019`。
- 源 checkpoint、原 OpenPI、官方服务和 v007 只读；所有转换/验证计算强制 CPU。重计算作业四核、低优先级、96 GiB 内存上限，systemd 的只读文件系统保护仅放开本目录。
- 直接读取既有 Python 环境的依赖，未安装或升级它。`common.py` 仅跳过 RLinf 分布式调度包的 import 初始化；模型数学实现与转换器来自固定源码。因此本阶段不声称验证了 Ray/FSDP/actor worker。

## 文件与证据

| 文件 | 用途 |
|---|---|
| `bootstrap.sh` / `preflight.py` | 固定源码、依赖与源文件身份 |
| `convert_weights.py` | JAX/Orbax → PyTorch/safetensors，严格加载和哈希检查 |
| `audit_mapping.py` | 独立逆变换，逐元素核对所有源参数，不依赖转换器正向映射来判分 |
| `tower_adapter.py` | 三相机、token、归一化、任务 inactive mask、18→16 动作接口 |
| `prepare_fixtures.py` | 只取 train 观测；与原服务纯 observation 方法比较输入 |
| `check_protocol_bridge.py` | 合成官方观测与原服务前处理、动作限幅逐位比较 |
| `reference_jax.py` | 原 JAX 模型固定噪声参考，单步和十步 flow 采样 |
| `compare_torch.py` | RLinf 原版/具名兼容版本与 JAX 比较 |
| `acceptance.json` | 在输出比较前登记的数值门槛；不能推出闭环精度保证 |
| `verify_chain.py` | 串行验证，保留失败与成功报告 |
| `policy_core.py` / `jax_math_compat.py` | 独立 CPU FP32 模型核心，显式噪声，采用已验证 GELU 兼容公式 |
| `bf16_diagnostic_compat.py` | 未通过门槛的 BF16 诊断，只保留研究证据，不被核心默认加载 |
| `finalize.py` | 汇总数值、复核源文件与上游源码未变、记录服务状态和文件清单 |

报告在 `reports/`；大权重和固定输入 NPZ 留在远端。`models/mt30000/model.safetensors` 只包含参数；Tower 的归一化保留原始 NPZ，不伪装成其他任务的 norm_stats.json。

## 数据接口

官方/v007 输入提供四路相机。当前 MT30000 使用其中三路：left_back、left_wrist、back_wrist。left_back 在策略预处理内旋转 180°，然后按原服务的 PIL bilinear 缩放到 224×224。第四路图像由原协议层检查格式，不进入模型。

关节与夹爪拼成 18 维（含两个零升降量），按原训练分位数统计归一化；离散状态与指令进入 128 token 的文本。网络 action width 为 32，horizon 为 16；反归一化使用前 18 维，并按当前任务固定 inactive 维。发送给 v007 的是前 16 维，限幅只用冻结 track 公布的边界，dt=0.1 秒。

`from_official_observation` 负责模型输入，不替代原服务的 schema、session、reset、seed stream、超时等协议验证。动作随机数应显式传入；JAX 与 PyTorch 使用相同整数 seed 并不产生相同噪声张量。

## 等价性的不同层次

1. 权重布局：数字有没有丢失、转置错误或漏层？严格加载、全量逆变换、源哈希负责这一层。
2. 输入：相机顺序/朝向、图像范围、token、state padding 是否一致？逐位比较负责这一层。
3. 数学输出：相同输入和同一噪声，单步速度场与整段十步采样是否在门槛内？FP32 与 BF16 分开报告。
4. 环境行为：reset、chunk 队列、16维控制、终止/截断、真实成功判定是否正确？本阶段仅验证纯协议桥接，没有执行仿真。
5. 训练效果：冻结开发集上的任务成功和放置误差有没有改善？本阶段没有 RL 训练和这一层成绩。

任何第 1–3 层通过都不自动意味着第 4–5 层通过。特别是 FP32 数值一致，不能替代原服务 BF16 精度下的复核。

## 后续 RL 的接入边界

π0.5 是 actor，v007 执行 actor 的动作；RLinf 收集 rollout，用训练奖励和 value/critic 估计来更新 actor。下一阶段应先在独立 runner 中接入冻结 v007，不让 RLinf 安装脚本改写 Isaac Sim 环境。

训练允许物体位姿进入 reward、成功判定、截断、课程或独立 critic；交付 actor 不接收这些真值。critic 不随模型交付。默认 RLinf 的 value head 并不是自动获得特权状态的 critic，若需非对称 critic，必须独立实现并审计输入隔离。

首个候选算法仍是 Flow-SDE PPO，仅更新 action expert 的路线，尚未启动。需要先处理 chunk 的奖励累计、折扣时间单位、terminated/truncated、每个环境的独立 reset，以及原服务后处理与 PPO log-prob 所对应动作之间的一致性。不能在采样后任意修改动作，再把修改前的概率直接当成执行动作的概率。

训练奖励与验收成功分开：接近目标得到正奖励，不等于整塔成功。评测仍使用同一冻结环境、场景和验收指标。不得用官方结果反推布局或挑训练参数。
