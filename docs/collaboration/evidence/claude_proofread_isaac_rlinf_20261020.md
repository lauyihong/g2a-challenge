# Codex 10-19 工作校对报告：Isaac 场景渲染与 RLinf 接入

## 1. 一句话结论

Codex 实际做了的部分基本可靠：没有违反规则，结论也没有夸大。权重转换逐位正确，FP32 数值等价成立，冻结 v007 和 devset 都没被改动，渲染预览的数字能复现。要修正的是对结果的解读，以及"能不能直接进入 RL"：

- "BF16 未通过"不能解读成 RLinf 比生产差。原因是门槛没有校准：生产用的 JAX BF16 和 JAX FP32 本身就相差这么多。
- RLinf 的 RL 路径还没有验证，包括随机采样、log-prob、torch.compile，以及训练后转回 JAX 部署的路径。
- 渲染方面，"重建材质网络"并不是唯一起作用的因素。造数据和 RL 用哪种渲染，也还没有定。
- 记录方面，GPU 条款和 Isaac 锁的说明已经过时。

## 2. 已核实正确的要点

**RLinf**
- **权重转换正确。** 51 个源参数转成 667 个张量，共 3,353,433,872 个元素，逐位一致，和训练配置里的 params 数相同。源参数全是 fp32，转换没有精度损失。
- **GELU 差异的诊断正确。** OpenPI JAX 用的是 tanh 近似 GELU，RLinf 用的是精确 GELU。
- **FP32 等价成立。** 测了 4 个 fixture（各跑 1 步和 10 步），加 7 个真实 v007 观测。10 步最坏关节差约 5e-7 rad。
- **采样器语义一致。** 时间网格、停止条件、显式噪声都对得上。sample_seed 到 fold_in 噪声的映射和生产代码相同。
- **输入输出链路一致：**
  - 三路相机的方向和顺序；
  - 18 维状态的归一化、裁剪和补 14 个零；
  - prompt 加层数后缀，128 token 上限；
  - 解码时把不活动维填成训练均值，再裁剪到 track 边界；
  - v007 实际执行的 1600 个动作值和模型输出逐位一致。
- **流程规范。** 门槛在 21:15:17Z 登记，早于第一次测试。失败报告都保留了。PHASE3_REPORT 写明了"BF16 未通过、未做 RL、CPU 结果不能代替 GPU"。
- **环境干净。** vendor 固定在 196d40b6，工作树干净。本地证据哈希 37/37、31/31、42/42 全部通过。Aliyun 上只用了 CPU。AutoDL 上的 Isaac 运行都经 isaac_run.sh 串行执行，启动时 gpu_procs_before=0，并且在 Claude 的 E5 队列（23:43 开始）之前就结束了，没有留下进程或端口。

**Isaac 场景与渲染**
- **冻结文件未动。** 6 个冻结 v007 文件、场景文件和 devset manifest（e96fb204…，33/33）的哈希都没变。48/48 个捕获文件和 5 个显示文件的哈希通过，日志有 `CAPTURE_COMPLETE`，退出码为 0。
- **实现与规范一致。** `rebuild()` 和规范描述的 8 个步骤一致。`physics_steps=0` 有代码支撑：捕获时关闭仿真推进，捕获前后状态逐位相等的断言也通过了。
- **目标与扰动正确。**
  - 目标中心为 (427.308584, −274.377630) mm，层高 45/75 mm。
  - 上层源块先放第 1 层。
  - Shifted 和 Combined 的偏移量与日志一致。
- **数值可复现。** AO/GI 的运行值属实，官方配置确实没有记录 AO 开关。图像误差 8.961 / 7.582 / 8.949 / 5.300 都能复现。
- **措辞和合规没问题。** 根因描述谨慎。只用了验证集场景 000046 和训练集场景 000001，有阻止读取 HDF5 的审计钩子。预览标注了 `evaluation_approved=false`。

## 3. 问题清单

### 3.1 RLinf

**[重要] R1　BF16 门槛（0.001 rad）没有校准，"BF16 失败"被误读**
- 本次复核用只读 numpy 读了 Codex 已有的 fixture，重算结果见下表（按 action_scale 换算成关节弧度，只取活动关节）：

| case | JAX FP32 对 JAX BF16（10 步 / 1 步） | 已判失败的 v5 候选对 JAX BF16（10 步） |
|---|---|---|
| 0 | 3.62 / 18.6 mrad | 1.37 mrad |
| 1 | 2.07 / 11.8 mrad | 4.19 mrad |
| 2 | 2.70 / 11.9 mrad | 1.24 mrad |
| 3 | 2.30 / 8.2 mrad | 1.60 mrad |

- 由此可见：
  - 生产精度（JAX BF16）拿去和 JAX FP32 比，自己也过不了这道门槛，4 个 case 全部不过。
  - "通过"的 RLinf FP32 核心，离生产 BF16 的距离和"失败"的 BF16 候选差不多，3 个 case 里还更远。
  - `acceptance.json` 的 bf16 部分直接照抄了 FP32 的原始单位门槛，和同一块里的归一化门槛（max_abs 0.02）互相矛盾。
  - JAX BF16 参考是在 CPU 上算的，生产在 GPU 上跑。v3→v4→v5 一路调整，最坏误差在 4.0 / 2.8 / 4.2 mrad 之间来回，并不收敛，看起来是在追舍入噪声。
- 修正：
  - 保留失败记录，另外新登记一个命名门槛。
  - 先在目标 GPU 上测出噪声包络：JAX BF16 对 FP32，以及 JAX BF16 自身的重复和跨设备差异。再要求 RLinf 对 JAX BF16 的差异落在包络内。
  - 样本至少 50 个训练观测，要覆盖抓取和松开窗口。结果用 FK 毫米和夹爪事件一致率来报告。
  - 最后在冻结 v007 上做配对闭环对照。
  - 停止在 CPU 上逐位对齐。
  - 1–4 mrad 大约对应末端 0.5–2 mm（估计值，需要用 FK 实测）。

**[重要] R2　开启 torch.compile 时 GELU 补丁会悄悄失效**
- RLinf 的 `modules/utils.py` 第 22 行默认开启编译。第 41 行在导入时就执行了 `_gelu_glu_compiled = torch.compile(_gelu_glu_eager)`，绑定的是原始的精确 GELU。
- `jax_math_compat.py` 只替换了 `_gelu_glu_eager`，再靠 `set_torch_compile(False)` 生效。
- 上游 `config/model/pi0_5.yaml:40` 设的是 `torch_compile: True`。一旦开启编译，Gemma 会退回精确 GELU，而 SigLIP 仍是 tanh。这种混合状态没有测过。
- 另外补丁只在当前进程有效，RLinf 的 actor 和 rollout 是独立的 Ray 进程，打不到。
- 修正：
  - 在固定的 fork 或 overlay 里，把补丁做成有版本号的代码改动，eager 和编译两个函数都要替换。
  - 每个 worker 启动时用已知输入做断言，确认行为正确。
  - 编译后的 GPU 路径也要纳入等价门槛。

**[重要] R3　RL 采样和 log-prob 路径完全没有验证**
- 现有对照只测了确定性的 `sample_actions`。RL 实际走的是 `rl_sampler.py`，它有自己的时间网格（`linspace(1,1/N,N)` 再接 0）和 flow-SDE，默认 `noise_level: 0.5`（`pi0_5.yaml:23`）。
- log-prob 按 `[:action_chunk, :action_env_dim]` 截取（`tasks/rl.py:283,496`）。
  - Task3-2 的活动掩码本次复核为 `[0×8, 1×8, 0, 0]`。所以 16 维里有 8 维是左臂和左夹爪，执行时会被覆盖成训练均值，但它们仍进入 PPO 比率。
  - `action_env_dim` 前后不一致：`convert_weights.py:56` 和 `compare_torch.py:33` 用 18，`policy_core.py:25` 等用 16。
- 修正：
  - 在 noise_level→0 时，用 flow_ode 和已验证的 ODE 采样器逐 fixture 对齐。
  - 验证重算的 log-prob 和 rollout 时的一致。
  - 统一 `action_env_dim`，按任务加 log-prob 掩码。
  - 明确规定 log-prob 对应的是裁剪、填均值、done-hold 之前还是之后的动作。

**[重要] R4　RL 训出的模型没有回到部署的路径**
- 本次复核了 RLinf 自带的所有转换器（`jax_to_openpi`、`openpi_pytorch_to_openpi`、`openpi_to_openpi_pytorch`、`pt_to_safetensors`、`sft2deploy`）。全部只输出 safetensors，没有一个写 Orbax/JAX。
- 生产服务都是 JAX。PHASE3_REPORT:35 的待办清单里没有列这一项。
- 修正：RL 开始前先定部署路线。二选一：
  - 用 PyTorch 直接服务：要通过 R1 的新门槛，并做延迟测试和输入审计。
  - 写一个 PyTorch→Orbax 导出器（可以在 `audit_mapping.py` 的逆映射上扩展）：要验证 JAX→Torch→JAX 往返逐位一致，再在原 JAX 服务里复测。

**[重要] R5　适配器只支持 MT30000，而它在 Task3-2 上是弱起点**
- MT30000 camfix 在 v007 seed 0 上 PSR@5 为 0.07（PROJECT_LOG:1053），E1+hold 为 0.50（:1067）。
- 适配器没有事件计数器、done-hold、mean8。脚本写死了 `checkpoints/30000`。
- E1 系和 MT v2 只是在权重格式上兼容。它们的状态输入、prompt、归一化和 hold 逻辑都不同。
- 修正：先定 RL 从哪个模型起步，再按该模型家族写适配器，并对它自己的服务重做输入逐位校验。计数器要在环境内按每个 env 自己执行过的命令计算，reset 时清零。

**[重要] R6　v007 还不具备 RL 环境需要的语义**
- 只能整批 reset（`v007_env.py:355-392`），不能单个 env 重置。
- 评分只在 210 s 跑完后才算，没有在线奖励。
- 2100 步等于 131×16+4。RLinf 用整除算出 131 个 chunk，所以最后 4 步不会被执行。
- RLinf 把截断当成终止处理（`env_worker.py:440`，`advantages.py:66-72`）。
- 修正：
  - 用固定时长、各 env 同步推进的 episode，取 132 个 chunk，末尾 12 步掩码。
  - 在 t=210 s 用冻结的 `v007_metrics` 给终局奖励。
  - 成功判定用 `task_success`，不用 `step_reward>0`。
  - 训练用的 critic 输入里加上剩余时间。

**[重要] R7　RL 的吞吐瓶颈是渲染，不是推理**
- 本次复核了 6 份 v007 summary：每批 4 个 env、210 s 的 episode，`render_s` 在 771–1048 s 之间，约合每个 env 每次捕获 1.5–2 s。每个 Isaac 进程每小时大约跑 10–13 个 episode。
- 上游 PPO 配置每轮需要 128 env × 450 步 × 2，在这里不可行。
- 修正：
  - 先测量单进程显存和渲染饱和度。
  - 训练环境只在 chunk 边界渲染 3 路策略相机，不改相机和渲染参数。
  - 优先考虑样本效率高的方案：放置段 RL、残差策略、DSRL、off-policy 方法。
  - 每轮规模定在 1–4 千个 chunk 决策左右。

**[重要] R8　训练场景清单、随机化、特权 critic 都还不存在**
- AGENTS 例外 1 要求训练集和开发集使用不同种子段，并在开训前冻结 sha256。目前只有 devset_pose_v1，它只能用于评测。
- 质量和摩擦目前没有随机化接口。
- 上游 pi0.5 的价值头挂在 actor 特征上。例外 2 要求 critic 不随模型交付。
- 修正：
  - 只用 train 底座、不重叠的种子段生成 `train_rand_v1`，并冻结。
  - 写一个训练专用子类做质量和摩擦随机化，冻结配置一律不动。
  - 单独实现一个吃特权状态的 critic，交付前剥离，并做输入审计。

**[次要]**
- `check_protocol_bridge.py:20` 的参考相机顺序取自被测模块本身，测试不独立。
- Isaac 的 `app.close()` 会直接结束解释器，包装器的状态停在 running/failed，而启动器报 rc=0。Codex 已披露，并用外部脚本做了核对。
- 噪声映射只在 CPU 上验证过。
- fixture 覆盖面窄：主要来自一条 Task3-2 episode，7 个真实观测都在抓取之前。
- 记录里写的"低优先级"与实际不符：本次复核 `tower-rlinf-live-smoke-20261019` 的结果是 `Nice=0`，CPU 只靠 taskset 固定了 188–191 核。
- 这个单元还停在 `failed` 状态，需要 `systemctl reset-failed`。
- WebSocket 延迟的记录值与证据不符：记录写 12.25/10.95/11.00 s，证据 `reports/v2/websocket.json` 是 12.11/10.82/10.86 s。

### 3.2 Isaac 场景与渲染

**[重要] I1　有一组对照没记录：只重新绑定原材质，就能消除侧面明暗分区**
- `diagnose_side_shading.py` 里的 `original_restored_ao_off` 变体只把原 Looks 材质重新绑定一次（中间经过一步灰色材质）。它在源区域的差值是 5.64（`side_shading_train000001_v2/analysis.json`），和完整重建的 5.60 几乎一样。
- 本次直接看图确认：original_ao_off 的 high.png 有分区，restored 没有。
- 原地改法线、重写相同的法线，都没能消除分区。所以真正起作用的更可能是重新写入 GeomSubset 的绑定，从而触发材质重新翻译。
- `ISAAC_RENDERING_STANDARD.md:12` 把改善归因于"重建网络"，所有记录都没提这组对照。"统一灰色使分区消失"的结论也因此混杂了重新绑定的作用。
- 修正：
  - 在规范和任务记录里写明：完整重建是充分条件，但没有证明是必要条件。
  - `rebuilt_wood_ao_off_preview_v1` 保持不变。
  - 如果用户批准并有 AutoDL 时间，可以再做两项诊断：不经灰色步骤直接重新绑定原材质；不做任何改动、只设 `V007_FABRIC_SD=0`。

**[重要] I2　造数据和 RL 用哪种渲染还没决定**
- 以官方训练示范 train000001 的首帧为参照（校对代理计算，单帧、有损 JPEG、没做配准）：
  - 冻结 v007 基线：四相机平均误差 8.961，源区域 16.55；
  - 重建材质加关 AO：7.29 / 10.50；
  - PathTracing：整体 5.30，但源区域 14.80，说明灯光和曝光可能仍是最大差距。
- 也有反向证据：v007 在行为层面已经和官网校准过（官方朝向下能复现 A/G42h/ACT 的行为）。所以渲染差异对策略行为的实际影响还不清楚。
- RLinf smoke 用的是冻结渲染，这一点是对的。
- 修正：
  - 造数据之前，先用多条训练集示范首帧、四路相机做对照，带上重复噪声底。
  - 如果要改渲染，就另建一个有版本号的渲染修正环境，并经批准作为第二环境；冻结 v007 保持不动。
  - 也可以把渲染状态当作训练期随机化。
- 注意：AGENTS 例外 4 禁止用官网评测录像反推参数，渲染校准只能用训练划分的示范。

**[重要，有条件] I3　`rebuild()` 改动了碰撞网格子面的绑定**
- 木块的 Geometry 本身就是碰撞网格，物理材质 Wood 是另外单独存在的。`rebuild()` 在 PhysX 已挂接的状态下重新绑定了 48 个 GeomSubset。物理材质的绑定关系没有导出过。
- 规范第 29 行写"保留接触、摩擦"，但只在 0 物理步的条件下验证过。
- 修正：
  - 把这句措辞限定为"静态捕获下成立"。
  - 如果将来要在动态场景使用，先导出 `material:binding:physics` 关系，再做一次 A/B 物理对照：沉降加一段脚本推动或抓取，比较轨迹，并记录 PhysX 警告。

**[次要]**
- 报告里的 `physics_steps=0` 和 v007 哈希是写死的常量或固定值，不是实测记录；驱动脚本的哈希也没写进报告。
- `updates=64` 其实就是 v007 的默认值，不是额外的稳定步骤；也没有收敛检查。
- `rebuild()` 的健壮性：
  - 没有断言重映射后的连接都留在新材质内；
  - 属性元数据没有复制；
  - 不能在同一进程里调用两次；
  - `strongerThanDescendants` 在这里其实不起作用。
- 规范第 53 行的资源说明已经过时，见 C2。
- `diagnose_normalmaps.py` 和 `inspect_normals.py` 没有 HDF5 审计钩子。
- 规范第 58 行的"显示版"方向，其实就是训练数据的方向，措辞容易误导。

### 3.3 记录与协作

**[重要] C1　AGENTS.md:40-42 的 GPU 条款过时且自相矛盾**
- 条款仍写着可以借用 GPU5，同时写"不得使用 GPU0–4"，但括号里又批准了 GPU4 用于 E6/AUX，而 E6 现在确实在 GPU4 上运行。
- PROJECT_LOG 18:1x 已经禁止精度工作使用 GPU5。COLLABORATION.md:25 只标注了 GPU5 这一处冲突。
- 修正：由 Claude 主会话经你确认后，把它改写成一张现行 GPU 表，旧文字标注日期后作废。

**[重要] C2　isaac.lock 已经不代表独占 AutoDL**
- `isaac_run.sh:13` 写的是 `flock -w 7200`，而 dev 运行的超时是 14400 s，完整跑一次 devset 大约要占锁 2 小时。
- Claude 的标称评测（`queue_autodl_e5v007.sh:103`）直接调用 `closed_loop_v007.py`，不经过这把锁。
- 但规范第 53 行和 COLLABORATION.md 仍然要求"用 isaac.lock 串行"，而且没反映 23:0x 的决定（AutoDL 留给用户造数据和 RL，评测让路）。
- 修正（提案未批准）：
  - 建一个中立的共享启动器，按卡设 slot 锁，加启动互斥和租约文件。
  - 优先级：用户造数据/RL > 用户要求的预览 > 候选评测 > 诊断。
  - 评测任务拆成 1 小时以内的块，让高优先级任务最多等约 1 小时。
  - 维护端口登记表和一份统一的资源账本。

**[次要]**
- COLLABORATION.md:30 和 :33 的旧状态还没标注作废。
- Claude 自己的记录写了未来时间戳 00:05Z，而文件实际写入时间是 23:55Z。
- RLinf 任务文件按新到旧排列，其他文件按旧到新，导致场景会话一度没看到 RLinf 的资源登记，当时只是碰巧有 flock 兜底。
- 协作文档和规则修改都还没提交到 git，两端共用一个工作区。
- `docs/protocol.md:32` 的超时仍写 60 s，现行值为 180 s。

**[自报]** 校对子代理在 Aliyun 上误建了一个文件 `/dev/shm/.nonexistent_never`（本次复核确认存在，1605 B，内容是 MT30000 checkpoint 的文件名、大小和修改时间，没有凭证）。这违反了只读要求。为避免再次写入，我们没有删除它。请你或主会话执行 `rm -f /dev/shm/.nonexistent_never`。本次复核本身没有在任何机器上写入。

## 4. 需要你决定的事

1. **BF16 门槛怎么换。** 是换成"相对于 GPU 噪声包络"的门槛，加 FK 毫米和配对闭环？还是先用 FP32 做 RL，暂不追究 BF16？
2. **RL 从哪个模型起步。** 可选：MT30000（已有适配器，但在 Task3-2 上弱）；E1 G_events 加 hold（v007 上最好，需要计数器和 hold）；MT v2 训完之后的版本。RL 是只做 Task3-2，还是要保护多任务能力？
3. **RL 产物怎么部署。** 直接用 PyTorch 服务，还是写导出器转回 JAX？
4. **造数据和 RL 用哪种渲染。** 可选：冻结 v007；另建有版本号的渲染修正环境（作第二环境）；把渲染状态当作训练随机化。
5. **AutoDL 的时间分配。** E5 第 2 条链大约 05:30 UTC 结束，是让它跑完，还是现在就让路？另外，PyTorch 的 RLinf actor 算不算"用户自己的 RL"，能不能在 AutoDL 上训练？
6. **RL 候选的评测口径。** 是 E5 mean8 固定种子，还是随机采样？探索噪声 noise_level 设多少（建议远低于 0.5）？
7. **两项改造由谁负责。** 改写 AGENTS 的 GPU 表，以及共享 Isaac 启动器和锁的改造。是否批准把协作文档提交到 git？

## 5. 下一步讨论议程（Isaac 仿真造数据 + RLinf 配置）

**A. Isaac 造数据**
1. 动作从哪来：用特权位姿的脚本或教师规划（例外 2 允许作为教师标签），还是用现有策略 rollout 再按成功筛选？
2. 训练场景清单 `train_rand_v1`：怎么从 train 底座生成、种子段怎么分、随机化范围（姿态、质量、摩擦、光照按官方范围）、什么时候冻结。
3. 渲染：做多帧对照，再按第 4 节第 4 条决定方案；I3 的物理 A/B 对照要先做。
4. 输出格式：和训练 HDF5 的 schema 保持一致，相机方向按训练数据，记录要能申报。

**B. RLinf 配置**
1. 先修 R2 和 R3：GELU 补丁做成固定版本、关闭编译；验证 SDE 和 log-prob；加掩码。
2. 建 overlay：注册 `tower_v007` 环境和 `pi05_tower` 数据配置，vendor 不改。
3. 在 AutoDL 上测单进程显存和渲染吞吐，据此定并发数和每轮规模。
4. 算法路线：全程 PPO 还是放置段 RL、残差策略或 DSRL。
5. 先定部署路线（R4）。

**C. 资源与协作**：GPU 表、共享启动器、AutoDL 排期。

**配置骨架（提案未批准，未运行）**

```yaml
# ===== 造数据（提案未批准）=====
datagen:
  env: v007_train_sub          # 训练专用子类；冻结的 6 个 v007 文件 sha256 不变
  render_profile: frozen_v007  # 待定：或 v007_render_corrected_v1（需批准，作第二环境）
  manifest: train_rand_v1      # 只用 train 底座；种子段与 devset 910000–912099 不重叠；开工前冻结 sha256
  randomize: {pose: official_full, mass: official, friction: official, lighting: official}  # AGENTS 例外 1
  action_source: TBD           # scripted_teacher(特权位姿) | policy_rollout+success_filter
  output_schema: same_as_train_hdf5   # 标注 sim_generated，方法说明中申报
  isaac_procs_max: 2           # 经共享启动器，按卡 slot 锁

# ===== RLinf（提案未批准）=====
cluster:
  component_placement: {env: 0-0, rollout: 0-0, actor: 1-1}   # 仅 AutoDL；需用户排期
env.train:
  env_type: tower_v007         # overlay；只在 chunk 边界渲染 3 路策略相机；相机/物理/阈值冻结
  total_num_envs: 4-8          # 1–2 个 Isaac 进程 × 4
  max_episode_steps: 2112      # 132 chunk；执行 2100 步，最后 12 步掩码
  auto_reset: false
  ignore_terminations: true
  manifest: train_rand_v1
env.eval:
  manifest: devset_pose_v1 + 7 条标称场景   # 只用于评测
  mode: E5_mean8_fixed_seeds
actor.model:
  checkpoint_family: TBD       # MT30000 | E1_events_hold | MT_v2_final（需对应适配器）
  precision: fp32              # 等 R1 的新门槛通过后再考虑 bf16
  action_dim: 16
  num_action_chunks: 16
  num_steps: 10
  torch_compile: false         # 直到 GELU 补丁做成固定版本并覆盖编译路径
  gelu_compat: jax_gelu_tanh_v2   # 两个函数都替换，每个 worker 启动断言
  openpi:
    config_name: pi05_tower    # 用 Tower 自己的 transforms（center/scale+clip、PIL 224、层后缀、128 token）
    num_images_in_input: 3
    noise_method: flow_sde
    noise_level: 0.1-0.2       # 预先登记；上游默认 0.5
    train_expert_only: true
    logprob_dim_mask: active_<task>[:16]   # Task3-2 屏蔽左臂和左夹爪
  add_value_head: false        # 改用独立的特权 critic
algorithm:
  adv_type: gae
  reward_type: chunk_level
  logprob_type: chunk_level
  gamma: 0.99                  # 每个 chunk 1.6 s
  gae_lambda: 0.95
  clip_ratio: 0.1-0.2
  update_epoch: 2
  kl_to_reference: ">0"
  chunks_per_iter: 1000-4000   # 受渲染吞吐限制
reward:                        # 只在训练期使用
  dense: 由特权位姿算每个 chunk 的进度，扣 ODR
  terminal: 冻结 v007_metrics 在 t=210 s 的判定（5 mm / 5° / 静止）
  success: v007_metrics.task_success
critic:                        # 只在训练期使用，交付前剥离
  inputs: [block_poses, goals, q, qd, gripper, time_remaining, event_counters]
actor.optim: {lr: 1e-6~5e-6, value_lr: 1e-4, clip_grad: 1.0}
deploy: TBD                    # pytorch_serving(过 R1 新门槛) | orbax_export(往返逐位校验)
```