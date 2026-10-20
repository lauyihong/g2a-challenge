# 把 E1 的基座换成 MolmoAct2：可行性和计划（10-20，只做了只读调研）

结论：有风险。可以做，但只适合当 E1 主线之外的一条并行支线。最早 10-22 才能拿到能和 E1 配对比较的 v007 结果。这次没有下载任何东西，没有占卡，也没有改服务器。计划还没获批，所以没有写进 PROJECT_LOG 和协作记录。标"估"的数字是我推算的，"未知"的要实测。来源代号列在文末。

## 0. 先更正任务描述里的几个前提
- **E1 只用 3 路相机**：left_back、left_wrist、back_wrist，right_front 从来没用过（comparison_data.py:11；pi05_v2_20261013/pi05_v2_policy.py:17）。三路都直接拉伸到 224×224（comparison_data.py:39）。
- **训练时状态和动作是 18 维**（16 维关节和夹爪，加 2 维升降），发给官方的动作是 16 维（comparison_data.py:30-31；tower_current_adapter.py:130-137）。
- **真正在动的只有 8 维**：back 臂 7 个关节加 back 夹爪。其余维在 loss 里置零（pi05_v3_20261014/comparison_pi05_v3.py:116），推理时填训练均值（pi05_v3_policy.py:48-52）。
- **推理超时是 180 秒，不是 60 秒**（closed_loop_20261012/task3-2_track_10hz.json:74），所以推理延迟不是硬约束。

## 1. 为什么判"有风险"：三个决定性原因
1. **整套技术栈都要换，工程量约 1.5–2 天。**
   - MolmoAct2 基于 PyTorch，要 transformers 5.x 和 LeRobot v3 数据格式（[LRpy]、[GH] pyproject）。
   - 我们的 openpi/JAX 训练器用不上，数据转换器和服务里的预测部分都得新写。
   - 服务器上现在没有能用的环境，也没有 LeRobot 格式的数据集。openpi 环境里是 lerobot 0.1.0 和 transformers 4.53.2，和它冲突（vendor/openpi pyproject.toml:70）。
2. **没有证据说明它在 40 条示范上能赢 pi0.5。**
   - 论文里它胜过 pi0.5 的结果都来自大数据：LIBERO 每套 500 条，RoboEval 总共 3000 多条，真实 YAM 没公布条数（[P] 表 8、17、19；arXiv 2507.00435）。
   - 论文没有做过 50 条左右示范的实验。
   - 我们现在卡在放置时 5–8 mm 的横向误差：E1 在 v007 三种子上，5 mm 内放置成功率（PSR@5mm）是 0.52。换基座能不能改善这一点，不知道。
3. **时间和卡都紧。**
   - **GPU4**：现在空着（08:37 实测），但已经预留给 MT v2 对照组，对照组放哪张卡还等你定（claude-main-20261019.md:14）。
   - **GPU0–3**：要等 MT v2 第二阶段跑完。第二阶段 19200 步，每步约 1.35 秒，约 7.2 小时（launch_mt2.sh:38；PROJECT_LOG.md:1560），预计 20:00–20:30 UTC 才空，对照组也在等这四张卡（PROJECT_LOG.md:1561）。
   - **训练时长**：单卡跑完和 E1 同样多的训练量，估计 11–23 小时。

**还有一个可能直接卡住的技术问题，冒烟时要先查**（这是推断，没验证过）：
- LeRobot 给的显存表里，单卡全量微调、batch 8 只占 48.3 GiB（[LRen]）。按 5.44B 参数反推，只有参数、梯度和优化器状态全部是 bf16 才放得下。
- 论文用的是 fp32 主权重（[P] 附录 B.1）。
- 如果真是纯 bf16，E1 第二段 5e-6→5e-7 这种很小的学习率，大部分更新会被舍入掉。
- 要做 fp32 主权重的全量微调，光状态就约 87 GB，再加激活，一张 96 GB 的 H20 放不下。只能用原版仓库的多卡分片（FSDP2）方案，也就要用到 GPU0–3（[TL]）。

## 2. E1 的各项怎么搬到 MolmoAct2 上

| 项目 | E1 现在 | MolmoAct2 上怎么做 | 要改或要验证 |
|---|---|---|---|
| 动作 | 18 维，有效 8 维，每次 16 步，10 Hz | 动作最多 32 维（补零加掩码），最多 30 步（[CFG]）。建议只训 8 个有效维，其余维由服务端填训练均值，和 E1 推理时一样；每次输出 16 步（[LR]） | 左臂动作在示范里是常数（audit.json 里最小值等于最大值），一做分位数归一化就会除以零。只训有效维正好避开 |
| 夹爪 | 单位米，0 到 0.1 | 名字里带 "gripper" 的维默认不归一化，而且值必须在 [-1,1] 内（[LRproc]） | 打开 normalize_gripper，让它和 E1 一样做分位数归一化 |
| 状态 | 18 维归一化后分成 256 档，变成提示词里的 token（comparison_pi05_v3.py:106-114；unit_test_mt_prompt_aug.py:549） | 机制完全相同：每维按 1%–99% 分位数归一化后分 256 档（[CFG]、[LRproc]） | 能直接对上。常数维要去掉，或确认不会算出 NaN |
| 两个事件计数器（距上次夹爪事件的步数、松手次数） | 拼在状态后面（pi05_v3_phase.py:50-104） | 作为状态的最后两维 | 会再被分位数归一化一次。要确认松手次数 0/1/2 落在三个不同的档，步数计数在 300 步内不会顶到头 |
| 相机 | 3 路，224×224 | 每路拉伸到 378×378，196 个 token，路数不设上限（[CFG]） | 第一轮直接用现成的 224 数组，朝向和 E1 完全一样。第二轮再试原生分辨率或加第 4 路 |
| 相机朝向修正 | 服务端把 left_back 转 180 度（serve_v4.py:49-65） | 不变，仍放在服务端 | 转换后和现成数组 images.npy 逐像素对照 |
| 指令 | 训练用数据集里的指令，服务时用官方指令（comparison_pi05.py:25；pi05_v3_candidate.py:96） | 和 E1 保持一样，另外加上机器人描述和控制方式（"absolute joint pose"）（[LR]） | 无 |
| 训练量 | 先 15000 步、batch 8、学习率 1e-5→1e-6，再 7500 步、5e-6→5e-7。合计 18 万样本，约 7.8 遍（共 22,973 个训练窗口） | 单卡 batch 8 就照抄步数；4 卡总 batch 32 就是 3750 步加 1875 步，样本数相同。学习率分组：语言模型 1e-5（和 E1 一样），视觉部分 5e-6，动作专家 5e-5（[P] 表 16） | 学习率分组还是全部 1e-5，需要你定 |
| 起始权重 | pi05_base | allenai/MolmoAct2 | 它的双臂版本 BimanualYAM 是 14 维、30 Hz 的另一种机器人，第一轮不用 |
| 推理 | 每次约 78 ms（实测日志） | H100 上开 CUDA graph 约 179 ms（[P] 6.8 节），H20 上未知 | E5 规定的 mean8 模式（8 次噪声取平均）要自己写。接口只接受 torch.Generator，用官方给的 sample_seed 播种（[MOD]） |
| 服务 | 官方 websocket 协议（tower-infer-v1） | 沿用 tower_protocol.py 和现有的校验、朝向修正、计数器、done-hold 100、身份清单，只换预测部分（tower_current_adapter.py:142-206；pi05_v3_candidate.py:47-124） | 身份清单里加入 torch、transformers、lerobot 的版本和模型文件 |

## 3. 步骤、时间和用卡（时间都是 UTC）

| # | 做什么 | 用卡 | 时间（估） | 检查点 |
|---|---|---|---|---|
| 1 | 在 `/nvme4/tower-challenge-training/molmoact2/` 下建新环境：Python 3.12（系统里只有 3.11.13），LeRobot 固定到一个 commit，torch cu128，transformers 5.4–5.5。经 hf-mirror 下载权重（21.8 GB，F32，5 个分片，commit e432d85f，[API]）。所有缓存放 /nvme4，根分区只剩 30 GB | 不用 | 2–4 小时，主要看下载速度（未知） | 能正常加载 |
| 2 | 写转换器：把 prepared/ 里 40 条训练、7 条验证示范转成 LeRobotDataset v3.0。10 fps，3 路相机；状态用有效维加计数器，计数器直接调用 E1 的 episode_features；动作取 8 个有效维。不读测试集 | 不用 | 3–5 小时 | 帧数和 data_protocol.json 一致；图像和计数器与 E1 输入逐位相同；记录 sha256 冻结 |
| 3 | 冒烟：全量微调 batch 8 跑 50 步，记录每步耗时、显存峰值、参数精度和单次推理时延 | GPU4，约 1 小时 | 10-20 晚 | G1 |
| 4 | 写服务：参照 serve_v4，用协议自测客户端把 reset 和 infer 走通。这只是接口自检，不算成绩 | 推理用 bf16 时不到 16 GB（[GH]） | 4–6 小时，和训练同时做 | 输入审计和身份清单 |
| 5 | 第一段训练：15000 步，batch 8，学习率从 1e-5 余弦降到 1e-6 | 单用 GPU4；或 20:30 后 GPU0–3 四卡跑 3750 步 | 单卡 7.5–15 小时，四卡 2–4 小时（按 E1 实测 1.22 秒/步乘 1.5–3 倍推算） | 离线验证：把动作误差换回原始单位，和 G42@15000（E1 第一段同步数的检查点）用同一个脚本比 |
| 6 | 用第一段的检查点在 v007 跑种子 0 的 7 个场景，对照 G42+hold | AutoDL 上 1 个 Isaac 进程 | 约 1–1.5 小时 | G2 |
| 7 | 第二段训练：7500 步，学习率 5e-6→5e-7 | 同第 5 步 | 单卡 3.8–7.7 小时 | 无 |
| 8 | v007 跑三个种子（0/42/43，共 21 回合、42 次放置），按 E5 规则和 E1 配对比较 | AutoDL | 约 2.5–3 小时 | G3 |
| 9 | 如果采用：打开官网路由和提交都由你本人操作（打开路由会重启网关） | 无 | 无 | 无 |

时间线：
- 10-20：批准后做完 1–4 步，当晚开始第一段训练。
- 10-21：第一段结束，过 G2，接着跑第二段。
- 10-22：三种子评测。
- 10-23 12:00：定去留。
- 10-24 到 10-27：最多再迭代一轮，比如原生分辨率、第 4 路相机或 LoRA。
- 10-28 起：不再开新的 MolmoAct2 训练。

## 4. 止损关口
- **G0（10-20 18:00）**：环境、权重、转换器逐位对照全部通过。最多顺延到 10-21 12:00，仍不过就停。
- **G1（冒烟）**：单卡 batch 8 不爆显存（或改成 batch 4 加梯度累积 2 后不爆）；loss 正常下降；每步不超过 3.5 秒；单次推理不超过 2 秒（mean8 模式不超过 10 秒）。如果参数确实是纯 bf16，下面三选一，由你定：
  - (a) 接受，并在报告里注明和论文做法不同；
  - (b) 等 GPU0–3，改用原版仓库的多卡 fp32 主权重方案；
  - (c) 停。
- **G2（10-21 约 18:00）**：
  - 第一段离线误差不超过 G42@15000 的 1.5 倍；
  - v007 种子 0 抓取成功至少 6/7，PSR@10mm 至少 0.50（G42+hold 的水平）。
  - 不达标就不跑第二段，直接停。
- **G3（10-23 12:00）**：三种子和 E1+hold+朝向修正配对比较。E1 是 PSR5 0.52、PSR10 0.98、双块都放好的比例（LHPR）0.76。采用条件：
  - 抓取全部成功，PSR10 至少 0.95；
  - 按 E5 规则逐场景配对的平均 3D 误差不比 E1 差；
  - PSR@5 不低于 E1 减 2/42。
  - 明显更差就停，马上还卡。单个种子的 PSR5 会在 0.14 到 0.79 之间波动，不按单种子排名。
- **硬止损（10-26 00:00）**：到时还没有能采用的结果，就结束这条线。
- **其他风险**：
  - MolmoAct2 的三套代码分别要求 transformers 4.57、5.3 以上和 5.4–5.5，互相冲突。
  - LeRobot 0.6.1 和 main 分支的参数名不一样（[LR] 对比 [LRen]），必须固定 commit。
  - 官方 YAM 数据里夹爪状态和动作对不上（GitHub issue #22），我们转换时也要核对夹爪。
  - HF 的 trust_remote_code 会执行模型仓库里的代码，所以优先用 LeRobot 自带的实现。

## 5. 需要你明确批准
1. **下载**：
   - allenai/MolmoAct2 权重，约 21.8 GB；
   - MolmoAct2-FAST-Tokenizer，大小未知；
   - Python 3.12 和 LeRobot、torch、transformers 5.x、peft、scipy，合计几个 GB。
   - 全部走镜像，存到 /nvme4。不用 /nvme4/chenyiyang 下别人的 lerobot。
2. **许可和比赛规则**：
   - 代码是 Apache-2.0，另有 Ai2 负责任使用准则（[GH] LICENSE；[LR]）；HF 模型卡上没写许可（[API]）。
   - 预训练数据的许可未知。
   - 比赛是否允许用这个基座、方法说明里怎么申报，需要你确认。向组委会问询要你本人发。
3. **GPU**（都由你定）：
   - 现在把 GPU4 给它？这会推迟 MT v2 对照组。
   - 20:30 以后 GPU0–3 给它还是给对照组？
   - v007 评测服务放哪：GPU4 上留一块，还是用 GPU7 剩余约 16 GB？GPU7 上正跑着 e2hc 和 E6aux 评测。GPU6 不动；GPU5 留给 F1（约 17:30 开训，要求整卡为空）。
4. **AutoDL 的 v007 名额**：最多 1–2 个 Isaac 进程，你的造数据作业优先，需要和对端会话协调。
5. **几处和 E1 配方不同的地方**，括号里是我的建议：
   - 学习率：分组，还是全部 1e-5（建议分组）；
   - 动作：只训 8 个有效维，还是 18 维（建议 8 维）；
   - 第一轮数据：用 224 的现成数组，还是原生分辨率（建议 224 数组）；
   - 训练方式：全量微调，还是 LoRA（建议全量，LoRA 只在爆显存时备用）；
   - 评测模式：mean8 要写补丁（建议写）。

## 6. 还不知道、要实测的
- 在 H20 上的训练速度、推理时延和显存，尤其是 4 路相机时。
- LeRobot 全量微调有没有保留 fp32 主权重。
- 官方微调有没有同时训练离散动作 token：论文表 13 说有，LeRobot 文档说只用连续动作。
- 参数量对不上：论文表 15 各部分合计约 5.06B，HF 上是 5.44B。
- 40 条左右示范时它和 pi0.5 谁强，目前查不到任何结果。

来源：
- [P] https://arxiv.org/html/2605.02881v2
- [LR] https://huggingface.co/docs/lerobot/main/en/molmoact2
- [LRen] https://huggingface.co/docs/lerobot/en/molmoact2
- [LRproc] https://github.com/huggingface/lerobot/blob/main/src/lerobot/policies/molmoact2/processor_molmoact2.py
- [LRpy] https://github.com/huggingface/lerobot/blob/main/pyproject.toml
- [GH] https://github.com/allenai/molmoact2 （README、LICENSE、pyproject.toml、issue #22）
- [TL] https://raw.githubusercontent.com/allenai/molmoact2/main/experiments/launch_scripts/train_lerobot.py
- [CFG] https://huggingface.co/allenai/MolmoAct2/raw/main/config.json 和 processor_config.json
- [API] https://huggingface.co/api/models/allenai/MolmoAct2
- [MOD] https://huggingface.co/allenai/MolmoAct2/raw/main/modeling_molmoact2.py

本地文件：
- C:\Users\arche\Documents\tower-challenge\AGENTS.md
- C:\Users\arche\Documents\tower-challenge\docs\collaboration\tasks\claude-main-20261019.md
- C:\Users\arche\Documents\tower-challenge\multitask_v2_20261019\evaluation\launch_mt2.sh
- C:\Users\arche\Documents\tower-challenge\pi05_v3_20261014\comparison_pi05_v3.py
- C:\Users\arche\Documents\tower-challenge\pi05_v3_20261014\pi05_v3_policy.py
- C:\Users\arche\Documents\tower-challenge\closed_loop_20261012\task3-2_track_10hz.json

=====CRITIC=====
**对抗审查结论：方向成立，但这份计划已经落后于实际进度，有 3 处事实错误、4 个缺失步骤，最大风险是纯 bf16 训练会把大部分参数更新舍入掉，可能悄悄得出假阴性。**

**一、事实错误**
1. **计划已经过时，和正在跑的配置冲突。**
   - 计划写的是"未获批、没写进 PROJECT_LOG"，推荐全量微调、batch 8、15000+7500 步、训练用数据集指令。
   - 但 PROJECT_LOG.md:1677-1692 写着：用户 09:0x 已批准环境、下载和 GPU4。wf_0ac046e8 正在搭建 lerobot 0.6.1，配置是 LoRA 加全量动作专家、batch 16、11,250 步、用官方指令。
   - 第 5 节的第 1、3、5 项大部分已经定了。应该改成审查已启动的配置，不要再另提一套方案。
2. **G3 的 E1 基线用错了模式。**
   - 0.52 / 0.98 / 0.76 是 sample 模式的旧结果（PROJECT_LOG.md:1119）。
   - E5 现在规定用 mean8（PROJECT_LOG.md:1533），E1 在 mean8 下是 PSR5 31/42 = 0.74、TSR 10/21（PROJECT_LOG.md:1665）。
   - 所以不劣门槛应是 ≥29/42，不是 0.52−2/42。
   - G2 的"G42+hold PSR10 0.50"也是 sample 模式、没开 camfix 的结果（PROJECT_LOG.md:893），和 mean8 加 camfix 的候选不在同一口径。
3. **参数默认值写的是 main 分支的，但实际装的是 0.6.1。**
   - v0.6.1 默认是全量微调：`enable_lora_vlm=False`，`scheduler_decay_steps=100_000`，`decay_lr=1e-6`（https://raw.githubusercontent.com/huggingface/lerobot/v0.6.1/src/lerobot/policies/molmoact2/configuration_molmoact2.py）。
   - 计划引用的"默认 lora""24000"都来自 main（[LR]）。
   - 后果：如果 11,250 步不覆盖 decay_steps，学习率几乎不衰减，和 E1 的余弦退火对不上。

**次要问题**
- 0.14–0.79 是 E4 的种子波动范围，E1 是 0.43–0.64（PROJECT_LOG.md:1133）。
- comparison_pi05_v3.py:116 是把无效维的目标置 0，不是从 loss 里去掉；loss 仍对 32 维取平均（同文件 :200）。
- "常数维一做分位数归一化就除以零"只看了一条 episode 的 audit.json，属于推断，没有验证。

**二、缺失步骤**
1. **图像增强没对齐。** E1 用了 openpi 自带的增强（comparison_pi05_v3.py:200）。0.6.1 的 molmoact2 配置里没有增强字段，LeRobot 默认关闭增强。要显式打开，否则和 E1 不可比。
2. **计数器应固定归一化统计。** E1 的计数器已经在 [-1,1] 内，拼接后不再归一化（comparison_pi05_v3.py:112）。MolmoAct2 应给这 2 维写恒等统计，不要再算一次 q01/q99。
3. **服务端要带全 0.6.1 的文件。** 0.6.1 的推理没有零噪声选项（modeling_molmoact2.py v0.6.1）。mean8 补丁和 processor/norm 文件都要写进身份清单。
4. **v007 评测要排队。**
   - E6/AUX 的评测已经在排队，目前因为用户的渲染占着 AutoDL 而暂停（PROJECT_LOG.md:1674）。
   - AutoDL 截止前主要给 D1 造数据（PROJECT_LOG.md:1626）。
   - 每个 Isaac 进程每小时约 10–13 个 episode（PROJECT_LOG.md:1601）。
   - 计划没算排队时间。

**三、时间估计过于乐观**
- 第 1 节说工程量"约 1.5–2 天"，时间线却要在 10-20 18:00 前做完 1–4 步，两处自相矛盾。现在是 09:07 UTC，环境 2–4 小时加转换器 3–5 小时是串行的，再加冒烟，最早 15–19 时完成。
- 每步耗时按"E1 的 1.5–3 倍"推算没有依据：参数 5.44B 对比约 3.3B，每个样本采 K=8 个 flow 时间点（[LR]），改用 fp32 主权重还会更慢。G2/G3 的日期至少要后推半天到一天。

**四、最大单一风险：纯 bf16 训练会把大部分更新舍入掉（这条要看代码佐证，尚未实测）**
- **代码证据。** v0.6.1 按 `model_dtype`（默认 bfloat16）加载参数，forward 里没有 autocast，也没看到 fp32 主权重（v0.6.1 modeling_molmoact2.py）。论文用的是 fp32 主权重（[P] App. B.1）。
- **舍入的算术（我自己推算）。**
  - |w|≈0.01–0.03 时，bf16 的半个 ulp 约 3e-5 到 6e-5。
  - Adam 每步的更新约为 lr×O(0.1–1)。
  - 所以 1e-5 量级的更新（VLM，以及衰减后的动作专家）大多会被舍掉。
  - 这个问题不只出在第二段，第一段也有。
- **为什么危险。** peft 的 LoRA 适配器可能是 fp32，验证 loss 照样会下降，问题不会自己暴露。最后很可能误判成"MolmoAct2 不如 pi0.5"。
- **低成本的验证与修法。**
  - 冒烟时统计每个参数组一步之后"完全没变"的参数比例。
  - 改成 `model_dtype=float32` 加 accelerate `--mixed_precision=bf16`。LoRA 路线下冻结的 VLM 约 19 GB，动作专家连同优化器状态约 10 GB，单张 H20 应该装得下，但显存和速度都要实测。