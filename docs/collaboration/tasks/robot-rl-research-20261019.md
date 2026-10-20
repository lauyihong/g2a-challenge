# robot-rl-research-20261019

- 任务 ID：robot-rl-research-20261019
- 负责端/会话：Codex，本对话机器人 RL 深入调研。
- 用户授权范围：研究当前机器人强化学习的基础、常见框架与实现方法；结合 tower-challenge 给出建议。
- 状态：公开文献与官方框架调研完成；工程与实验建议均未批准执行。
- 更新时间（UTC）：2026-10-19T20:54:22Z
- 文件范围：本任务记录；研究完成后追加 PROJECT_LOG.md 的讨论结论与来源。
- 远程作业/资源：无；不启动或接管训练、仿真、服务。
- 已读证据：AGENTS.md、docs/COLLABORATION.md、PROJECT_LOG.md 最新条目、architecture-pipeline-sim 与 isaac-scene-research 任务记录。
- 研究证据：已核验的论文、作者项目页及官方仓库/文档见下方一手来源。
- 阻塞：无。
- 下一步：基于已完成的路线与框架比较继续讨论；工程实施另行登记。
- 接手记录：本轮仅领取独立文献研究范围，已有场景诊断及精度/MT 任务归属不变。


## 调研结论与适用边界

1. 基础是序贯决策、actor/critic、闭环交互与奖励；VLA 是可选策略先验，不是所有机器人 RL 的必要前提。区分状态运动控制、视觉操作和 VLA 后训练。
2. PPO 适合可大量并行采样的训练；SAC/离线到在线 RL 重用经验，常用于昂贵的真机或视觉交互。示范与人工纠错减轻探索问题，但收集数据再 BC 不自动构成 RL。
3. 框架分层：Isaac Sim/MuJoCo/SAPIEN 是仿真底层；Isaac Lab/ManiSkill/MuJoCo Playground 组织任务；RSL-RL/rl_games/skrl/SB3 是算法实现；RLinf 编排大模型 rollout/env/learner；SERL/HIL-SERL/LeRobot 提供真机数据与训练工作流。支持具体模型、环境和算法不代表任意组合可直接运行。
4. VLA RL 不能机械照搬普通高斯 PPO。DPPO 对去噪过程做策略优化；pi_RL 的 Flow-SDE/Flow-Noise 处理 flow 策略探索与似然；RECAP 用价值估计与优势条件学习；RLT 用训练得到的紧凑表示及小 actor/critic；DSRL 在冻结策略的初始噪声空间训练小策略。FQL 和 Q-chunking 是另一类值得学习的离线到在线方法。
5. 当前项目建议（未批准）：保留 v007，先定义独立训练 adapter、只含合法观测的 actor、训练专用特权 critic/reward、冻结 train/dev manifests；测真实多相机闭环吞吐、reset、奖励与 5 mm 判定一致性，再选择 RLinf 的 pi 系列直接后训练或轻量策略路线。此前精度方案排除的 hybrid 不因本调研自动重新获批。
6. 重要工程点：网络预测 horizon、实际执行 chunk、训练决策步分开；累计奖励和 bootstrap 必须对应实际执行步数；终止与时间截断语义明确。E5 确定性评测不等于训练取消探索；DSRL 等改变噪声语义的候选需另行预登记公平推理规则，不能强制抹掉其学习的噪声。
7. 局限：未安装或运行外部框架，未做本项目性能复现，未核验远程资源。论文或仓库报告的性能不是 tower-challenge 成绩，也不能直接推出所需 GPU/时长。当前开发集与官方评测不得用于训练或反推场景。

## 一手来源（2026-10-19 在线核验）

- PPO：https://arxiv.org/abs/1707.06347
- SAC：https://arxiv.org/abs/1801.01290
- IQL：https://arxiv.org/abs/2110.06169
- 非对称 actor-critic：https://arxiv.org/abs/1710.06542
- Isaac Lab：https://isaac-sim.github.io/IsaacLab/main/source/overview/core-concepts/task_workflows.html
- RSL-RL：https://github.com/leggedrobotics/rsl_rl
- rl_games：https://github.com/Denys88/rl_games
- skrl：https://skrl.readthedocs.io/en/latest/
- SB3：https://stable-baselines3.readthedocs.io/en/master/guide/algos.html
- ManiSkill：https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/quickstart.html
- MuJoCo Playground：https://arxiv.org/abs/2502.08844
- MuJoCo Warp：https://mujoco.readthedocs.io/en/latest/mjwarp/
- SERL：https://serl-robot.github.io/
- HIL-SERL：https://hil-serl.github.io/
- LeRobot：https://huggingface.co/docs/lerobot/hilserl
- RLinf：https://github.com/RLinf/RLinf
- pi 系列 RL 配方：https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/pi0.html
- pi_RL：https://arxiv.org/abs/2510.25889
- DPPO：https://diffusion-ppo.github.io/
- RECAP：https://www.pi.website/blog/pistar06
- RLT（2026-03-19）：https://www.pi.website/research/rlt
- DSRL：https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/dsrl.html
- FQL：https://arxiv.org/abs/2502.02538
- Q-chunking：https://arxiv.org/abs/2507.07969
- TD-MPC2：https://arxiv.org/abs/2310.16828

## 下一步更新

等待用户围绕路线继续讨论；不据此启动训练、变更服务或改动冻结评测。需要工程实施时，先核对最新协作记录、资源授权和实际状态。

## 2026-10-19T21:06:04Z：GitHub 框架选型续研（执行中）

用户要求自主研究 GitHub 等来源并判断当前最合适的框架。范围：仓库实现、模型/环境适配、维护与复现证据，结合现有代码给出排序；不启动训练、不安装依赖、不占用远程资源。负责端仍为本 Codex 会话。

已读最新共享记录。新的本地核对发现：环境提供四路相机，但 MT v2 训练入口 CAMERAS 实际为三路；训练与现有 E5 服务使用 JAX/OpenPI。因此后续适配需区分官方四路观测协议与候选实际消费的相机子集，并审核 JAX 到 PyTorch 的权重/数值迁移。

## 2026-10-19T21:08:17Z：GitHub 框架选型完成

- 状态：源码/配置/维护证据调研完成；未安装或执行外部框架。
- 证据：docs/collaboration/evidence/robot_rl_framework_audit_20261019.json。读取了10个仓库的实时元数据，并检查RLinf、ReinFlow、SimpleVLA-RL、LeRobot、OpenPI的目录树，以及RL4VLA说明、相关实现、发布、issues和CI。
- RLinf核对commit：196d40b6dec6f7a4063edee31cfeaa6ca0ee435a。最新正式release为v0.3（2026-07-15）；本次源码来自main，不把main文档、v0.3和容器0.4标签当作同一冻结版本。
- 选型判断：主训练首选RLinf；独立小策略/SAC基线优先skrl；Isaac Lab用于环境组织并继续保持v007冻结；LeRobot/HIL-SERL适合作为后续真机/纠错路线。ReinFlow的pi系列实现指向RLinf，不算独立可直接替代的主框架；SimpleVLA-RL/RL4VLA围绕OpenVLA，不值得为框架更换现有pi0.5。
- 已确认RLinf有pi0.5+IsaacLab堆块PPO配置、环境封装、E2E测试配置、JAX/Orbax转PyTorch工具，默认模型配置可只训action expert。存在测试配置不等于本次跑通；最近可见main CI只确认Lint/Commit Check。
- 适配差异：本地实际三路224图像、18维动作、horizon16、padding32、token128及自定义npz归一化；上游IsaacLab示例两路图像、7维末端动作、夹爪sign化，不能直接复用。
- 实质风险：#1725报告GELU数值差异，当前utils.py也可见无tanh参数的F.gelu；需迁移前固定输入/噪声检查推理等价性，不推断对本模型的影响。上游success_once依据step_reward>0，稠密奖励必须与真实成功判定分离。RLT仿真示例使用peg相对位姿自动切换actor/reference，交付评测禁止原样采用。安装脚本使用RLinf/IsaacLab fork并调整依赖，必须独立环境，不能覆盖现有v007环境。
- 建议首个实验：RLinf+Tower独立adapter+现有v007，先做迁移等价性和完整rollout检查，再试Flow-SDE PPO/train_expert_only。此为未批准提案，未占用GPU、未改环境、未训练。特权critic不是上述PPO示例自动提供的开关，若要用需额外实现与输入隔离审计。
- 下一步：可据此开展具体接入设计；既有精度、MT、场景诊断任务归属及资源授权不变。
