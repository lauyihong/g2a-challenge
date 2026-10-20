# RLinf / pi0.5 / v007 接入

- 任务 ID：rlinf-integration-20261019
- 负责端/会话：Codex，robot RL 选型原会话（2026-10-19 用户授权实施）
- UTC 更新时间：2026-10-19T22:18:30Z
- 状态：第三轮完成：权重转换与 FP32 数值检查通过，冻结 v007 独立10秒工程闭环通过，真实7观测对照全部通过；BF16仍未通过，未替换生产服务。完整RLinf runtime、RL训练与正式策略评测未运行。本任务作业已退出，临时服务/隧道关闭。
- 用户授权：选 RLinf，自主推进现有 pi0.5 与 v007 接入；先权重转换和等价验证；不动正在运行的训练和官方服务。
- 文件范围：本任务文件、独立 rlinf_integration_20261019/，阶段事实追加 PROJECT_LOG.md。原策略、v007、训练和部署目录只读。
- 远程资源：Aliyun /nvme4/tower-challenge-training/rlinf_integration_20261019，模型始终CPU四核低优先级；AutoDL /root/autodl-tmp/tower_sim/rlinf_integration_20261019，经既有isaac.lock短时使用GPU0完成仿真，结束后无GPU计算进程。未使用训练服务器GPU，未动已有训练或服务。
- 固定上游：RLinf 196d40b6dec6f7a4063edee31cfeaa6ca0ee435a。
- 证据：前期源码审核 docs/collaboration/evidence/robot_rl_framework_audit_20261019.json。
- 约束：不装上游全量 IsaacLab 依赖到现有环境；不改冻结 v007；不重启/探测官方推理端点；不读 test；不把转换/接口验证当作 RL 或闭环成绩。
- 初步验证设计：固定合法图像/指令/关节输入和显式噪声；核对所有权重映射、输入张量、单步速度场、相同步数的动作，分开原生 float32 和服务精度。预处理、三路相机、18/32 维 padding、16 步 chunk、128 token 均按当前策略实现。
- 已知风险：上游 GELU 实现差异；自定义归一化与事件输入；上游示例两相机/7维动作不适用。zero1 先前未通过 E1 近似均值门槛，不把 zero1 当等价替代 sample10。
- 当前技术限制：BF16融合/舍入候选v4、v5仍未通过预注册门槛，十步最坏关节差分别0.002754/0.004193 rad，门槛0.001 rad。CPU FP32通过不能替代生产BF16/目标GPU验证；10秒接线验证不是任务成绩。
- 下一步：在独立资源上验证目标GPU精度/吞吐与生产BF16差异，再推进完整RLinf运行时及训练接口。当前没有排队、运行或自动调度后续RL作业，不能把本阶段当作RL已开训。

## 接手记录

- 2026-10-19T22:18:30Z：第三阶段收尾完成，42份新增证据本地sha256全通过，前两轮37+31份保持不变，52个Python文件AST通过。官方七服务PID/启动时间与第一阶段相同，原权重/服务文件/vendor不变。详细结论如下，交付PHASE3_REPORT.md及reports/v3/summary.json。

- 2026-10-19T22:16:33Z：独立10秒仿真完成、AutoDL无GPU计算进程、临时server/tunnel已关闭。原Isaac app.close导致包装器finally未执行，原running/failed记录保留；独立进程核对100动作/101状态/7请求及冻结哈希通过。100动作共1600值与模型chunk后处理逐位一致。原JAX FP32对实际7观测的数值复核正在CPU运行，完成项已通过；尚未将整项标为完成。无服务/训练变更。

- 2026-10-19T22:08:39Z：核验AutoDL两GPU均0MiB、无计算进程、既有isaac.lock无占用。登记独立FP32工程短跑：冻结train场景000001、seed42、1环境、10秒、官方图像朝向，使用既有isaac_run.sh及锁；原v007源码/场景只读，新shadow与结果位于AutoDL独立rlinf_integration_20261019目录。Aliyun模型继续CPU-only，计划短时专属loopback端口/隧道，结束清理。本项验证真实观测→模型→chunk→physics链，不作为BF16等价通过或策略成绩；BF16失败门槛保持。

- 2026-10-19T21:59:24Z：用户要求继续处理、完成后告知。继续第三轮 CPU 独立诊断，新增证据写 reports/v3，前两轮代码/报告冻结。先定位 Gemma 单层误差，再决定兼容实现；未经验证不推进候选至正式服务。现场原四策略/hold服务active，GPU分配未变，未领取GPU。

- 2026-10-19T21:50:08Z：第二轮四案例 BF16 复测结束，八组（每案例1/10步）均未通过，不放宽门槛。已完成算子/逐层/参考特征隔离诊断；最后一步独立 FP32 WebSocket 验证执行中。只申请系统随机分配的 localhost 临时端口，结束自动关闭；沿用原协议校验和 sample_seed，JAX 只生成规范噪声，模型为 PyTorch/RLinf CPU。无 GPU、Isaac 或 RL 作业；官方服务未操作。证据写 reports/v2，首轮 manifest/报告保留。

- 2026-10-19T21:38:26Z：用户要求“独立进行”，继续自主定位BF16并推进独立v007接入，保留不影响训练/官方服务的限制。本轮先CPU逐算子/逐层诊断；初轮reports与manifest保留，新增证据写reports/v2。尚未领取GPU或启动仿真。

- 2026-10-19T21:11:48Z：已读共享协作规则、最新日志和研究任务；保留其他会话未提交修改。用户本轮授权取代研究任务中“未批准实施”的旧状态，但不扩大 GPU 授权。

## 2026-10-19T21:18Z 阶段进度

- 21:12:27Z 现场核对：hold、MT30000、E1hc、E2hc、网关、隧道均 active；未对端点发推理请求。GPU0–4 当时近空闲但未领取；全阶段 CPU only。
- 固定第一份源：comparison_mt/runs/pi05mt_t123_s42_20261015/checkpoints/30000，包含 Task3-2，无阶段计数扩展，非正在训练的可变 checkpoint。
- 独立远端目录 /nvme4/tower-challenge-training/rlinf_integration_20261019，源码已固定。读取现有 OpenPI Python 环境依赖但不安装/改写；namespace loader 仅绕过 RLinf 分布式运行时包初始化，实际转换器和模型源码仍取固定 commit，不代表完整 RLinf actor runtime 已跑通。
- 转换已完成：3,353,433,872 参数元素、667 输出张量、序列化逐位一致、模型 strict load 通过、源文件前后哈希一致。输出 model.safetensors sha256 e5701bc41e29f472f5339b6cd79eea149edc94003a87755e5ad56d75377c1149。证据远端 reports/conversion.json。
- 4 个 train 观测输入逐位等价通过：Task3-2 第一训练 episode 的帧0/294/587，Task1-2 第一训练 episode 帧0。只读取 images.npy 与 state.npy，无 actions、物体真值、HDF5 或 test。证据 reports/input_equivalence.json。
- JAX float32 固定噪声参考推理执行中，systemd unit tower-rlinf-jax-fp32-20261019；四核 CPU、Nice19、96GiB内存上限、ProtectSystem=strict、唯一可写本任务目录。转换 unit 已退出成功。未运行 RL、仿真或闭环评测。
- 验收门槛在 acceptance.json 预登记；上游原版与任何兼容补丁分别保留证据；现有服务是 bf16，float32 通过也不能当作生产服务等价通过。

## 2026-10-19T21:27:11Z 本轮验收结论

- 权重逆映射独立审计：51 个源叶子、667 个输出张量、3,353,433,872 个元素全部逐位一致，无未覆盖输入或输出。conversion/inverse_mapping 报告保留。
- 原 RLinf 在 FP32 的第一组单步输出 RMSE=1.746e-4，超过预设1e-4。源码确认 SigLIP 与 Gemma 的 exact GELU 和原 Flax 默认 tanh GELU 不一致；仅在本进程应用具名 `jax_gelu_tanh_v1`，原 vendor 不改。
- 修正后的 FP32：4 train 观测 × 1/10 两种采样步数，共8组全部通过。10步最坏归一化动作 max_abs=8.940696716308594e-7，最坏关节误差5.364418029785156e-7 rad，夹爪1.4901161193847656e-8 m。这里只是固定输入数值检查，不是物理末端误差或闭环成功率。
- BF16：单案例10步，原版关节最大差0.002254307270050049 rad，GELU修正0.0018348097801208496 rad，进一步恢复embedding/norm精度0.0014905333518981934 rad，均超过预先登记0.001 rad门槛；三版整体均failed。最后版本单步反而更差，明确只保留诊断，不部署，不默默放宽阈值。
- v007静态桥接：合成480×640官方观测经过朝向、resize、state拼接、prompt后与原服务逐位一致；反归一化/inactive mask/18→16/官方边界限幅一致。测试未调用socket或Isaac；真实reset、chunk队列、terminated/truncated与reward仍未执行验证。
- `policy_core.py` 已封装 CPU FP32 核心，显式传入噪声；封装后case0十步输出与已通过的脚本逐位一致。不是完整RLinf Ray/FSDP/actor runtime，也不是生产服务。
- 最终核验：源checkpoint与原服务/track文件哈希不变，RLinf vendor git状态干净且pin不变。验证作业均结束，未用GPU，未运行仿真、训练或官方端点探测。服务现场状态记录在summary.json。
- 本地交付：rlinf_integration_20261019/README.md、reports/summary.json、reports/artifact_manifest.json、各原始报告；远端权重与fixtures不下载。初版compare_torch_v1.py存history；新版只新增BF16诊断选择。
- 范围限定：4个训练观测不是全分布等价证明；未做目标GPU数值/吞吐、服务随机数流、WebSocket或正式评测验证。此次没有新策略成绩。
- 本地交付核验：下载后按 artifact_manifest.json 独立重算37个代码/说明/报告文件的sha256，37/37匹配；17个Python文件AST解析通过。没有下载大权重或训练图像。

## 2026-10-19T21:51:37Z 第二轮验证结论

- 保留首轮全部证据；新增报告在 `rlinf_integration_20261019/reports/v2/`。所有计算强制 CPU、四核、低优先级，无依赖安装、GPU、Isaac 或训练作业。
- 算子定位：BF16 的 GELU、softmax、Dense 偏置相加的舍入边界不同。独立显式舍入实现分别在 65,536 个 GELU 测试值和 8,192 个 softmax 测试值上逐位一致；这是有限算子测试，不是全模型等价。
- 参数精度定位：上游先 BF16 量化再转回 FP32 会丢失原 FP32 参数信息。v3 从原 safetensors 恢复 stem、位置编码和归一化参数，而不是只改 dtype。首路相机编码入口不同元素由 75,338/294,912 降至 55/294,912；仍存在后续层差异。
- 使用相同 JAX 视觉特征的诊断仍不能通过动作门槛，说明误差不只来自视觉模块。该诊断明确标为非端到端验证，不可用作候选通过证据。
- v3 四个 train-only 案例 × 1/10步共8组均 failed。10步最大关节差依次为 0.001363933/0.004019022/0.001979351/0.001963973 rad，门槛保持 0.001 rad；1步最坏 0.010804117 rad。没有部署任何 BF16 诊断候选。
- 新增 `protocol_candidate.py` 与 `check_websocket.py`：沿用冻结协议校验/handler，真实 CPU FP32 模型与 localhost 随机端口通信。JAX 仅按原 fold_in(low32,high32) 生成噪声，神经网络使用 RLinf/PyTorch。metadata、reset、sample_index/sample_seed、float32[16,16] 动作与公布边界通过；reset 后动作逐位复现。三次推理约12.25/10.95/11.00秒，均小于180秒协议超时，但不代表实时控制性能。
- 临时服务随测试上下文关闭，第二轮作业全部结束。最终原 checkpoint/转换权重/原服务文件哈希不变，首轮37份文件不变，RLinf vendor 干净且pin不变；原hold/MT/E1/E2/网关/隧道的PID和启动时间与首轮一致。
- 未完成项：生产 BF16 等价、目标GPU验证、冻结v007真实闭环及完整RLinf分布式训练链。当前接入尚未完成生产验收；没有新增仿真成绩或RL训练结果。
- 本地交付核验：第二轮31个新增代码/报告哈希全部匹配，首轮manifest哈希不变；本任务根目录34个Python文件AST解析通过。大权重、输入图像和激活中间值仍只保存在远端独立目录。

## 2026-10-19 22:18 UTC：RLinf 第三轮完成——FP32 冻结 v007 工程闭环与真实输入等价

用户要求自主继续、处理后告知。本轮保留全部前期证据与门槛，未使用Aliyun训练GPU，未改变正在运行的训练、正式服务或冻结v007。完整说明：rlinf_integration_20261019/PHASE3_REPORT.md；机器可读汇总：reports/v3/summary.json。

- BF16进一步定位到JAX CPU XLA融合和中间舍入边界；有限算子逐位一致不能推导全模型等价。新增v4/v5具名诊断，vendor不改；四案例×1/10步仍不通过，十步最坏关节差分别0.002753854/0.004192963 rad，原门槛0.001 rad不变。失败候选没有部署或参与仿真。
- 使用已通过的FP32核心，经独立loopback服务与专属SSH隧道，连接AutoDL冻结v007。按既有isaac_run.sh与isaac.lock运行：train000001、seed42、1环境、10秒、官方图像朝向；只短时使用AutoDL GPU0，模型仍在Aliyun CPU四核低优先级。100动作/101关节记录/7模型请求完整；实际执行的100×16个动作与模型chunk后处理、顺序拼接及末段截断结果逐位一致，最大差0。
- 原JAX FP32用此次7个实际观测及相同显式噪声复算，7/7通过原acceptance.json。最坏归一化max_abs=1.102685928e-6、RMSE=1.033529926e-7、关节差3.576278687e-7 rad、夹爪差3.725290298e-8 m。它只证明这些有限输入的FP32数值一致，不是BF16或全分布等价。
- 平均CPU模型请求11.38秒，10秒仿真主循环98.30秒；不构成实时性能或完整任务成绩。仿真短跑不计策略验收，不开展候选挑选。
- Isaac app.close结束解释器，使包装器收尾未执行；原smoke_record.json保留running、live_execution.json保留failed（仿真退出码0，自己的server/tunnel均已停止）。新增独立进程verify_smoke_external.py核验保存轨迹、policy_id、次数、有限数值及冻结源码/场景/manifest前后哈希，smoke_verification.json为passed。原异常证据不覆盖；未来收尾验证必须在Isaac进程外执行。
- Actor实际读取官方三路图像、指令/task_variant、关节、夹爪；schema/step_index/sim_time_s和第四相机仅协议校验/记录。无物体位姿、未来示范或任务阶段输入。模拟器评分状态未送给actor。输入审计见v2/websocket.json与v3/live_ready.json，未读test或官方结果用于调参。
- 最终核验：原checkpoint/转换权重/原服务文件哈希不变，RLinf pin和工作树不变；七个既有hold/模型/网关/隧道服务PID和启动时间与第一阶段相同。独立模型、隧道和数值检查作业退出，AutoDL结束时无GPU计算进程。未安装依赖或探测官方推理端点。
- 本地交付：新42份代码/报告/HLO的sha256全部匹配，旧37+31份证据全部匹配，52个Python文件AST通过。大权重、图像和激活留在远端独立目录。第三轮包sha256：611fabb949d72b21f4a883f4e4ae4c45310b6c189a270eb443b1962b6fc4ccfb。
- 尚未完成：生产BF16与目标GPU数值/吞吐、完整RLinf Ray/FSDP actor/rollout、reward/critic/terminated/truncated与梯度优化器验证、RL训练和正式冻结评测。当前未启动或调度后续训练，不能把工程接通当作RL结果。

- 2026-10-20T00:25Z（Claude 追加，未改动上文）：Claude 应用户要求完成只读校对，结论和建议修正见 docs/collaboration/evidence/claude_proofread_isaac_rlinf_20261020.md。用户决定前，原有结论与门槛不变。
