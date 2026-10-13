# TOWER Challenge 项目记录

更新时间：2026年10月12日（America/New_York）。本文件是后续部署、数据准备、训练和评测的持续记录；完成新阶段后更新状态和结果。

## 目标与当前状态

目标：理解挑战，跑通策略部署和官方评测，再训练能完成积木任务的策略。

已完成：官方仓库、hold policy部署与接口自检、独立VNC、全部55条Task3-2数据校验、ACT/DP/π0.5首轮离线筛选及ACT候选导出。
当前：用户确认继续过夜且仅离线，第二轮稳健性验证已启动；状态见OVERNIGHT_STATUS.md，首轮结果见EXPERIMENT_RESULTS.md。正式仿真与官网提交未进行。
回复语言：始终中文。用户有本地4080 Super、AutoDL资源、Diffusion Policy和单臂pi0.5经验。

## 比赛与接口

官方仓库：https://github.com/yqi19/corl_challenge
训练数据：https://huggingface.co/datasets/tower-benchmark/TOWER-SimData
提交网站：https://challenge.tower-benchmark.com/

六任务：Tower Transfer、Cross Tower Transfer、Vertical Stacking，各有2层与3层。
输入：四路RGB、18维状态、prompt；输出：至少16×18绝对动作。10Hz执行前16步，再请求观测。单次超时60秒。升降机构指令在benchmark中不执行。
动作：concat(leader/qpos[16], lifter/action_mm[2])；顺序left、back；关节rad，升降mm。
示范30Hz，331条，225.27GiB。训练需按时间戳对齐10Hz，使用有效动作行，按episode划分验证集。
用户截图显示每任务10个episode，最多210秒仿真时间，每队最多6次同时排队或运行；这不等于总提交次数上限。

## 本地项目与凭证位置

项目：本文件所在目录（C:\Users\arche\Documents\tower-challenge；2026-10-13 从旧 Codex 嵌套路径迁出，见文末迁移记录）。
SSH私钥：C:\Users\arche\.ssh\aliyun_tower_deploy（新密钥，无口令）。旧aliyun_tower口令遗忘，不再使用。
策略API key：submission/API_KEY_PRIVATE.txt；只填官网密钥字段，不公开、不加入Git。
VNC密码：submission/VNC_PASSWORD_PRIVATE.txt（已随工作区迁入并 gitignore）；不公开。
文档不保存密码或私钥内容。

## 阿里云硬件与存储

SSH：root@101.132.253.253。
系统：Alibaba Cloud Linux 3。系统Python3.6.8；部署使用并行安装的Python3.11.13。
可见GPU：8×NVIDIA H20，每张97871MiB；查询时空闲。可见CPU：双路Xeon Platinum8469C，96核192线程。可见内存约2TiB。共享资源实际授权配额仍需核对。
磁盘快照：/剩余35G；/nvme4剩余429G；/nvme5剩余345G；/nvme3剩余209G；/nvme2已满。容量会变化。
新训练文件使用独立目录；不清理、覆盖其他项目。首轮只用单GPU。

## hold policy部署

服务器目录：/opt/tower-challenge-minimal。
策略：复制当前state为16步动作；无训练、无GPU，预计无法完成任务。
服务：tower-minimal-policy.service、tower-minimal-tunnel.service，systemd后台运行并设置开机启动。
策略监听127.0.0.1:8000；Cloudflare Quick Tunnel使用http2。
记录的公网地址：wss://saints-improvements-inn-consists.trycloudflare.com。
隧道重启会变更地址，提交前需确认当前地址并重新自检。
服务器凭证文件：/opt/tower-challenge-minimal/policy.env（权限600）。

公开域名自检：2026-10-11T20:42:20Z，2连接×5请求，四路480×640图像，16×18返回，平均1124.6ms，最大1886.64ms。
报告：submission/check_report.json。24小时以外提交需重跑。
自检从阿里云经公网域名通过；本机Windows访问出现断连；未从独立第三台主机验证。正式评测成绩未知。

检查：systemctl status tower-minimal-policy tower-minimal-tunnel
日志：journalctl -u tower-minimal-tunnel --no-pager -n 100
停止：systemctl stop tower-minimal-tunnel tower-minimal-policy

## 独立VNC桌面

现有:1/5901会话保持不变。新增:2，仅监听127.0.0.1:5902。
TurboVNC3.1.1；独立密码与xstartup在/opt/tower-challenge-minimal/vnc-session。
当前仅提供xterm图形终端，无完整桌面菜单。用户已确认连接成功。

本机隧道命令：
```powershell
ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" -N -L 15902:127.0.0.1:5902 root@101.132.253.253
```
RealVNC连接127.0.0.1:15902。SSH加密公网传输。
新增VNC未配置开机启动，服务器重启后需启动:2。

## 第一批训练计划与验收

第一任务：Task3-2 Vertical Stacking，55条示范，约22.19GiB。先选3条检查，然后下载该任务全部数据。
主线：多视角Diffusion Policy。初始计划四路224×224图像、机器人状态、16步18维动作；这些尚未通过训练验证。
阶段1：独立训练环境、数据manifest、3条样本、图像与动作审计。
阶段2：1至2条轨迹拟合检查，排查单位、时间轴、左右臂顺序、夹爪标签。
阶段3：固定episode划分，约45训练/10验证，归一化只用训练集。
阶段4：完整首轮训练，记录配置、随机种子、checkpoint、loss和预测轨迹。
阶段5：在GPU机器单独部署训练模型endpoint，不直接覆盖hold endpoint；通过自检后进行Task3-2闭环评测。
离线loss不能替代仿真成功率。训练环境、真实状态字段和10Hz重采样需先核对。

## 后续更新规则

每轮记录数据版本与划分、模型配置、运行路径、起止时间、checkpoint位置、离线检查、正式评测结果及失败原因。将计划与已验证结果分开。凭证只记录存放位置。

## 第一批数据准备进度

2026年10月11日：已建立/nvme4/tower-challenge-training与独立Python3.11虚拟环境，安装huggingface_hub、h5py、Pillow。
官方Hugging Face直连超时，服务器现有HTTP代理127.0.0.1:7890可访问；仅对本项目下载任务设置HTTP_PROXY、HTTPS_PROXY和HF_HUB_DISABLE_XET=1，不改全局配置。
下载任务：tower-first-batch-download-proxy.service。已固定数据集revision并在first_batch.json记录前三条Task3-2轨迹，正在下载。
下载脚本：prepare_first_batch.py，模型尚未开始训练。
查看进度：journalctl -u tower-first-batch-download-proxy --no-pager -n 30。
下一验收：下载完成、SHA256比对manifest、HDF5字段与图像检查、时间轴及动作范围检查。

## 第一轮训练完成

2026年10月11日（America/New_York）：前三条Task3-2示范下载并完成审计。

- SHA256三份均匹配官方MANIFEST；全部四路JPEG逐帧解码成功，总5305帧、21220张图像。
- 原始图像640×480；模拟时间严格递增，median dt约1/30秒；有效动作有限，末行action_valid=false。
- 轨迹终态success均为true。左臂动作在这三条示范中恒定，后臂活动，升降动作均0；不能据此推断所有任务只需单臂。
- 按时间戳最近邻重采样10Hz：588、594、587帧。前两条训练，第三条验证，无episode混用。
- 缓存prepared/episode_1至3.npz；四相机顺序固定；状态observations/qpos+observations/lifter/position_mm；动作leader/qpos+lifter/action_mm；没有使用仿真内部状态作为模型输入。

模型：自建轻量多视角条件动作扩散模型（不是官方Diffusion Policy仓库的原版实现）。共享小CNN编码四路128×128图像，结合18维当前状态，4层Transformer去噪，16×18动作；约116万参数。DDPM100步训练噪声、DDIM20步采样、EMA0.99。单任务不使用prompt，正式多任务模型需增加任务条件。
固定种子42，AdamW lr1e-4，batch32，训练2000步。归一化统计仅来自两条训练轨迹。1152训练窗口、572验证窗口；验证指标在16个均匀选取的独立轨迹窗口上计算，不是完整仿真。
环境torch2.7.1+cu126，torchvision0.22.1，diffusers0.35.1，完整依赖见requirements-lock.txt。GPU0 H20，运行时显存约1345MiB；其他GPU未用于本轮。
训练完成，优化循环约24秒；不含下载、安装、审计和预处理。
末期训练noise MSE0.04153，验证noise MSE0.04931，验证采样归一化MSE0.36426；活动后臂关节RMSE0.29995rad（约17.2°），夹爪RMSE0.02944（原始命令单位）。噪声MSE不能直接解读为成功率；动作误差仍较大，不宣称已具备任务能力。

云端运行目录：/nvme4/tower-challenge-training/runs/first_batch_dp_v0。
checkpoint：best.pt、latest.pt（包含EMA、归一化、配置、优化器状态）；config.json、metrics.jsonl、summary.json、complete.json及动作预测保存同目录。
本地结果：first_batch_results/，包含审计、预览、配置、曲线、预测对照、summary与best.pt。
代码：audit_prepare.py、train_first_batch.py、report_first_batch.py。
服务日志：journalctl -u tower-first-batch-train-v0 --no-pager -n 30。
现有hold policy与VNC未替换。训练模型未部署或提交正式评测。
下一步：补齐Task3-2示范、固定独立验证划分、检查状态/视觉贡献、扩大视觉模型并做动作预测诊断；达到可解释的离线结果后单独部署新endpoint进行闭环测试。

## 训练监控仪表盘

已部署TensorBoard2.20.0，systemd服务tower-tensorboard（常驻与开机启动），仅监听127.0.0.1:6006。
日志根目录/nvme4/tower-challenge-training/runs；首轮日志runs/first_batch_dp_v0/tensorboard。
已有JSON指标、四路预览和动作对照图通过export_tensorboard.py导入；train_first_batch.py已加入SummaryWriter，后续训练实时记录loss与GPU已分配显存。避免重复执行历史导入脚本，以免重复曲线点。
HTTP标签接口验证通过，三项loss标签可读取。当前首轮训练已结束，因此曲线是历史数据。

本机PowerShell：
```powershell
ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" -N -L 16006:127.0.0.1:6006 root@101.132.253.253
```
浏览器打开http://127.0.0.1:16006，保持隧道窗口运行。VNC服务器桌面内可直接访问http://127.0.0.1:6006（需服务器浏览器）。
Scalars查看train_noise_mse、validation_noise_mse、validation_sample_normalized_mse；Images看示范与预测图；Text看配置与摘要。
损失下降表示拟合改善，不等于操作成功；验证loss上升而train下降可能过拟合，NaN需检查数据、数值和学习率；真正成功率由闭环评测给出。
检查服务：systemctl status tower-tensorboard；停止：systemctl stop tower-tensorboard。
未来每轮应使用独立run名称，当前训练脚本的固定目录需为新实验调整后再运行，不能覆盖首轮结果。

## 八小时离线比较与本机重启恢复点

2026-10-11 21:59 America/New_York：用户授权8小时筛选Task3-2的ACT、Diffusion Policy、π0.5微调路线；已有8张H20可用，先单卡、最多两张卡并行独立实验，仅离线，不提交官网、不购买资源、不外传示范/权重/日志。实验协议见EXPERIMENT_PLAN.md，完整恢复步骤见RESUME_STATUS.md。

新一轮55条示范下载/校验/预处理、冻结视觉特征提取、OpenPI依赖安装和π0.5官方基座下载均已通过服务器systemd独立运行。检查时数据和特征日志已到episode_000026，GPU0约1525MiB，其他GPU空闲；ACT/DP模型前向反向检查通过，但新一轮正式训练尚未启动。OpenPI依赖的evdev编译缺Python.h已修复，安装继续。

用户需要退出并重启本机。当前后台准备任务继续至完成或各自超时，现有hold endpoint、VNC与TensorBoard保留。本机重启会断开本地SSH隧道和本地交互调度；没有自动推进三路线训练的后台总调度器，回来后从恢复文档继续。原实验截止2026-10-12 09:43:54 UTC，恢复时检查剩余时间，不擅自延长。

## 重启后恢复：三路线比较启动

2026-10-11 22:19 America/New_York恢复，原截止时间保持不变。数据准备、特征提取、OpenPI依赖安装、官方π0.5基座下载均成功结束。55条示范全部success=true；10Hz共32378帧；固定40/7/8划分，重复的两组初始布局均在训练集，未跨划分。活动动作维度8至15，即后臂7关节及夹爪，其余静止。没有完全重复动作轨迹；仅能讨论本数据分布的episode泛化。

三路图像抽查正常，沿用发布时已处理的相机朝向，无重复旋转。π0.5使用数据内官方instruction：Transfer 2 aligned single blocks onto the destination foundation, keeping their centers vertically aligned.

state_s42、act_s42、dp_s42各4000步首轮完成。它们采用相同划分、16步18维绝对动作；ACT/DP使用冻结ImageNet ResNet18三视角特征，非完整原论文端到端视觉训练。按7条验证轨迹各16窗口选checkpoint，未看测试成绩。ACT最佳活动关节RMSE约0.02831rad、state约0.03736rad、DP约0.12473rad；这些不是比赛成功率。

DP的z-score/无裁剪设置在高噪声采样端不稳定，验证诊断增加到100步采样反而发散。dp_minmax_s42改用训练集范围归一化与采样裁剪，12000步后验证RMSE约0.03522rad，采样仍DDIM20步。所有路线最终使用原始动作单位及同一train-only z-score指标比较，避免归一化变化影响排名。

π0.5首次启动曾发生SEGV。逐项导入及GPU探针通过后，显式先导入torch和模型模块再导入官方train.py，重试正常；记录为已验证的导入顺序规避，不断言根因。官方JAX模型3403421456参数，可训练466957072参数（官方LoRA过滤同时保留视觉等非LLM模块可训练，不能称为只训练LoRA矩阵）。单H20、batch8、1000步预算、50步warmup、峰值lr5e-5、无EMA；输入含离散状态tokens，最大99tokens小于128，18维动作补齐32维。初始化、原生前后向和动作采样均已通过；step100验证RMSE约0.09949rad，训练继续。

后续诊断仅限ACT同架构训练时去掉视觉、第二种子43、状态MLP更充分拟合；依次在GPU0执行，π0.5使用GPU1，最多两GPU。测试集仍保留。原源码快照comparison/code_snapshot/v1，两套实际依赖requirements-torch.txt、requirements-pi05.txt保存在云端comparison目录。π0.5 JSON日志已通过独立CPU进程接入原TensorBoard；本机16006/15902隧道已恢复。

2026-10-11 22:50 America/New_York：ACT第二种子、训练时视觉消融和更长状态MLP均完成。在统一7×64验证窗口，ACT seed43关节RMSE0.02441rad、夹爪MAE0.000803；seed42为0.02816rad；无视觉ACT0.03358rad；状态MLP长训0.03126rad；DP修正版0.03454rad。单样本含视觉编码推理中位数约ACT6.4ms、DP79ms，状态MLP0.115ms；不含网络/JPEG/原始图像resize，不是公网端到端延迟。

ACT seed42已通过服务器localhost鉴权WebSocket离线接口自检，2连接各3真实验证观测，输出16×18有限动作、同观测重复一致、观测变化时动作变化。没有公网部署新模型。按验证集选择seed43作为ACT候选，导出comparison_results/act_candidate.pt至本机，SHA256为9573ab6d506d21ef81e48bf8e5d27245d95b5c57f194dee427d87a965fce51d5；导出只移除优化器，原训练checkpoint保留。

π0.5首轮1000步完成，训练含初始化/编译/验证/保存总1108.50秒；7×16验证窗口关节RMSE0.03234rad、夹爪MAE0.000854、normalized_active_mse0.008669。最后250步共同MSE从0.011513改善约24.7%，因此追加一次1000步续训回答“π0.5是否仅因短训不足而落后”。新run pi05_lora_s42_extended，从原最佳step1000恢复模型与优化器，沿用随机序列，余弦学习率终点扩至2000步；保留原run，不覆盖。续训GPU1，原模型统一验证GPU0；测试集仍未用于选择或调参。截止与授权边界保持原样。

## 本轮离线筛选完成

2026-10-11 23:09 America/New_York：全部训练和最终评估结束。π0.5续训至2000步，按验证集保留1750步checkpoint；没有继续追加实验。FINAL_CANDIDATES.json在测试前冻结6个候选。每个候选对8条保留测试轨迹各64窗口评测一次；统一验收通过，同观测索引、同原始状态/目标、同数据SHA、配置未改变、预测均为有限16×18动作。

测试活动关节RMSE/夹爪MAE：ACT seed43为0.0238699rad/0.00083339；ACT seed42为0.0325572/0.00095861；DP修正版0.0372505/0.00171104；π0.5最佳0.0313387/0.00099517；长训状态MLP0.0302448/0.00235292；无视觉ACT0.0373903/0.00139646；hold参考0.1105030/0.00554735。ACT候选在验证集上预先选定，未根据测试挑选seed。ACT两seed差异存在，不宣称架构普遍优于π0.5。

结论：ACT为后续快速迭代主线，π0.5是可用备选，当前DP实现暂缓扩展。最终ACT导出本身也通过localhost协议复验（2连接各3请求），原seed42自检记录另外保留。没有新模型公网部署、官网提交或闭环成功率。

报告EXPERIMENT_RESULTS.md；复现说明REPRODUCE_EXPERIMENTS.md；本地comparison_results/含比较CSV/JSON、曲线、动作图、ACT权重和复现包。云端仍在/nvme4/tower-challenge-training/comparison；完整模型保存runs/act_s43/best.pt、runs/dp_minmax_s42/best.pt、runs/pi05_lora_s42_extended/checkpoints/1750/params。数据、预训练权重、依赖和原始训练checkpoint留在用户服务器。

本轮55条数据近重复审计完成：656个跨划分对无触发所设近重复阈值，但有毫米级接近布局。全部训练阶段记录累计约0.78单卡小时（不含数据准备/特征缓存及最终另行评估）；仅用GPU0/1，无分布式。已有hold服务、VNC和TensorBoard保留，后续闭环测试待用户授权。

## 第二轮过夜稳健性验证启动

2026-10-12 04:26 UTC，用户要求继续overnight直至完成目标，再次确认仅离线。第一轮已经完成，本轮授权继续用于种子复现、ACT视觉微调对照、固定输入扰动诊断及可部署候选复验。上限8小时至12:26 UTC，满足验收即结束；最多GPU0/1并行，不购买、不外传、不提交官网。固定计划见OVERNIGHT_PLAN.md。

04:30 UTC通过32步单卡预检：原图路径与缓存路径初始预测差异最大0.001052（归一化值）；视觉第一层最大权重更新0.00013213，梯度非零，BatchNorm统计保持不变；预检模型丢弃。torch与pi两条systemd有限后台训练链已启动。新增随机种子和配置预先固定，选择只用验证集，旧测试集已暴露因此本轮仅称回归检查。代码快照comparison/code_snapshot/overnight；日志comparison/overnight。自动跟进id=task3-2，完成后停用。

2026-10-12 04:41 UTC：按用户明确要求创建持续Goal，具体完成标准沿用OVERNIGHT_PLAN。先完成计算与验收，再审查结果、同步文档和权重/归档校验；仅训练结束不等于Goal完成。未设置用户没有指定的token预算。

## 第二轮稳健性计算与模型验收完成

2026-10-12 05:08 UTC：预定新增训练和评估全部完成，4条systemd工作链均success/exit0。形成ACT冻结4seed、ACT视觉微调2seed、DP2seed、π0.5两阶段2seed比较。全部新增训练约0.837单卡小时，最多GPU0/1；未填满8小时预算。πseed43恢复1000步后训练至2000，最佳为2000。

建议仍以冻结视觉ACT为低成本主线，π0.5保留为视觉扰动更稳定的备选；当前DP暂缓。视觉微调ACT验证关节误差改善很小，配对episode置信区间跨0，且外部视角变黑后normalized_active_mse约69.77倍；冻结ACT约5.17倍，π0.5约1.44倍。不能把该压力测试等同真实缺相机失败率，也不能把离线误差当闭环成功率。

默认部署候选保持ACT seed43冻结权重（SHA9573ab6d506d21ef81e48bf8e5d27245d95b5c57f194dee427d87a965fce51d5），本轮另存act_frozen_candidate.pt。自动生成的act_candidate.pt为视觉微调对照（SHAca7d5d03e7494f1291b39eca4c0ae7dc06bc7685b4b78ccb08ed8a6727f493ed）；两者均通过localhost两连接各三请求鉴权接口验收。π0.5有原生采样结果，未制作WebSocket适配器。

05:13 UTC实际重新校验61个checkpoint文件、重算20组模型/划分指标和20组扰动指标全部通过。GPU计算进程为空；hold、原隧道、TensorBoard、VNC :1/:2正常。heartbeat task3-2已停用，Goal在最终本地交付核验完成后才标记完成。结果OVERNIGHT_RESULTS.md、复现OVERNIGHT_REPRODUCE.md，模型/统计在overnight_results；分发核验见delivery_verification.json。

## π0.5 全量微调独立实验启动

2026-10-12：用户明确要求由子代理在讨论期间启动π0.5全量微调。继续仅离线、已有服务器、单GPU起步、不购买、不外传、不提交官网。子代理pi05_full_ft负责独立入口comparison_pi05_full.py及PI05_FULL_FT_STATUS.md，不覆盖LoRA实验。

沿用Task3-2的40/7/8划分、三路224×224当前图像、当前状态离散tokens、16步18维绝对动作补至32维及原生flow matching loss/图像增强；从pi05_base重新初始化。实测总参数与可训练参数均为3,353,433,872，冻结0。GPU0上batch2两步原生预检通过：loss约0.08025→0.04693，梯度范数2.47→1.23，视觉、语言主干及动作专家均验证到实际权重更新；峰值实际分配约52.44GiB。该两步预检意外未传--preflight，额外保存了独立checkpoint，记录为预检产物，不作为候选。正式run仍从基座重新初始化。

14:40:43 UTC正式后台systemd服务tower-pi05-full-train-20261012启动，初始PID3460874，run为comparison/runs/pi05_full_s42_20261012；计划seed42、batch8、2000steps、峰值lr1e-5、warmup100、无EMA，独立截止16:45UTC。正式服务禁用预检期间出现候选kernel精度不匹配提示的Triton GEMM自动调优路径，使用默认库路径。TensorBoard同步进程已启动。此条记录写入时，正式首次loss尚待确认，不能把服务启动视为训练完成；子代理继续验证实际更新和监控接入。

本次学习率与旧LoRA的5e-5/warmup50不同，记录为full FT可行性及效果比较，不声称严格单变量或等算力对照。checkpoint仅用验证集normalized_active_mse选择，不使用旧测试集调参。Task3-3不加入本轮训练，避免同时改变数据和微调方式。

随后已确认正式batch8第一次原生参数更新成功：step1 loss=0.0543397963，grad_norm=1.18358397，初始学习率约9.90e-8；语言主干、动作专家和视觉权重均更新。正式峰值实际分配53.20GiB，无OOM。此时首次完整验证和TensorBoard标签写入仍由子代理继续核验，不能把step1训练loss当作模型效果结论。

## π0.5 全量微调完成

2026-10-12 15:27 UTC核对：pi05_full_s42_20261012已完成2000步，complete.json存在，总耗时2702.18秒（约45.0分钟）。训练及TensorBoard同步服务success/exit0，GPU计算进程为空，TensorBoard已更新到2000步。末步即时训练loss为0.0013912583。验证选择仍保留step1750：固定112窗口活动关节RMSE0.02161806rad、夹爪MAE0.000417982、统一normalized_active_mse0.003687145；末步2000的对应值为0.02315047、0.000530466、0.004340159，因此没有改用末步。

同seed42的LoRA最佳1750在同一112窗口对应RMSE0.0279979rad、夹爪MAE0.000631406、统一MSE0.00618800，全量本次分别降低约22.8%、33.8%、40.4%。学习率/日程不同，全量仅一个种子，尚未执行本轮稠密验证、输入扰动或闭环评测；结论限于该验证比较。最佳checkpoint在comparison/runs/pi05_full_s42_20261012/checkpoints/1750，完整参数与优化器仍留在用户服务器。本地pi05_full_results及PI05_FULL_FT_STATUS.md保存最终日志和验收记录。未启动额外训练，现有默认ACT候选与公网hold接口不变。

## Task3-2 与 Task3-3 手机检查视频

2026-10-12按用户要求，各选择官方数据集排序第一条完整示范，以固定revision cefb113993c526c59f9eef474bb2be52e93fe4d4下载并对照MANIFEST验证SHA256。Task3-2使用已有episode_000001_20260910T023237Z_306148c8；新增下载Task3-3的episode_000001_20260910T023237Z_72e36c99（约649.5MB），只供视频检查，未加入训练。

CPU脚本export_demo_videos.py将每条完整轨迹按原速重采样15fps，编码H.264 Main/yuv420p/faststart MP4，无音轨。每条提供left_back_camera主视角640×528与四路原始相机拼接1280×1008，附任务名称、时间和示范标记。Task3-2视频58.87秒，主视角1.09MB/四视角5.74MB；Task3-3视频87.33秒，主视角1.58MB/四视角8.54MB。视频为公开示范回放，非训练模型执行结果。

远端/nvme4/tower-challenge-training/demo_videos，本机outputs/tower-challenge/demo_videos。编码服务tower-demo-videos-20261012已success退出，四份MP4均经过ffprobe形状/时长/帧数验证和ffmpeg完整解码检查；下载后全部SHA256匹配，已查看抽样画面。每条metadata.json及video_manifest.json记录原始文件、哈希、数据版本、instruction、时长与视频校验。未上传第三方。

## 全量 π0.5 独立验收与本地协议完成

2026-10-12 12:57:41 America/New_York：按用户授权执行完整离线验收，单GPU0 H20，无新增训练、官网提交、购买或第三方上传。完整pipeline与手工验收说明见PI05_FULL_ACCEPTANCE_DIAGRAM.mmd、PI05_FULL_ACCEPTANCE_GUIDE.md；结论见PI05_FULL_ACCEPTANCE_REPORT.md。

新增pi05_full_policy.py使用原生非LoRA配置严格恢复step1750参数，保留保存时FP32权重，无基座回退、不加载优化器；与训练共用归一化和图像映射。accept_pi05_full.py检查49文件哈希，恢复3,353,433,872个有限参数；112窗口全部10项指标逐位复现。完成448窗口验证、512窗口旧测试回归和112×5条件扰动，保存全部预测、逐episode/阶段/chunk步指标，与ACT/DP/LoRA按相同样本和原始目标比较。

初次比较被旧Torch档案的浮点归一化还原差异拦截：episode/frame完全一致，target/state最大差1.1920929e-7。保留失败代码与日志，改为允许<=2e-7绝对差异，并全部重新按原始prepared目标计算指标；未修改模型、样本或112复现阈值。修复后的最终一键脚本从零执行全部验收通过，两次独立运行8组预测逐位相同。

全量扩大验证活动关节RMSE0.0227669682rad、夹爪MAE0.0007472751、共同MSE0.0046222401；旧测试回归0.0232868381rad、0.0007443939、0.0045867162。相对LoRA42验证/回归关节RMSE降低30.65%/25.69%；相对冻结ACT降低6.73%/2.44%，但共同MSE比ACT高约4.65%/7.38%，且episode bootstrap区间跨0。夹爪MAE较低但RMSE较高，保留为下一步需检查的大误差风险。全量单seed、学习率不同，不能作架构普遍优劣结论。

已实现本地WebSocket适配，原始RGB缩放与prepared缓存逐位相同；固定同seed，线上的本地协议输出与离线预测最大差0。鉴权拒绝、metadata、形状/单位、错误输入关闭、两连接交错隔离、重连seed重置通过。100次计时请求往返p50 77.15ms、p95 78.68ms、最大79.95ms；活跃显存增长0。包含本机通信、原始RGB resize与tokenization，不含公网/JPEG；无仿真或官方成绩。

最终一键服务tower-pi05-full-accept-final-20261012成功退出；模型验收137.59秒，随后图表与CPU复算完成。远端comparison/full_ft_acceptance/20261012T165517_024248201，本机pi05_full_acceptance_results。verify_pi05_full_acceptance.py能在CPU上核对文件哈希并独立重算8组指标；run_pi05_full_acceptance.sh提供完整单卡复验及CPU-only快捷检查。原始checkpoint仍留服务器，临时本地服务结束后关闭，未修改公网hold。将全量π0.5列为后续闭环对照候选，冻结ACT仍保留；没有自动追加训练。

## 当前官网协议适配与离线闭环准备

2026-10-12 13:54 EDT 完成最终接口检查，随后完成真实 CLI 冒烟测试和本机复核。用户明确选择“继续保持离线，先完善闭环准备”。未注册新端点、未官网资格检查或提交、未新增训练、未购买或上传第三方；仅 GPU0 顺序使用，临时服务均退出，旧 hold/VNC/TensorBoard 保留。

发现当前网站 tower-infer-v1 与 GitHub 旧模板 tower-openpi-v1 不兼容；旧验收报告补充了范围校正。新增 closed_loop_20261012/tower_current_adapter.py，采用官方 ExtType42 codec、metadata/policy/artifact identity、reset/seed stream、16维绝对动作、官方动作边界。原版 helper 保存在 official；模型和旧验收代码未改。所有55条prepared轨迹32378状态升降轴为0，新观测补零映射逐位验证。π0.5消费完整64位种子（low32 key + high32 fold_in），按观测当前指令推理；ACT确定性。原模型16x18动作去掉两维升降轴，并仅按track物理边界裁剪。

最终目录 comparison/current_interface/20261012T175303_422795814；本机 closed_loop_20261012/results。每模型112真实图像请求、25类错误请求、重置/重连复现、两连接隔离、独立codec与直接输出逐位一致全部通过。首轮“未reset”反例同时含空trial_id，已修为有效身份并明确验证reset_required，最终完整重跑通过。CPU独立重算每模型30指标并验证ACT18/Pi17文件，服务器和Windows均通过。actual CLI 两模型加载/身份/两次重置推理通过，自动终止；服务 tower-current-interface-final-20261012、tower-current-entrypoint-20261012 均 success/exit0。

新官网措辞使pi0.5的112窗口关节RMSE从0.0242471增至0.0245690（约1.33%），ACT不消费语言。新接口相同样本/官网指令/物理边界后的ACT与pi全量关节RMSE分别0.0256450/0.0245690rad，夹爪MAE0.4752/0.2564mm，共同MSE0.00469617/0.00393994。每episode base seed42、B1官方sample_seed，与此前B8旧seed评估不同，不拼接旧指标。后夹爪ACT936/1792、pi580/1792点触发0.1m上界；最大裁剪1.296mm/0.738mm，关节未裁剪，保存前后预测。localhost RTT p50 ACT17.47ms/pi79.81ms，p95 20.21ms/81.60ms，非公网/仿真时延。

两候选保持step1750全量pi和冻结视觉ACT seed43；无新调参。PREPARATION_REPORT.md、ACCEPTANCE_GUIDE.md、PREPARATION_FLOW.mmd 记录当前接口、验收命令和以后两模型各一轮Task3-2的闭环比较计划。现在只完成模型→新协议→真实记录回放→独立归档核验，不代表正式仿真闭环完成。未来仍需用户新授权后才公开端点和提交；必须核对相同scene manifest/版本并看官方得分与录像，不用模型seed猜场景。


2026-10-12 后续授权更新：用户要求官网由本人手动注册、检查和排队，授权我们部署 ACT 与全量 pi0.5 两个公网接口；离线框架与结果统一放阿里云。部署与 Windows 外网自检已完成，模型服务保持在线（GPU0/1），未替用户点击官网。服务器权威记录 /nvme4/tower-challenge-training/comparison/PROJECT_LOG.md，离线框架 /nvme4/tower-challenge-training/evaluation/README.md，报告 SSH 入口 http://127.0.0.1:16007/ 。本机仅新增提交连接单 submission/TASK32_MODELS_PRIVATE.txt（已 gitignore）与报告截图。公网完整路径是访问凭证，不写入项目日志。当前官网源码/evaluator未公开，离线回放不等于仿真闭环。

## 2026-10-12 可观察仿真闭环

按用户要求在阿里云建立 MuJoCo 代理仿真并接入现有 GUI。权威代码、资产、视频和报告统一位于 /nvme4/tower-challenge-training/evaluation/simulation；入口 http://127.0.0.1:16007/simulation.html（VNC 内为 localhost:6007）。详细记录见服务器 DELIVERY_REPORT.md、README.md、observable_results.json、calibration_report.json；本机仅保留本条日志和页面截图 simulation_dashboard.png。

已完成 ACT 与全量 π0.5 各一条真正的模型闭环：validation episode_000046 相同初始布局，seed42、10Hz、16步chunk、240Hz物理、210秒；每模型132次反馈请求/2100动作，执行后新渲染四路图像，没有回放示范后续观测或木块位姿。两模型均未建立双侧夹持/抬升，210秒未完成。首个抓取前停滞线索 ACT 14.2秒（窗口9.2–14.2）、π13.6秒（8.6–13.6）；阈值是在20cm内连续5秒靠近不足1cm、夹爪大于8cm且无接触，属于诊断线索，不是官方首次失败判定。

两份原始运行各21文件SHA、输入状态等于仿真实际状态、执行动作等于模型输出均通过。各MP4为1280×1024、5fps、210秒/1050帧，完整解码通过；页面切换和时间点定位已在浏览器验证。EGL长渲染在mjr_readPixels发生SIGABRT，3个未完成ACT尝试已排除；软件渲染OSMesa路径完成两条运行。报告服务增加HTTP Range支持，仍仅监听localhost:6007，端口转发和模型服务保持可用。

环境尚未验收，不能报告可信的本地/官方成功率或模型排名。官方资产固定revision 538d8b1fb582a4c3fc8c5a2fb2bf3a82931e9a4c；Task3 USDA只是generated-at-runtime描述层，完整runtime/scorer未公开。双臂12帧运动学最大位置误差约0.0114mm。新的专家末端FK→动态夹爪weld接触单元测试（960Hz）能靠真实接触完成两块堆叠，成功视频58.8秒；但完整关节命令回放仍失败，旧公开replay profile不能复现示范的控制响应。接触单元通过不能替代完整环境正对照。

下一道验收门槛是相同模型动作接口下专家控制完成任务，再固定环境参数做多场景统计。本轮不据此追加训练或淘汰模型。官网仍由用户手动提交，未代为检查/排队、未购买或向外部上传示范、权重、日志。模型GPU0/1服务保持在线。

## 2026-10-12 Action chunk 与模拟器限制诊断

针对用户观察到夹爪反复停在同一区域，完成两条原始210秒动作的CPU确定性重放（状态最大差0）、逐物理子步力矩检查、同状态图像对照，以及ACT/全量π0.5各32秒的执行长度4步对照。全部诊断代码、统计和视频保留服务器 /nvme4/tower-challenge-training/evaluation/simulation/chunk_diagnostics；权威报告 REPORT.md，汇总 comparison.json。GUI入口 http://127.0.0.1:16007/chunk_diagnostics.html，原 simulation.html 已增加入口；本机仅保留日志指针和 chunk_diagnostics_dashboard.png 截图。

动作逐项执行、重新规划使用最新仿真状态与渲染图像、10Hz训练标签和绝对动作语义均核对通过，相邻完全相同chunk为0。8–30秒ACT全部chunk边界方向与前一段内部变化相反，后臂关节空间进展抵消中位99.8%；π对应84.6%/52.3%，不是任务进度百分比。ACT在12.8秒chunk后臂第4轴目标1.6714→1.7409rad，实际到1.7414rad，下一段首目标又回1.6544rad，证明回退来自新模型目标。

停滞段臂关节距角度限位仍大于4.53rad；力矩有短时饱和（第4轴ACT3.01%、π0.68%子步），但目标跟踪RMSE仅0.00417/0.000934rad，无持续硬限位阻塞证据。模型此时夹爪目标约96.5–100mm，未命令有效闭合。预测长度仍16、执行长度改4后，前32秒最近夹爪固定参考点到块中心距离：ACT9.28→39.46cm，π15.54→29.71cm，均未形成双侧抓取。π重规划频率还影响随机采样时序；结论限于此场景，未更改公网默认16步。

控制响应存在实测差异：同初态执行原始专家30Hz指令0.1秒，数据后臂第4轴实际1.79563rad，当前MuJoCo1.72993rad，差3.76°。同状态下替换记录图像为渲染图像也影响预测，12秒ACT关节RMSE0.0136→0.0860rad、π0.0219→0.0257rad；在正确12秒状态，两模型都能给出约44mm闭爪目标。因此不能把循环张开简单归因为模型没有学会闭爪。

诊断页、曲线和两条32秒视频已浏览器验证，MP4完整解码通过。推荐下一步先校准控制响应并通过相同动作接口的专家正对照，再比较执行长度和重叠chunk融合；当前重建环境尚未验收，本轮不产出可信任务成功率/模型排名，不追加训练、不修改冻结公开接口、不提交官网。

## 2026-10-12 30分钟抓取调试完成

服务器权威目录 /nvme4/tower-challenge-training/evaluation/simulation/controller_debug_20261012；新GUI http://127.0.0.1:16007/controller_debug.html，报告REPORT.md，独立验收verification.json。正式train前5条逆动力学校准后臂PD/阻尼/惯量/摩擦，960Hz物理、10Hz绝对动作；正式validation 46/44/23的专家动作正对照全部完整堆叠，未逐帧强制机器人/木块位置。原冻结ACT与全量π0.5在校准后60秒闭环仍未抓起。

在原冻结ACT上，以正式train的5条示范生成480渲染观测窗口，另用validation 44/23共64窗口选模，未用46/33适配或选模。冻结ResNet18、AdamW lr1e-5、batch32、600步，14.44秒，validation normalized active MSE 0.043368→0.006705。独立候选adapt_act_best.pt保留服务器，未改公网接口。适配ACT在46/33两场景抓起，但原连续夹爪预测小幅开大造成松脱；新增仅依赖模型命令的夹爪滞回（<60mm关闭，>75mm打开，关闭43.761mm取训练分布），不读取物体或接触信息控制。

最终46/33分别最大抬升9.64/8.31cm，连续双指夹持且抬高>2cm最长7.5/8.5秒；抓取判据为上述连续>=0.5秒，两例通过。完整双块堆叠仍均未完成。首次失去夹持46在30.0秒、33在25.0秒，可能是模型主动放置，不能直接叫官方失败；场景33最后有一块接近目标，第二块任务未完成。执行长度4步对照未抓起，保留16步；固定亮度校正和原模型重叠chunk融合没有稳定改善，未采用。

所有正式模型运行的原始输出、后处理、实际执行、反馈状态独立验证，CPU物理重放关节与木块最大误差均0，MP4完整解码通过。初始探索误按文件编号取前5条而混入原测试第5条，已保留initial_mixed_split记录并排除正式验收；控制器按正式train清单重拟合，专家/两冻结模型全部重跑。旧测试集不再称本轮完全未触碰，所有本轮结论属于validation开发实验，非官方成功率或模型泛化排名。下一步定位释放/放置与第二块抓取。临时训练和复测已完成，保持现有GPU0/1端点与VNC服务。

## 2026-10-12 用户纠正：撤回修改环境所得的策略验收结论

用户要求固定模拟器，只通过修改policy完成任务，禁止示范特权信息进入评测。确认上一轮controller_debug修改控制器与物理频率不符合目标；撤回“完成目标/抓取验收通过”作为有效策略结论。历史测量保留，不能用于公平策略比较或成功率。controller_debug.html及REPORT.md已加醒目的撤回说明，POLICY_ACCEPTANCE_STATUS.json标为false；发布脚本增加保护，避免覆盖纠正提示。

已核对最初act_osmesa_v1记录：原env.py、convert_station.py、scene.xml、scene.mjb、rollout.py五文件SHA均保持一致，无需覆盖还原；旧实验无活动后台单元。服务器evaluation/policy_only_20261012/PROTOCOL.json固定环境身份与后续规则，baseline_initial_state.json固定初始场景；本地代理仍不等同官方环境。公网冻结ACT/π接口未改变。接下来只做policy侧改动，评测中不读示范HDF5或未来真值，新候选必须在固定环境重新验证。当前新标准下尚未取得有效的抓取成功结果。


## 2026-10-12 固定环境策略调试与联网问题分析

本轮权威目录 /nvme4/tower-challenge-training/evaluation/policy_only_20261012。已完成4项短训练、11条单场景（validation46）40/60秒诊断rollout；有效抓取0、完整堆叠0，不能作为官方或泛化成功率。环境5文件SHA与基准完全一致，逐步参数指纹不变；独立CPU重放关节及木块最大误差0，动作后处理、当前状态反馈、示范读取阻断自检与视频解码均通过。策略独立进程只接收当前观测。临时服务已结束，公网ACT/π0.5与报告服务保持active。

本轮仅用既有40/7/8划分中的5条训练episode（480窗口）、2条验证episode（64窗口）作适配；46未进入本轮适配选模，但初始ACT既往选模包含原7验证episode，故46仍是开发场景。原命令目标与未来观测关节目标各1800步；后者再做1800步冻结视觉续训与视觉layer4解冻对照，总训练约183秒、GPU1。未来状态目标保留原夹爪命令，未使用未来真值执行。视觉解冻验证MSE0.0035400 vs等步数冻结0.0038690，均未闭环抓起。

原ACT换段中位进展抵消约99%；相对chunk虽降低边界突跳仍无抓取。未来状态目标开始闭爪，但12.8秒后臂目标突跳0.341rad，13.3秒上块跌出桌面。仅在policy侧添加每100ms双臂目标L2变化≤0.04rad的slew limiter后避免此跌落，17.0秒双指接触上块，最高抬升仅1.18mm，无有效夹持抬升。执行4步、均值时间集成、夹爪滞回、视觉微调均未完成首抓。没有把这些候选替换公网模型。

报告/视频入口 http://127.0.0.1:16007/policy_only.html；服务器REPORT.md、results.json、verification.json、integrity.json、reproduce.sh已保存。复现脚本做了语法检查，未重复运行整批训练；独立物理复验已实际执行。旧修改环境结果继续撤回。

用户随后要求主动联网研究并讨论，已暂停追加实验并保存RESEARCH_NOTES.md。最新线上官网Actions页（浏览器直接核实）允许H=1..16、16维绝对动作、10或30Hz，等待推理时暂停仿真；旧GitHub的18维/固定16步协议不能覆盖线上文档。不能只把10Hz轨迹改dt冒充30Hz；当前冻结10Hz环境不变。ACT论文明确leader命令与follower状态差异可能承载施力信息，故“下一状态目标”只作诊断，不设为默认正确标签。原版ACT逐步指数加权时间集成未被本轮4步均值变体充分验证。研究建议先审计动作语义/30→10Hz时间对齐、视觉域差与抓取局部精度，再决定针对性训练；RTC连续性可研究，但当前网络延迟不是首要问题。官网完整runtime/evaluator仍未公开，本地代理不能替代官方验证。


2026-10-12 GitHub/Reddit追加研究已保存服务器 evaluation/policy_only_20261012/RESEARCH_NOTES.md。重点：LeRobot PR319有缩短执行段及时间集成降分的反例；openpi #1060 LoRA/full对照存在学习率与EMA混杂；#763的quantile norm比较同时换了统计文件，不能直接套用“关闭归一化”的建议。Reddit线索追到ACT #52后只读核对当前代码：4层decoder、return_intermediate_dec=False，vendor返回最终层，未触发误取第一层问题。未新增训练/rollout或修改环境/公网候选。本地16007报告隧道恢复，policy_only.html已在浏览器实际打开并定位17秒录像；截图policy_only_dashboard.png。

2026-10-12 验证动作图示已完成：服务器 evaluation/validation_actions_20261012，页面 http://127.0.0.1:16007/validation_actions.html。4模型（ACT s43、DP minmax s42、Pi LoRA s43 extended、Pi full s42）共7验证episode/448共同窗口/16步动作，CPU复算与旧验收一致；逐窗GT核对prepared原始命令。新增逐关节/夹爪曲线、预测步误差、归一化热图、整轨迹第一步预测点、开合过渡分析，保留原精度NPZ和SHA。窗口/模型/误差模式/滑块已浏览器验证。全量关节RMSE1.30445度，夹爪MAE0.747275mm，51开合过渡窗口MAE4.023057mm vs其余397窗0.326457mm。ep44 t35.2s示例中GT低于60mm在+0.7s，full在+1.2s；只表示命令预测时序偏差。此处为正式候选历史validation归档，不混入后续代理适配；验证集用于开发，不当作闭环成功率。框架和数据留服务器，本机仅overview.png、chunk_closing.png、gripper_transitions.png、closing_detail.png和页面截图用于展示。


## 2026-10-12 验证动作讨论报告交付

已生成9页中文PDF《Task3-2_验证动作分析与讨论报告》及5组中文PNG/SVG图表包，便于组会讨论。记录相同7验证轨迹/448窗口/16步预测的验证方法、单位和公式、4模型指标、chunk逐步误差、过渡与尾部误差、逐轨迹差异，以及ep44闭爪偏晚例子。新增复算：51过渡窗口占11.38%，贡献全量模型61.29%的夹爪绝对误差。报告将已确认现象与时间对齐、条件信息和闭环分布偏移等待验证假设分开，并附60秒讲解稿和复现路径。

服务器权威目录 evaluation/validation_actions_20261012/discussion；CPU复现脚本 build_discussion_report.py，曲线原值 discussion_metrics.json，来源与产物哈希 manifest.json。本机交付副本 outputs/tower-challenge/discussion_20261012。PDF9页已渲染并检查，无可见裁切或缺字；Poppler提示嵌入字体类型警告，当前渲染可读。下载PDF/图包哈希通过。未新增训练、推理或rollout，未修改模拟器、未提交官网。

2026-10-13 π0.5训练原文prompt闭环对照完成：仅替换instruction，原scene46/冻结step1750/seed42/chunk16/10Hz/240Hz不变。210秒仍无双指夹持、有效抓取或完整堆叠，最高上移0.300mm。首帧图像/实际状态/seed与旧运行一致；逐步输入、执行动作、环境哈希和视频解码检查通过。服务器evaluation/pi05_train_prompt_20261013；视频对照 http://127.0.0.1:16007/pi05_prompt.html。单场景只换prompt不足以解除循环；多初态保持暂停，部署服务未改。

## 2026-10-13 本地工作区迁移与独立 git

按用户要求，把本地工作区从旧的自动生成嵌套路径迁出到干净的独立目录，并与官方仓库彻底解耦。无服务器改动、无训练、无官网提交；阿里云 /nvme4 权威数据与公网端点不受影响。

- 旧路径：`C:\Users\arche\Documents\Codex\2026-10-11\https-actiongapworkshop-github-io-challenge-html\outputs\tower-challenge`（是官方仓库 github.com/yqi19/corl_challenge 的克隆，origin 指向官方，全部个人产出以 untracked 文件堆叠其上，存在误推官方风险）。
- 新路径：`C:\Users\arche\Documents\tower-challenge`。
- 迁移方式：robocopy 全量复制（402MB，312→315 文件，大小 400M→401M 一致），排除旧官方 `.git`；校验文件数与关键文件齐全后进行。旧目录暂时保留，待用户确认后再删除。
- 独立 git：新目录 `git init` 全新仓库，**不含任何 origin 远端**，杜绝误推官方。
- 官方仓库只读参考：完整历史打包为 `reference/corl_challenge-upstream.bundle`（固定提交 711dac86c5a99b215b6bc5459c9b99096a80b6bb，已 verify），说明见 `reference/README_reference_zh.md`。
- 凭证：上一级的 VNC 密码随工作区迁入 `submission/VNC_PASSWORD_PRIVATE.txt`，连同 API key、模型连接单一并 gitignore；`.gitignore` 重写为私密文件绝不入库、`*.pt/*.npz/*.mp4/simulation_asset_metadata/` 等重体积二进制保留在磁盘但不纳入 git（仓库精简至约数 MB）。
- 内部目录结构保持原样，未重排，以免打断本记录中大量按相对路径（first_batch_results/、comparison_results/ 等）的引用。
