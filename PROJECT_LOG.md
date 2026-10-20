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


## 2026-10-13 π0.5 相邻 chunk 实际输入归因（Claude Code 接手后首项）

用户决定暂时放下 ACT，专心让全量 π0.5（step1750）在 Task3-2 做通，第一优先级为解释相邻 chunk 的实际输入与换段抵消。本轮仅离线诊断：无训练、无新闭环 rollout、未改模拟器/公网端点、未提交官网。权威目录 /nvme4/tower-challenge-training/evaluation/chunk_inputs_20261013，报告 REPORT.md；脚本与结果 JSON 副本在本地 chunk_inputs_20261013/。

- 输入重建：按已存动作在未修改 env.py 上重放并重渲染，pi05_osmesa_v1 与 train_prompt 各 132 次请求，图像 SHA 不一致 0、状态差 0；用日志种子重算全部 chunk 逐位相同。
- 边界分解（官网 prompt，8–30 秒）：反向 84.6%、抵消中位数 0.523，与旧报告一致；其中“新段首目标 − 重规划时状态”项 0.472，跟踪项 0.024。20 秒后反向 99.2%、抵消 0.688。
- 单因素置换（20 个边界）：换回上一次图像首目标仅变 0.004；换回上一次状态变 0.062、抵消升至 0.948；同种子/16 个其他种子反向仍 100%/96%；换训练 prompt 无变化。后臂 j4 状态 +0.0766 后抵消 0.586→0.264、反向 90%→75%。
- 示范输入基线（7 验证轨迹、245 边界）：录制输入下反向 41.6%、抵消中位数 −0.07；j4 首目标比状态低 0.072，与示范命令−状态 −0.077 吻合。
- 控制响应测量（5 条训练示范自由重放，不改环境）：同样命令下代理环境后臂 j4 比录制状态低 0.076 rad；左臂 j2/j4/j7 低 0.004/0.002/0.008。
- 闭环状态分布：99.2% 的请求到最近训练状态的距离超过验证集 99 分位；左臂 j2–j7 状态 token 区间训练中从未出现。

判断：跳变由状态输入驱动，控制响应差解释约一半；相邻请求间图像变化、采样噪声、prompt 不是原因。j4 修正后仍剩约 0.26 抵消未解释；渲染与录制图像的整体域差是否把模型困在接近阶段未检验；单次探针不能证明修正输入后闭环可抓起。本地代理 0 抓取不能直接外推官方环境。

收尾核查：环境 5 文件 SHA 不变；8 个 tower 服务 running；GPU0/1 占用不变，GPU2 已释放；新目录 83M。下一步待用户决定（官网手动跑一轮 π0.5 / policy 侧状态预处理闭环对照 / 训练侧降低状态依赖），均未执行。


## 2026-10-13 π0.5 状态预处理闭环诊断（非提交候选）

用户说明官网测评平台尚未开发好、暂不可测；在用户主动更新官网测试方法前，所有测试在阿里云自建仿真进行。用户同意把“policy 侧状态预处理”只当诊断跑一次。环境、权重、采样、图像、动作后处理不变，仅改送入模型的状态；常数只来自训练划分并固定（statefix-diag-v1）。scene46、官网 prompt、seed42、chunk16、210 秒，GPU2 临时诊断端点（localhost 9120–9123），公网服务未动。目录 evaluation/chunk_inputs_20261013/closed_loop，报告同目录 REPORT.md 的追加一节。

- 无预处理对照：132 个 chunk 与 pi05_osmesa_v1 逐位相同；首次闭爪 208.3 秒，20 秒后反向 99.2%、抵消 0.698。
- 左臂状态=训练中心值：闭爪 12.9 秒，无接触，抵消 0.757。
- 后臂状态减示范平均偏移：闭爪 59.9 秒，无接触，反向 82.4%、抵消 0.250（与单次探针预测 0.26 一致）。
- 两者同时：闭爪 10.2 秒，10.4–10.7 秒 3 步双指接触，上层木块被推开约 17 mm，最大抬升 1.4 mm，随后闭着夹爪离开并再次徘徊；反向 92.4%、抵消 0.466。

四个条件均无有效抓取、无完整堆叠。判断：状态不匹配是模型停在接近阶段不闭爪的原因之一，修正后进入抓取阶段但位置不准；手臂实际比同命令下示范低 0.076 rad 的物理差别仍在，是否为抓偏原因未验证。单场景单种子，非成功率、非官方成绩。后臂偏移为本代理环境定做，不作为候选。收尾：诊断端点已停，GPU2 释放，环境 5 文件 SHA 不变，8 个 tower 服务 running。


## 2026-10-13 抓偏原因与专家重放正对照：冻结代理环境不能复现示范抓取

按用户要求提供闭环诊断视频并进一步分析。无训练、无新策略闭环、未改环境（5 文件 SHA 前后一致），CPU 完成。目录 evaluation/chunk_inputs_20261013，报告 REPORT.md 追加一节；grasp_geometry.json、expert_replay.json；四条件 2×2 对比视频 closed_loop/compare_first40s.mp4（本地副本 chunk_inputs_20261013/closed_loop/videos/，mp4 不入 git）。

- 抓取几何：40 条训练示范首次闭爪时夹爪参考点相对上层木块为 [−1.1, −3.6, +41.2] mm，各轴标准差 0.1–0.2 mm，首抓均为上层木块。“两者同时”闭环闭爪时实际位置偏离示范 46 抓取位姿约 34 mm；实际位置与模型“以为”的位置相差约 31 mm（控制响应差在夹爪端的位移）。
- 专家重放正对照（非策略评测，8 条示范 × 3 种方式）：录制命令原样、命令减固定平均偏移、关节目标取录制下一状态，后臂跟踪 RMSE 分别 0.0294/0.0072/0.0044 rad，有效抓取 0/8、0/8、0/8，任务成功均 0/8。示范 46 的状态重放中 10.8 秒双指接触，11.4 秒木块被横向挤出 13 mm，11.7 秒掉落 17 mm；录制数据里同一动作夹住木块（夹爪停在 49.7 mm）并抬起 23–33 mm。

结论：冻结的代理环境在夹持接触上不能复现示范，示范自身通不过有效抓取判据，因此该环境下任何模仿策略的 0 抓取都不能用于判断模型；目前只能可信观察抓取之前的行为。要在自建仿真做通，需先让环境通过专家正对照，这涉及改动模拟器接触/控制参数，须由用户决定，本轮未做。


## 2026-10-13 π0.5 v2 过夜训练已启动（进行中，尚无结论）

用户批准计划：并行训练 5 个 π0.5 全量微调方案（GPU2–6），GPU7 给冻结模型跑同一套评测；校准环境获准作为第二评测环境（只读、不调参）；官网评测尚未跑通，今晚只做本地工作。公网端点、GPU0/1、隧道、网关未动。

- 新代码（未改任何被公网服务校验哈希的文件）：服务器根目录 comparison_pi05_v2.py、pi05_v2_state.py、pi05_v2_policy.py、verify_restore.py；评测目录 evaluation/pi05_v2_20261013/（envs.py、make_scenes.py、expert_recheck.py、eval_offline.py、policy_server_v2.py、closed_loop_v2.py、post_eval.sh、run_train.sh）。本地副本 pi05_v2_20261013/。
- 预检通过：recorded 模式第 1 步 loss 0.0543397963、grad_norm 1.18358397，与冻结配方的首步记录一致；四种模式各自训练、保存“仅参数”检查点（约 12 GB）并独立恢复，验证数值与训练内数值差为 0；冻结模型经新推理类复现 112 窗口数值。batch 16 + EMA 峰值显存 66.7 GiB。预检 run 目录已删除。
- 正式训练 07:48 UTC 启动，run 目录 comparison/runs/pi05v2_{A_long,B_robust,C_nostate,D_grasp,E_optim}_s42_20261013，systemd 单元 tower-pi05v2-{A..E}，优雅截止 14:20 UTC、硬性上限 6.8 小时。A：冻结配方加长到 15000 步；B：A + 恒定状态维度置 0 + 后臂状态加噪 σ=0.1；C：A + 状态全置常数；D：B + 开合过渡窗口采样权重 ×4（采样占比 35.3%）；E：B + batch 16、峰值学习率 2.5e-5、warmup 500、EMA 0.999、7500 步。实测 A–D 约 1.2 秒/步，E 约 2.7 秒/步。
- 训练后自动评测已挂在服务器端（tower-pi05v2-eval-{A..E}，等各训练单元结束后在同一 GPU 上执行）：离线 448 窗口指标、状态敏感性与图像依赖探针、7 个验证初始布局 × 两套环境的 210 秒闭环，best 与 final 两份参数各评一次。
- 场景清单：evaluation/pi05_v2_20261013/scenes（7 条验证示范的首帧；46 与 33 直接沿用 10 月 12 日已冻结的文件）。
- 专家重放复核（7 条验证示范，录制命令 10Hz，非策略评测）：冻结环境 0/7 抓取、0/7 堆叠；校准环境 7/7 抓取、7/7 堆叠，按事先定的 6/7 门槛记为通过复核。校准环境文件 SHA：calibrated_env.py 2c090338…、controller_fit.json 3dbcff65…，未修改。
- 冻结模型过新评测管线：448 窗口关节 RMSE 0.0227669682 rad、夹爪 MAE 0.747275 mm、过渡窗口 4.023 mm，与此前验收记录一致；新增图像依赖探针系数 0.035（换成另一条轨迹的图像，输出只向对方命令移动 3.5%）。

结果、对比表与推荐候选待训练和评测结束后补记；在此之前以上只是启动与预检记录，不代表任何方案有效。


## 2026-10-13 π0.5 v2 过夜训练完成：加长训练的方案 A 首次在本地完成堆叠

5 个方案均按计划步数完成（约 5.1 小时/个，无提前截止、无崩溃），训练后自动评测 13:23 UTC 全部结束。报告 evaluation/pi05_v2_20261013/REPORT.md（本地 pi05_v2_20261013/REPORT.md），汇总 summary.json / SUMMARY.md。闭环均为本地自建仿真（7 个验证初始布局、官网 prompt、seed42、chunk16、210 秒），非官方成绩；测试划分未使用。

| 模型 | 参数步数 | 448 窗口验证误差 | 关节 RMSE | 图像依赖 | 校准环境 抓取/堆叠/到位木块 | 冻结环境闭爪 |
|---|---:|---:|---:|---:|---|---|
| 冻结模型 | 1750 | 0.00462 | 1.30° | 0.04 | 0/7、0/7、0/14 | 6/7，约 206 秒 |
| A 加长（验证最优） | 14000 | 0.00197 | 0.92° | 0.04 | 7/7、0/7、3/14 | 7/7，约 14.5 秒 |
| A 加长（最终） | 15000 | 0.00202 | 0.94° | 0.04 | 7/7、2/7、8/14 | 7/7，约 14.4 秒 |
| B 状态鲁棒 | 15000 | 0.00374 | 1.39° | 0.48 | 6/7、0/7、6/14 | 0/7 |
| C 去掉状态（最优/最终） | 13500/15000 | 0.00343/0.00328 | 1.27° | 0.91/0.90 | 0/7、0/7、0/14 | 0/7 |
| D 抓取加权 | 15000 | 0.00349 | 1.35° | 0.59 | 0/7、0/7、0/14 | 0/7 |
| E 优化器 | 7500 | 0.00438 | 1.48° | 0.49 | 7/7、0/7、3/14 | 0/7 |

- 环境复核（专家命令重放，7 条验证示范）：校准环境 7/7 抓取、7/7 堆叠（通过 6/7 门槛，参数未改，SHA 不变）；冻结环境 0/7、0/7。冻结环境里所有模型抓取与堆叠均为 0/7。
- 判断：冻结模型的主要问题是训练不足；削弱状态输入（B/C/D）与换优化器（E）没有超过 A。C 夹爪反复开合抓不起来；D 的过渡窗口夹爪误差最低（0.92 mm）但闭环 0/7 抓取，离线改善未转化为闭环。B–E 在冻结环境 210 秒内都不闭爪。
- 按事先定的规则（校准环境先比抓取、再比堆叠）推荐候选：pi05v2_A_long_s42_20261013 最终参数（15000 步）。已通过本地协议自检（candidate_protocol_check.json），未上线；换上公网端点需加网关路由并重启网关，待用户同意。
- 需谨慎：每个模型仅 7 个场景、1 个种子；A 相隔 1000 步的两份参数堆叠数为 0/7 与 2/7，波动大，2/7 不能当成功率。本地成功判据为 15 mm；A 最终参数在场景 46 把两块叠到正确高度但一块偏 21 mm，计为未成功。B/C 的验证误差高于 A，不能排除更长训练后追上。校准环境通过专家重放但图像为本地渲染，是否采信由用户决定。
- 收尾核查（final_integrity.json）：两套环境文件 SHA 不变；公网 π0.5 服务校验的源码哈希不变；隧道/网关/π0.5 服务未重启；8 个 tower 服务 running；GPU2–7 已释放；磁盘剩余 169 GB（新增 5 个 run 共 84 GB）。未提交官网，官网 Check 问题待与用户一起排查。


## 2026-10-13 第 1 步：A 的多种子评测；第 2 步续训已启动（进行中）

用户批准“先测准 A，再沿训练更充分继续”。无公网端点改动、无官网提交、环境未改。

第 1 步（无训练，校准环境，7 个验证场景 × 种子 42–46，共 35 条/组；seed_study.json、placement_analysis.json、sampling_steps_*.json）：

| 组 | 完整堆叠 | 95% 区间 | 有效抓取 | 主要未成功原因 |
|---|---:|---|---:|---|
| A 最终参数（15000 步），执行 16 步 | 5/35（14.3%） | 6%–29% | 35/35 | 只放好一块 16；两块都叠上但一块偏心 14 |
| A 验证最优（14000 步），执行 16 步 | 0/35 | 0%–10% | 33/35 | 两块都叠上但偏心 19；只放好一块 9 |
| A 最终参数，每次只执行 8 步 | 0/35 | 0%–10% | 1/35 | 34 条没有抓起 |

- 放置偏差是系统性的：A 最终参数放到堆上的 54 块，相对目标中心的平均偏移为 [−10.6, −11.7] mm（各轴标准差 7.1/3.9），偏移均值的模长 15.8 mm，与本地 15 mm 判据几乎重合；只有 35% 的木块落在 15 mm 内。录制示范的最终偏差中位数 3.4 mm、最大 4.7 mm；校准环境专家重放中位数 3.9 mm、最大 5.1 mm，说明偏差来自策略而非环境。
- 抓取时同样有固定偏移：闭爪期间夹爪相对木块静止，但比示范位置高约 8 mm（A 最终）/ 17 mm（A 验证最优），各种子间标准差约 2 mm。属于位置偏差，不是时序不同步。
- 采样步数 10/20/50 的离线对照：关节 RMSE 0.94°/0.98°/1.03°，增加步数没有好处，平均有符号误差不变，保持 10。
- 缩短执行步长到 8 明显变差，保持 16。
- 代码快照：昨夜版本的 comparison_pi05_v2.py 在本次多卡改造时被覆盖，已按 run 配置记录的 SHA（635820b6…eeb6c）还原并存入 evaluation/pi05_v2_20261013/code_snapshot_overnight，完整哈希一致。

第 2 步（训练，16:13/16:18 UTC 启动，约 5.3 小时，优雅截止 22:50 UTC）：
- comparison_pi05_v2.py 增加多卡数据并行与 --init-params；预检：4 卡 batch 32 约 1.29 秒/步（吞吐为单卡 3.7 倍，峰值显存 53 GiB/卡）；多卡保存的参数单卡恢复后验证数值相差约 1e-6（批划分带来的数值差异，非逐位相同）；从 A 最终参数热启动首步 loss 0.00077。预检 run 已删除。
- Y（主线）：tower-pi05v2-Y，GPU4–7，从 A 最终参数续训 15000 步，batch 32，峰值学习率 1e-5、warmup 500，其余同 A。run：comparison/runs/pi05v2_Y_cont_b32_s42_20261013。
- Z（辅助对照）：tower-pi05v2-Z，GPU2–3，同样续训 15000 步，batch 16，EMA 0.999。与 Y 同时差 batch 与 EMA 两项，只作参考。run：comparison/runs/pi05v2_Z_cont_b16_ema_s42_20261013。
- 训练后自动评测（post_eval2.sh，tower-pi05v2-eval-Y/Z）：离线指标；冻结环境种子 42；校准环境种子 42–46 各 7 场景；best 与 final 各评一次，输出 closed_loop_round2/。

尚无第 2 步结果。


## 2026-10-13 第 2 步完成：续训降低了离线误差但没有提高堆叠成功率；失败原因是“边移动边松手”

Y、Z 均按计划 15000 步完成（约 5.3 小时），训练后自动评测 22:06 UTC 结束。报告 evaluation/pi05_v2_20261013/REPORT_round2.md（本地 pi05_v2_20261013/REPORT_round2.md），数字 round2_summary.json。校准环境，7 个验证场景 × 种子 42–46，每组 35 条，执行步长 16；本地自建仿真，非官方成绩。

| 模型 | 448 窗口验证误差 | 关节 RMSE | 完整堆叠 | 95% 区间 | 抓取 | 两块都叠上（含偏心） |
|---|---:|---:|---:|---|---:|---:|
| A 最终（15000） | 0.00202 | 0.94° | 5/35 | 6%–29% | 35/35 | 19/35 |
| A 验证最优（14000） | 0.00197 | 0.92° | 0/35 | 0%–10% | 33/35 | 19/35 |
| Y 续训 batch 32 最终 | 0.00129 | 0.78° | 3/35 | 3%–22% | 35/35 | 18/35 |
| Y 续训 验证最优（+14500） | 0.00130 | 0.77° | 0/35 | 0%–10% | 35/35 | 12/35 |
| Z 续训 batch 16 + EMA | 0.00128 | 0.76° | 0/35 | 0%–10% | 35/35 | 14/35 |

- 判断：再训练 4 倍数据使离线误差降约 36%，闭环堆叠成功没有提高（3/35 对 5/35，噪声范围内）；“训练更充分会改善放置”未获支持。推荐候选仍为 A 最终参数，未上线。
- 放置偏差分解（第一块木块松手时刻）：示范松手时夹爪相对目标中心 [+1.9, −0.3] mm、水平速度 3.8 mm/s；A 为 [−18.2, −12.1] mm、40 mm/s；Y 为 [−18.6, −14.5] mm、28 mm/s。木块在手中的偏移与松手后滑移均很小。场景 46 时间线：示范松手前 4 秒已在目标上方静止（悬停约 2.5 秒、下降、稳定约 0.8 秒）；A 松手前 4 秒还在 27 cm 外，无停留，木块离落点 20 mm 高时松开；Y 松手时离目标 6–7 cm。Y/Z 抓起到松手的时长比示范短约 2–3 秒。
- 解读（未单独验证）：模型只看当前帧与当前关节角，没有时间或历史，无法复现示范里的悬停等待，于是边移动边松手；更多训练不解决这一点。
- 环境不是原因：示范最终放置偏差最大 4.7 mm，校准环境专家重放最大 5.1 mm。
- 新记录的风险：55 条示范的初始布局几乎相同（源堆与目标中心各只在约 6 mm 范围内变化，朝向不变）；官方 track 版本为 20261010-v2-ood，准备报告记载官方场景包含分布外布局，公开文档未说明具体差异。本地 7 个场景均为分布内，测不出布局泛化；现有模型图像依赖约 0.05。
- 收尾：两套环境文件与公网服务校验的源码哈希不变，隧道/网关/π0.5 服务未重启，8 个 tower 服务 running，GPU2–7 已释放，磁盘剩余 132 GB（Y 24 GB、Z 12 GB）。未提交官网。


## 2026-10-14 为官方评测准备三个新 π0.5 端点（本机服务已就绪，公网开放待用户执行）

用户要求把最新模型都挂上端点，由其本人去官网评测。无训练、未改环境。

- 官方已跑过一次：网关记录显示 ACT 端点收到 10 个完整连接，每个约 132 次推理（210 秒跑满），π0.5 旧端点只有资格检查的短连接。据“成功会提前结束”推断 ACT 大概率 0/10，官方指标与录像待用户提供。
- 新服务（服务器 deployment/task32_v2_20261014，本地副本 deployment_v2_20261014/）：serve_v2.py 复用冻结适配器的请求处理、种子流、图像路径与动作裁剪，只换预测器；不做任何状态预处理（仅接受 state_mode=recorded 的 run）；启动时对全部推理文件做 sha256 并冻结为 artifact identity；用全零图像预热；按连接被动记录低维观测（关节角、夹爪开度、step_index、sim_time_s、各相机平均 RGB）与返回的动作，不存图像，不反馈给策略。
- 三个模型以 systemd 临时单元运行，仅监听 localhost：tower-task32-v2-a15k（GPU2，9205，task32-pi05-A15000-v1，A 最终 15000 步）、tower-task32-v2-y30k（GPU3，9206，task32-pi05-Y30000-v1，Y 最终）、tower-task32-v2-z30k（GPU4，9207，task32-pi05-Z30000ema-v1，Z）。三者本地协议自检通过（*_local_check.json）。
- 公网开放尚未完成：需要给现有网关加三条密钥路径并重启网关（隧道不重启、域名与两个旧 URL 不变）。该步骤被会话的权限检查拦截，脚本 enable_public_routes.py 已上传待用户本人执行；执行后再做公网自检并把 URL 写入本地私密连接单。旧的两个公网端点当前仍正常。

- 后续（同日）：用户本人执行 enable_public_routes.py，输出 ROUTES_ENABLED，网关重启、隧道 NRestarts=0、域名与旧 URL 不变。经公网完整自检五个端点全部通过（deployment/task32_v2_20261014/public_probe_v2.json、public_probe_old_after_restart.json；推理往返约 1.1–2.3 秒）；本机握手检查三个新 URL 均通过。三个新 URL 已写入本地私密连接单 submission/TASK32_MODELS_PRIVATE.txt（gitignore），不在日志中记录完整路径。


## 2026-10-14 第 2 步判别性分析（无训练）

用户同意第 2 步分析，并决定先跑 A 的官方评测（截至 04:04 UTC，A 端点只收到资格检查类连接，正式评测尚未开始）。方向整理见 DIRECTIONS_20261014.md。服务器 evaluation/analysis_20261014（step2_cpu.py/json、step2_gpu.py/json），本地副本 analysis_20261014/。

1. 标签歧义审计（40 条训练示范，CPU）：在“手臂静止 ≥5 步”的帧上，只给后臂状态时，其余示范同类输入后 16 步命令的 RMS 差为 0.031 rad，59% 的帧属歧义；加“已静止步数”后降为 0.0125 rad、16%；加速度与静止步数合计为 0.0125 rad、16%（全体帧 0.0122 rad）；加绝对时间 0.022 rad、40%；加左臂时钟 0.024 rad、44%；加 0.8 秒短历史 0.025 rad、47%。按示范时间线固定重规划时，落在静止段的比例在执行步长 8/16/32/48 下为 18%/19%/13%/24%，与对齐有关，长块没有系统性收益。
2. 示范的成功判定：sim/success 只在最后一帧（稳定之后）为真；生成器事件含 grasp_center_verified（水平误差上限 3 mm）、placement_ready_open_loop（残差约 2–3 mm）；事件中没有出现放置阈值，官方容差仍未知。
3. 夹爪开度（A 最终参数，校准环境）：夹住并抬起时 49.4 mm（p5–p95 49.36–49.42），闭合但未碰到木块时中位 44.7 mm（p5 43.9，p95 52.5），二者可分。
4. 官方口径近似（A 最终，35 条）：抓取率 1.0；放置率在 5/10/15/20/25 mm 下为 0/0.06/0.23/0.41/0.59，整任务成功 0/0/5/10/19。Y、Z 同口径不优于 A。
5. 种子与场景的散布（A 最终）：第一块松手时刻在同一场景不同种子间标准差 1.05 秒，场景间均值标准差 0.43 秒；放置 XY 种子间标准差 [6.9, 3.4] mm，场景间 [4.2, 2.4] mm；平均偏移 [−15.8, −11.5] mm。采样随机性大于场景差异。
6. 左臂输入消融（A 最终，7 条验证示范离线，同一采样键）：松手与闭爪时刻误差在六种左臂条件下都只有 0.06–0.43 步，时钟平移 ±5 秒也不改变松手时刻，说明 A 不靠左臂时钟定松手。关节 RMSE：录制值 0.0108、只保留时钟 0.0118、训练中心常数 0.0158、平移 ±5 秒 0.017–0.019、本地仿真实际的左臂值 0.0213 rad。即本地仿真喂给 A 的越界左臂输入使其手臂预测误差约翻倍，本地闭环可能低估了 A。“悬停静止步数”指标阈值过严（录制输入也接近 0），作废。
7. 采样散布（离线 16 个种子）：松手步标准差 0.52 步；块末端关节散布 0.019 rad。

判断：时间结构问题应通过“已静止步数（加速度）”这类服务端可算的输入解决，绝对时间与左臂时钟帮助有限；不活动的左臂维度应在训练中固定，避免依赖仿真数值细节；采样随机性是放置散布的主要来源之一，可考虑推理侧降方差；夹爪开度可用作通用的抓取判据。以上均为本地与离线证据，官方结果待 A 的评测。


## 2026-10-14 外部建议取舍与官方评测口径复核（只读调研）

用户询问两条外部建议（Spatial Forcing 即插即用模块；LeRobot + OpenPI + RLinf 做 RL，上层加任务分解、状态记忆、成功检测、失败恢复）哪条更合适、如何结合，并要求二次核对官方评测方式。四路只读调研、两轮独立审查，没有运行训练或闭环评测。全文见 ADVICE_AND_METRICS_20261014.md。

1. 结论：第二条建议的“上层”（阶段与状态记忆、成功检测）最对口；SF 对“边动边松手”和恢复无效，只在位姿或光照场景是主要失分时才有条件考虑；RLinf 在线 RL 本期不可行（H20 无 RT Core 跑不了 Isaac、没有可产生失败数据的保真环境、校准环境只读）；迁移 LeRobot 无收益。组合方式是把记忆和检测做成轻量的即插即用输入（服务端由自身命令历史计算“已静止步数”和“已完成松手次数”），外加不需训练的夹爪检测。
2. “失败后无法重新开始”：官方日志显示策略回到停放位后盲目重放整套动作，在空的源位置反复空夹；示范里没有恢复动作（recovery_attempt 全 0），本期学不到真正的恢复，计划改为抑制重放、停在停放位以保护塔并降低 ODR。
3. 官方口径（06:35 UTC 主会话重新打开 Results 页和 Reset and seeds 页复核）：TSR 是唯一排名依据；GSR/PSR 的分母是计划数，含跳过和未开始的操作；LHPR 计入失败之后的成功；ODR 以非目标木块中心位移 >10 mm 计扰动、每 episode 计 G+P+1−task_success 步；所有指标先加总计数再相除；policy_seed_mode=fixed 时 10 个场景用同一 reset 种子，重复提交不能重新抽签；放置容差、稳定判据、成功是否提前结束 episode、平局规则和总榜公式均未公开。
4. 官方日志复核（06:32 UTC，A 端点 obslog）：-8 在 21 次推理、仿真 32 s 时中断；-11、-12 均跑满 132 次推理（209.6 s）并正常关闭，左臂第 1 关节漂移 6.706e-6 rad/s 与示范一致，每条 7 次闭爪、7 次张开；-13 正在进行。
5. 提出的方案（P0–P2）均待用户批准：P0 保持 A 端点与隧道不动、评测结束后按 trial_id 对齐官方逐 episode 结果；P1 计数器时序变体加 A-seed43 噪声底、N 样本否决“边动边张爪”；P2 空夹检测、SF 探针（有条件）。另列出需向组委会确认的问题。


## 2026-10-14 第 3 轮启动：Y/Z 退役、A 官方日志、计数器变体与推理侧变体（夜间）

用户批准“按照建议往下走；Y、Z 退役”，并要求夜间计划。计划与实时状态见 OVERNIGHT_PLAN_20261014.md；代码在本地 pi05_v3_20261014/，服务器 evaluation/pi05_v3_20261014/ 与训练根目录（comparison_pi05_v3.py、pi05_v3_phase.py、pi05_v3_policy.py、pi05_v3_candidate.py；不修改 A 端点加载的 pi05_v2_policy.py 与 tower_current_adapter.py）。

1. Y/Z 退役：07:08 UTC 停止 tower-task32-v2-y30k、tower-task32-v2-z30k（05:56 后无流量）；删除两 run 的 checkpoints（36 GB），保留配置、日志、指标；磁盘剩余 167 GB。网关里两条路由仍在，指向已停的后端，待下次由用户重启网关时移除。
2. A 官方评测（obslog，analysis_20261014/official_a_run.py，sha256 9c301197…）：-11 至 -16 六条跑满 210 s；-8/-9/-10（05:08）、-17（06:51，光照更亮）、-18（07:05）中途断开，网关记录均为客户端一侧先断、网关以 1011 关闭后端，隧道日志 05:31 后无断线记录。运动学估计（代理模型 FK，相对训练示范同一量的均值）：第一块 xy 偏 1.8–5.6 mm；第二块 5/6 条偏 8.1–12.0 mm、方向一致（约 x+9、y+6），松手前 1 秒手臂运动 0.0054–0.0078 rad/步（示范最大 0.0072，阈值 0.0175），即停稳但位置偏；5/6 条第二次松手同在 49.4–49.5 s（固定种子下同一请求序号）。每条约 100 s 起盲目重放，第二次松手后闭爪 5 次、空夹 2–4 次。官方日志脚本 official_obslog.py（f9e29e45…）、official2.py（b59da7ca…）已归档到 analysis_20261014/。
3. 计数器审计（phase_audit.json）：命令历史算的“已静止步数”使静止段歧义 58.9% → 17.2%（状态算 16.5%），16 步边界且静止 63.2% → 18.2%；“已完成松手次数”对歧义无额外作用（用于标记完成、抑制重放）；40 条示范末尾松手计数均为 2。否决阈值 0.0175 rad/步 = 训练示范最大值 0.01165 × 1.5；A 本地闭环松手块 51% 超阈值。官方 step_index 增量 849 次均为 16。
4. 预检（preflight.json）全部通过：历史与 episode_features 逐位一致（0 处不符）；3 步 T 预检参数恢复误差 0；A final 经 V3Candidate 与冻结适配器 6/6 逐位相同；否决模式在无松手时与原策略一致。预检检查点已删除。
5. 训练（各 1 卡，15000 步，batch 8，lr 1e-5，6.5 h 截止）：S43（A 配方，种子 43，GPU4）、L（state-mode robust、噪声 0，GPU5），07:12 起，v2 脚本（单卡下与 A 的脚本计算等价）；T42（GPU3）、T43（GPU7，只存 final），07:35 起，comparison_pi05_v3.py --phase-input counters。各自训练结束后由 post_eval3.sh 自动评测：离线、冻结环境种子 42、校准环境种子 0（官方 reset 种子）与 42–46。
6. GPU6（inference_variants.sh）：A final 离线采样研究（sampling_offline.py + sampling_fk.py，区分第二块偏差中的噪声与偏差），随后校准环境闭环：原样（种子 0、42）、中心样本 8 选 1、否决 8 选 1（种子 0、42–46）。
7. 代码审查工作流（4 个视角 + 对抗核实）在训练启动后并行进行，结论稍后记录。


## 2026-10-14 第 3 轮更正：代码审查、T 停止并改为 G（夹爪事件计数器）、离线采样研究

1. 代码审查工作流（17 个代理，4 个视角，对抗核实）证实：命令历史上的“已静止步数”在推理时攒不起来（模型命令逐步抖动 2–8 倍于阈值，块交接还有 0.013–0.032 rad 跳变）；A 本地闭环 4110 个请求边界中 99.9% 为 0、最大 1。08:00 UTC 停止 T42/T43（各约 1100 步，验证 MSE 正常），删除其检查点，run 目录留 ABORTED.txt。
2. 改用 events 计数器（pi05_v3_phase.EventCounter）：距上一次后爪开合事件的已执行步数（滞回：低于 50 mm 为闭、高于 70 mm 为开；上限 300）与松手次数（上限 2）。审计（phase_audit.json，旧版存为 phase_audit_v1_still_counter.json）：静止段歧义 58.9% → 18.9%，全部帧 28.2% → 15.4%；示范开合间隔 105–148 步，每条 4 个事件；A 闭环命令上的事件间隔最短 23 步、中位 116 步，无抖动误判。预检（preflight.json）全部通过（两种计数器的历史一致性 0 处不符；恢复误差 0；候选一致 6/6；模型看到的计数随时间正常累加）。08:06 UTC 启动 G42（GPU3）、G43（GPU7，只存 final，单次保存下限 20 GiB），各自训练后自动评测。
3. 审查的其他已证实项：release_motion 窗口改为排除“上一条历史命令 → 本块第一条命令”的一步（示范与推理同一规则；阈值不变 0.01748；A 本地闭环超阈值比例 51% → 30%）；官方日志分析的夹住/空夹判定、放块配对、命令时间线三处已修正（official_a_run.py sha256 2e8cbd0b…）。修正后：6 条完整官方 episode 每条 2 次夹住、第二次松手后 5 次闭爪全为空夹；两次松手前手臂运动均低于阈值（第一块 0.0056–0.0145，第二块 0.0054–0.0089）；放置偏差不变（第一块 1.8–5.6 mm，第二块 6.2–12.0 mm）。
4. 离线采样研究（A final，7 条验证示范，松手窗口 × 16 种子 × 8 样本；sampling_offline.py + sampling_fk.py）：原样第二块松手偏差均方根 3.4 mm（模型偏差 2.2、单次噪声 2.5），10 mm 内 100%；8 样本中心样本 3.1 mm；8 样本平均 2.3 mm（噪声 0.9 mm），全程手臂误差 0.0122 → 0.0107 rad；否决变体离线几乎不触发。判断：官方第二块约 10 mm 的一致偏差不是单块采样噪声，而是闭环逐块累积（固定种子下各 episode 噪声序列相同）；GPU6 队列追加“8 样本平均”闭环（followup_gpu6.sh）。
5. 夜间计划已更新（OVERNIGHT_PLAN_20261014.md）。


## 2026-10-14 推理侧变体闭环结果（A final，校准环境，种子 0 与 42–46，各 42 条）与第二轮安排

本地 15 mm 口径（round3_summary.py / round3_summary.json）：原样 5/42（种子 0 为 0/7），15 mm 放置率 0.20，第一/第二块偏差中位数 19.7/21.6 mm，第二次松手后平均闭爪 7.4；中心样本 8 选 1 为 2/42、0.18、21.4/26.0 mm、9.0；否决 8 样本 5/42、0.27、17.1/21.3 mm、6.0（每条松手块 8–15 个，被否 2–6 个，均找到可接受样本）；8 样本平均 5/42、0.23、18.8/24.7 mm、8.8。按事先判据三者都不达标。本地第一块即偏约 19 mm（42 条中仅 1 条在 10 mm 内），本地环境无法检验官方“第一块准、第二块漂约 10 mm”的问题，故结论为“本地测不出收益”。第 3 轮服务路径对 A 种子 42 的 7 个场景与 10 月 13 日逐块完全一致（确定性检查通过）。此前的“每 8 步重规划”为 0/35（抓起仅 1/35），不再考虑。

第二轮不开新训练：A、S43、L、G42、G43 的 final 各补跑种子 47–53（extra_seeds.sh，单元 tower-pi05v3-extra-*），使每个模型 91 条；A 已于 09:30 UTC 在 GPU6 开始，其余在各自训练后评测结束后在原 GPU 上接着跑。


## 2026-10-14 下午：全程 210 秒复跑、核实工作流、"完成后保持"、G-pad、租用仿真服务器

1. 第 3 轮 final 对比（本地校准环境，种子 0 与 42–53，各 91 条，本地"成功即停"）：15 mm 成功 A 7、S43 0、L 0、G42 50、G43 33；10 mm 下 G42 1、其余 0。报告见 pi05_v3_20261014/REPORT_round3.md，结果 JSON 在 pi05_v3_20261014/results/。
2. 独立核实工作流（统计、迁移、评测假象三个视角）：方向成立（按种子配对 G42 对 A 11 胜 1 负），但优势集中在 12–15 mm，且被"成功即停"放大；本地 A 的松手命令（运动学）偏 31–49 mm，G 约 8–9 mm（local_release_fk.json），说明 G 对本地环境偏差更鲁棒，但官方第二块约 10 mm 偏差未被证明修好。
3. 全程 210 秒复跑（closed_loop_v3.py --full，种子 0、42–46，各 42 条，按结束时状态判定）：结束时 15 mm 成功 A 4、G42 7、G43 0；G42 中途搭成 30 条中 23 条之后被盲目重放碰坏。示范在第二次松手后 93–99 步即结束、末尾手臂仍在收回，训练数据里没有"完成后不动"。
4. "完成后保持"（pi05_v3_candidate.py done_hold=100：本连接已执行命令中数到 2 次松手且之后满 100 步，保持最后命令；100 取自训练示范）：结束时 15 mm 成功 A 4→4、G42 7→19、G43 0→8；第二次松手后闭爪 8.4/5.4/4.4 → 0.6/0.8/0.3。属人为后处理，有"硬编码"风险。
5. G-pad（comparison_pi05_v3.py --pad-end 250 --pad-stride 5：训练示范末尾补 250 帧"原地保持"，2000 个补帧窗口约占 8%；预检通过）：种子 42/43 于 15:02 UTC 起在 GPU5/GPU7 训练，只存 final，训完自动全程评测（full_eval2.sh）。
6. 官方：Y30000 的评测在 15:06 UTC 失败，因 Y 已于 07:08 退役、参数已删，网关连后端被拒（ConnectionRefusedError）；已请用户取消 Y/Z 排队评测并补跑 A。G42 本机服务（tower-task32-v3-g42，端口 9208，未接网关）保持待命，暂不推荐上线。
7. 租用服务器（AutoDL，2×RTX PRO 6000 Blackwell 96 GB，图形/Vulkan/光追库齐全）：用户安装密钥、明确接受 NVIDIA Isaac Sim EULA、同意拷贝官方公开资产、Task3-2 示范与训练检查点。Isaac Sim 6.2（pip，Python 3.12）安装到 /root/autodl-tmp/envs/isaacsim62；阿里云已有公钥加入其授权列表，资产与示范由阿里云直接 rsync（push_sim_data.sh）。两台 MIT 机器（共享 8×RTX PRO 6000 Max-Q；单 RTX 4080）经只读检查后用户决定不用；未使用任何密码。


## 2026-10-14 晚：Codex 委派与 Isaac Sim 复刻环境（租用服务器）

1. Codex 委派：插件安装后，项目 `.codex/config.toml` 设为 gpt-6-astra / high / fast，并按用户同意把本仓库加入全局 `~/.codex/config.toml` 的受信任项目。Codex 的 Windows 沙箱在本机无法初始化（桌面版占用文件导致 ACL 设置失败），插件又总会显式指定沙箱；经用户同意，改为直接调用 `codex exec -s danger-full-access`，任务说明里写明范围（只动租用服务器、不碰阿里云、只读输入、不提交 git）。任务说明：isaac_sim_20261014/CODEX_BRIEF.md。
2. Codex 于 18:52–19:48 UTC 完成（报告 isaac_sim_20261014/REPORT_codex.md，代码 replica/，过程 isaac_sim_20261014/PROGRESS.md）：
   - M1：7 个固定场景复位与清单一致；四路相机与示范第 0 帧 SSIM 0.949–0.980；修复 mm/m 混用与 resetXformStack、夹爪辅助自由度、腕部相机近裁剪；PathTracing + OptiX（从 Ubuntu 580-server 包提取 nvoptix.bin，未替换驱动库）。
   - M2：示范 leader/qpos 30 Hz 零阶保持、PhysX 120 Hz；控制器参数 v005_response_filter（PD + 逐关节一阶响应，SHA256 33a2c332…，只依据录制示范标定，含验证示范）；7/7 验证示范双块叠放，xy 全部 < 5 mm，14 关节 RMSE 0.00168 rad；另 5 条训练示范 5/5。
   - M3：closed_loop.py 以 tower-infer-v1 跑满 210 秒（hold 假策略），接口与记录正常；路径追踪下 210 秒约 19 分钟墙钟。
   - Codex 报告：Isaac Sim 早期自动启动过 NVIDIA 匿名遥测进程，发现后停止并在入口禁用；停止前是否发送无法确认。
3. 独立复验（Claude，冻结 v005，replay_recorded_runs.py 从录制第 0 帧初始化，10 条从未参与标定的训练示范 000009/38/51/12/11/20/18/28/47/53）：10/10 双块叠放，5/10/15 mm 全部通过；最终 xy 1.6–2.2 mm，与录制最终位置差 1.5–4.0 mm，关节 RMSE 0.00164–0.00171 rad，每条约 21 秒墙钟（不渲染）。结果在租用服务器 replica/results/claude_heldout_train10_v005/。
4. 下一步：复刻环境里跑 A（及 G42、G42+保持），看能否复现官方日志（第一块 2–6 mm、第二块约 +x/+y 10 mm、第二次松手后 5 次空夹）；这是复刻环境作为"官方代理"的第二道验收。


## 2026-10-14 晚：G-pad 结果、G42 加保持规则的上线准备、复刻环境接入策略

1. G-pad（示范末尾补 250 帧"原地保持"）全程 210 秒评测（种子 0、42–46，各 42 条）：种子 42 中途成功 12、结束时 6（15 mm），第二次松手后闭爪 4.3；种子 43 为 0 / 0，闭爪 3.6。没有学会停下，且搭塔能力明显下降（G42 中途成功 30）。判断：策略松手后自己的闭爪命令会把事件计数清零，形成训练中没有的"已松手 2 次、计数很小"的组合；补帧也干扰了前面的阶段。训练侧补帧方案暂不采用。
2. 当前最好的本地候选仍是 G42 加完成后保持（结束时 19/42，A 为 4/42）。serve_v3.py 增加 --done-hold（保持规则与步数计入身份哈希，插件版本 1-hold100）；在 GPU5 启动 tower-task32-v3-g42h（本机 9209，policy_id task32-pi05-G15000events-hold100-v1，身份 sha256:fdce76bb…，未接网关），协议自检与带状态双连接自检均通过。enable_public_route_v3.py 默认上线该版本（参数 pi05-g42 可改为不带保持规则的版本），由用户在无评测进行时运行。
3. 复刻环境接入策略：阿里云 GPU4 起 A final 的本机服务（tower-replica-a-server，9314），反向 SSH 隧道 tower-replica-tunnel 把租用服务器本机 18787 转到它（只绑定 127.0.0.1）；租用服务器上 A 在场景 000046、种子 0 的 210 秒闭环正在运行。路径追踪渲染下约 0.6 分钟墙钟/仿真秒（整条约 2 小时），批量评测需改用实时渲染。


## 2026-10-14 深夜：复刻环境中的 A、提速、左臂漂移的保真缺口

1. 复刻环境中 A（场景 000046，种子 0，路径追踪原配置，210 秒，按结束时判定）：成功，两块 xy 4.0/4.5 mm；墙钟 3.5 小时。用 official_a_run.py（新增可选参数：日志路径、输出路径）与 replica_to_obslog.py 按官方日志同一方法分析：第一次松手 33.7 s（官方 24.0–25.4 s），命令位姿比示范高约 24 mm；第二次 54.5 s（官方 48.1–49.5 s）；第二次松手后闭爪 2 次（官方 5 次）。结论：复刻环境下 A 明显更慢，闭环行为与官方不一致。
2. 原因：全部 55 条示范的左臂命令 leader/qpos 恒定，而观测 observations/qpos 的左臂第 1 关节严格线性漂移 6.7056e-6 rad/s（各条标准差 1.3e-12，线性残差 < 2e-7 rad），第 7 关节约 3.2e-6±2.2e-6 rad/s，另有静差（j2 −0.00046、j4 +0.0027、j7 +0.0072 rad）；官方在 A 的恒定左臂命令下有同样漂移，复刻环境中左臂不漂（约 1e-9 rad/s），策略输入超出训练分布。统计存于租用服务器 left_arm_creep_stats.json。
3. Codex 任务 2（22:34–23:38 UTC，REPORT_codex_2.md）：真实策略 210 秒 episode 从约 3.5 小时降到 4.15 分钟（PathTracing 16 spp，只在请求步同步渲染四路观测相机，渲染时不推进物理）；首帧 SSIM 0.94–0.98；RTX 实时模式噪点严重（SSIM 0.04–0.12）被否决；示范重放轨迹与 Task 1 逐位一致，仍 7/7；batch_runner.py（并行、续跑、210 秒终态判定）与五类扰动开关（质量、摩擦、整体平移/偏航、逐层错位、光照）已实测。
4. 阿里云反向隧道 tower-replica-tunnel 扩为三个端口（只绑定 127.0.0.1）：18787→A（9314）、18788→G42 加保持（9209）、18789→G42（9208）。
5. Codex 任务 3（00:0x UTC 起，CODEX_BRIEF_3.md）：v006 复现恒定命令下的左臂漂移与静差（只依据示范标定），用 A 在 7 个场景、种子 0 上对比 v005/v006 与官方日志；时间允许再跑 A、G42 加保持、G42 三模型各 42 条。


## 2026-10-15 凌晨：实验看板（claude.ai 私有页面）上线

1. 按用户批准的计划，做了一个私有页面"TOWER 3-2 实验台"，放在 claude.ai，只有用户本人能打开。页面声明了 db、assets、user 三个能力。有三个标签：
   - 实验队列：计划 / 进行中 / 等你 / 完成 / 放弃，共 27 张卡片。每张卡片有创建时间和最近活动时间，时间取自训练目录、评测文件、官方连接、Codex 日志和规划文档的时间戳，详情里写明依据。
   - 结果矩阵：行是模型，列是"MuJoCo 校准·成功即停 / MuJoCo 校准·全程 210 秒 / Isaac v005 / Isaac v006"。可以切换阈值、种子集和指标，显示 Wilson 区间。点开格子能看到场景 × 种子网格和终态缩略图，还有配对 McNemar 检验和官方 A 日志表。
   - 录像：可筛选，时间轴上标出松手、首次成功和结束，可以点击跳转。
   代码和说明在本地 dashboard_20261015/（README.md、SCHEMA.md），服务器端在 evaluation/dashboard_20261015/。
2. 数据：build_data.py 在阿里云从每条 episode 的原始文件重算，复刻环境数据从租用服务器只读同步过来。共 27 个模型、34 个 run、1293 行：MuJoCo 校准 1260 行、Isaac v005 7 行、Isaac v006 26 行（三模型对比进行中，属部分结果）。另有 7 条重复 rollout 已去重。与 full_summary.json、round3_summary.json 以及 v2 的 summary / seed_study / round2 对账，90 项全部一致；另由一个独立核验脚本（verify_recon.py）逐行重算 1260 行 MuJoCo 数据，还人为埋了 12 处错误，全部被检出。
3. 媒体：
   - 30 张终态缩略图拼图。
   - 42 条录像，取全程 210 秒口径、种子 0、7 个场景，模型为 A、G42、G42+hold、G43、G43+hold、G-pad42，转码为 960×408、5 fps，每条不超过 1.4 MB。
   - 独立核对：每条都能完整解码，时长与原片相同，内容逐条对应原片。
   - 已上传到页面素材库，约 50 MB，额度 1 GiB。
   - 页面数据库共 132 个文档。
4. 隐私：输出字段采用白名单，并对数据和媒体清单做了正则扫描，没有主机、IP、端口、URL、连接或 trial id、密钥路径。没有上传官方示范视频。
5. 读回检查：用 ArtifactData 读回了 experiments、meta/status，experiment_notes、video_requests 为空。本地预览（dev_harness.mjs，内存数据库）中，三个标签、抽屉、备注、状态修改、播放与跳转都验证过；手机宽度下没有横向溢出。内置浏览器未登录 claude.ai，没有在正式页面上目测。
6. 待办：
   - 任务 3 跑完后，重新同步并重算 Isaac 数据。
   - 按计划补录复刻环境录像：3 个模型 × 7 个场景 × 种子 0，选定版本 v006，用 fresh 模式。
   - 处理页面上的录像请求和备注。

## 2026-10-15 TOWER 官网提交自动化：公开静态逆向与离线验证完成

1. 交付在 `submission_automation_20261015/`：`raw_site/`、`API_NOTES.md`、`tower_submit.py`、`README.md`，附离线测试、抓取/审计脚本与 `SELF_TEST.md`。REA 未在当前会话暴露工具且 PATH 无 CLI，依用户要求手工分析，未安装或升级工具。公开资源共 28 条 SHA-256 清单记录；唯一业务 API 请求为一次匿名只读 GET captcha 配置，其余为静态资源 GET。
2. 静态识别同源 `/api/v1`、Cookie + `/me` CSRF、endpoint 登记、qualification、带幂等键排队、列表轮询、带 retry generation 的失败条重试、结果与视频接口；track.json 是前端从 tracks 对象生成。接口逐项注明静态证据/已验证范围；没有猜测独立 track 下载或排行榜接口。
3. Python 标准库 CLI 实现 whoami/endpoints/save-endpoint/check/queue/runs/retry/result/watch，固定 Task3-2/10 Hz；写操作默认 dry-run，必须显式 `--execute`。动态匹配唯一 release，检查 qualification 和六条队列限制；未知状态、鉴权/限流/网络错误停止，不自动重试。模型 URL 只读自 `submission/TASK32_MODELS_PRIVATE.txt`，运行时会话只存环境/内存；未记录任何真实 URL 或凭证。
4. 证据：30 项离线单元测试通过；主帮助及九个子命令帮助通过；四类真实离线 dry-run 在禁止网络/子进程条件下通过；28 条资源哈希一致，37 个交付文件的连接单 URL/凭证后缀扫描通过。模拟写请求仅进入 fake transport，不代表官网实测；未运行模型握手预检。
5. 待用户首次登录验证：实际 cookie/附加头、登录后响应及分页、release id/version、逐 episode 计数 schema、写请求和幂等/Retry 服务端语义。结果保留完整脱敏服务端 JSON，不臆造缺失计数。本次没有登录、注册、官网状态更改、正式评测或训练，也未连接远程服务器、修改 submission 既有文件、网关/模型/模拟器或提交 git commit。


## 2026-10-15：官网失败排查、官方文档对照、G42+hold 上线、Task1–3 多任务训练启动

1. **官网截图（用户提供）**：
   - task32-pi05-Y30000-v1 提交两次，都是 0/10 failed。
   - task32-pi05-A15000-v1 failed，accepted 4/10，6 条 unfinished。
   - task32-act-s43-v1 evaluated 10/10，状态 awaiting_review。
   - 排查结论：
     - Y：10-14 07:08 UTC 我们把 Y 停服并删了权重；官网 15:06 才开始跑 Y，网关记录 9 次 ConnectionRefused。这是我方失误。
     - A：我方日志共 11 次尝试，其中 6 条跑满 210 s 并正常关闭，5 条中途断开（05:08 三条几乎同时断，06:51、07:05 各一条），断开前最后一条记录都是我方已发出的回复。每步约 6.5 s 耗在官方侧加 Quick Tunnel 上传，我方推理 0.08 s。断点在 worker ↔ Cloudflare ↔ cloudflared ↔ 网关这一段，具体哪一环待官方失败详情确定。6 条跑满只被接受 4 条，原因未明。
   - 规则：停服、删权重、改路由之前，先在官网确认没有排队、运行中或可补跑的条目引用它。
2. **G42+hold 公网路由**：用户 02:47 UTC 执行了 enable_public_route_v3.py。网关重启，隧道未重启（NRestarts=0），Y/Z 路由删除。
   - 新路由公网自检通过（握手、推理、重复 reset 一致、错误路径返回 404）。
   - URL 已写入本机 submission/TASK32_MODELS_PRIVATE.txt。
   - 公网 RTT 今天为 4–10 s（10-14 为 1.4–2.3 s）。下载结束后仍为 6.6–10.3 s，所以变慢不是下载造成的。
3. **官方文档**：https://challenge.tower-benchmark.com/docs/ 共 13 页，连同搜索索引、两个入门代码包已保存到 official_docs_20261015/（HTML 原文、文本版、MANIFEST）。
   - 差距分析见 official_docs_20261015/GAP_ANALYSIS.md：四个领域分别对照，汇总后做了对抗式核实。
   - 要点：接口合规；Quick Tunnel 没有可用性保证；每队同一时间只跑一个评测；prompt 应使用 observation.instruction；评测有 10 类场景（光照 0.25–2.0×、色温 3000–8500 K、整体平移 ≤15 mm/10° 等）；排行榜规则文档未写明。
4. **数据**：
   - 官方数据集新增 Task4/5（各 2 个变体 × 50 条，共 178 GiB）。Task1–3 未变，官网指定 revision 为 5ad6adc9（与 cefb1139 在 Task1–3 上逐字节相同）。
   - 经服务器现有代理（属于用户 xinhai，用户已同意使用）下载 Task1–3 缺失的 275 条，共 202.5 GiB。01:39–04:10 UTC 完成，SHA256 全部通过。
   - 预处理 prepare_mt.py：Task3-2 用新代码重建，与 comparison/prepared 逐字节一致。04:12 UTC 生成 comparison_mt/data_protocol_mt.json：331 条，Task3-2 沿用 40/7/8，其余任务按种子 20261011 划分；未发现真正重复的初始布局，此前所说的 17/38、48/53 只是取整巧合，系误判。
5. **用户决定**：
   - 多任务模型 prompt = 官方指令原文 +（two-/three-layer variant）后缀，训练和推理共用 comparison_mt/mt_prompt.py。
   - 训练加光照增强：p=0.5；亮度对数均匀分布于 0.25–2.0；色温 3000–8500 K，增益做 luma 归一化，只改色度。
   - 单卡 GPU7。
   - A 等下载结束后再补跑（用户点 Retry）。
6. **多任务训练启动**：
   - 04:52 UTC，systemd 单元 tower-mt-train，GPU7。
   - run 目录：comparison_mt/runs/pi05mt_t123_s42_20261015。
   - 配方同 A：batch 8，峰值学习率 1e-5，30000 步；任务按 √帧数加权；每 1000 步分任务验证；保存 best+final。截止 18:30 UTC。
   - 代码：train_mt.py fd0561a5…，protocol 45af5975…，norms 79c87a09…。
   - 实测 1.21 s/步，显存 88 GB。
   - 正式数据上的 preflight 与 smoke 测试、单元测试（87/87、27/27）均通过。
7. **复刻环境任务 3**：
   - 本机 Codex 进程随上次会话结束而停止；服务器上的矩阵和收尾脚本仍在运行。
   - 01:37 UTC 阶段结果（v006，种子 0/42，每模型 14 条，15 mm）：A 14、G42+hold 9、G42 2。这与 MuJoCo 校准环境的排序相反，需要官方结果来判断哪个本地环境可信。

## 2026-10-15：tower_submit 一键流程完成离线验证

1. `tools/tower_submit/tower_submit.py` 新增 `submit`：选择 endpoint 与 Task3-2/10 Hz release，复用 Check、资格与容量检查，单次排队后以 runs 差集和显示名确认唯一新 run，等待 evaluated/failed 并导出完整脱敏结果。支持 `--resume`、等待时限、可选本地预检；超时不取消官网任务，失败不自动 Retry，默认 dry-run 不发送业务 POST 或轮询。
2. 账号文件登录的 GET 401 仅续期并重试该 GET 一次；连续 401 停止，业务 POST 401 不续期、不重发，Cookie 模式保持直接停止。结果 JSON 独占创建，进度日志只追加 UTC 时间、状态、episode 计数和指标。README 已补一键用法、首次真实使用建议及实测边界。
3. 证据：`powershell -NoProfile -ExecutionPolicy Bypass -File tools\tower_submit\tower.ps1 selftest` 返回 0，57 项离线测试全部通过。覆盖完整成功流程、资格失败、已 passed 跳过 Check、run 未找到/不唯一不重发、评测失败不 Retry、resume、会话续期、dry-run、容量、超时、日志脱敏和结果不覆盖。测试使用临时合成账号、模拟 HTTP 响应，并阻断真实 socket 和未模拟子进程。
4. 本次未读取真实账号文件、未登录或请求官网、未连接服务器或模型服务、未运行 `check_task32_endpoint.ps1`，未修改策略/评测环境、未提交 git commit。以上仅为 CLI 离线验证，不是正式仿真或评测成绩。`/tracks`、preflight 实际结构、业务写接口及列表可见时序、真实会话续期、逐 episode 结果字段仍待用户实测。

## 2026-10-15：tower_submit 官网视频下载完成离线验证

- 新增只读 `videos`：列表、网页 repeat 编号与相机筛选，支持 evaluated/failed；流式下载、2 GiB 上限、Content-Type/长度校验、`.part` Range 续传及 200 回退、同大小跳过和冲突保护。逐文件保存含 SHA256/旋转角度的脱敏 `index.json`；复用请求间隔和 GET 401 单次续期，错误停止并报告完成数。新增 `submit --videos four|all` 在结果导出后下载，默认不下载；README 已更新。
- 证据：`powershell -NoProfile -ExecutionPolicy Bypass -File tools\tower_submit\tower.ps1 selftest` 返回 0，86 项离线测试全部通过；指定代码/测试/README 的 `git diff --check` 通过。测试只用合成凭证、临时目录和模拟响应，阻断真实网络与未模拟子进程；索引脱敏测试通过，确认 `.gitignore` 已忽略 `*.mp4`。
- 未读取真实账号文件、未登录或请求官网、未连接服务器/模型服务、未提交 git commit。两个视频接口的真实列表、响应头、Range 和会话续期仍待用户实测；以上不是正式评测成绩。

## 2026-10-15：官网结果 G15000events-hold100 与 ACT 对照（tools/tower_submit 拉取）

1. G15000events-hold100（run d3adef0d，track tower-sim-task3-2 / 20261010-v2-ood，10 Hz，2026-10-15 08:39 UTC 评完）：TSR 0、GSR 1.00、PSR 0.10、LHPR 0.55、ODR 0.031。逐条：10 条抓取都是 2/2；8 条放置 0/2（进度 2/4），2 条放置 1/2（进度 3/4）；1 条碰到其他积木。
2. 对照 ACT（run f4af9e21，2026-10-13 评完）：TSR 0、GSR 0.65、PSR 0.05、LHPR 0.35、ODR 0.042。
3. 视频（四路拼接，用 `tower submit --resume ... --videos four` 下载到 official_results/videos/<run>/，截图在 frames/）：G 的 10 条在 57–76 秒后画面完全静止（ffmpeg freezedetect），即两块都搬完后双臂收回不再动，剩余约 135–150 秒没有用上，积木停在错开的台阶状态；ACT 10 条到 210 秒都在动，多数夹着积木悬停或放歪。
4. 官网结果 JSON 的逐条指标 `episode_metrics` 以另一套 ID 为键，和视频的 attempt_id 对不上，逐条只能靠看视频匹配。
5. 这是官方闭环结果，不是本地仿真；G 评测已结束，其模型服务不再受「评测中不得下线」约束。

## 2026-10-15：Task3-2 官网录像展示页（静态网站，待发布）

- 新增 `site_task32_20261015/`：单页 `index.html` + `media/`，全部相对路径，可直接放到 GitHub Pages 任意子目录。内容为 G15000events-hold100（run d3adef0d）与 ACT（run f4af9e21）各 10 条四路录像、两张最后一帧汇总图和两组官网汇总指标。
- 录像由 official_results/videos 原片转码：上排两路按官网 display_rotation_degrees 逐路旋转 180°，1280×960 → 960×720，H.264 CRF 28，10 fps、210.1 s 不变，去音轨，faststart；20 条共约 58 MB。汇总图按同一朝向从每条最后一帧重做（原 final_all.png 上排两路左右互换），页面上标注 #01–#10。
- 本地 HTTP 预览验证：20 个视频可播放和拖动、默认 4× 速度、375 px 宽无横向滚动。页面不含端点地址、账号或 attempt_id。
- 已发布：用户授权后放入 lauyihong.github.io 仓库 public/g2a-challenge/（提交 877ac91，用户在终端完成 GitHub 浏览器登录后推送）。线上 https://lauyihong.github.io/g2a-challenge/ 返回 200，20 个视频可播放、可拖到结尾，两张汇总图加载正常，主页仍为 200。

## 2026-10-15：E2（G42 续训 + 放置阶段加权 W=3）已在 GPU7 启动

1. **对照设置**：E1 = tower-e1-g42cont（GPU6，comparison_pi05_v3.py，从 G42 第 15000 步参数续训 7500 步，峰值学习率 5e-6，warmup 100，seed 42，batch 8，events，best_and_final，每 500 步验证）。E2 与 E1 完全相同，只多 `--place-weight 3`（默认 `--place-phases place,release`）。
   - 18:54:57 UTC 启动 systemd 单元 tower-e2-g42place，run 为 comparison/runs/pi05v4_G_events_place3_s42_cont7500_lr5e6_20261015，日志在 evaluation/pi05_v4_20261015/logs/ 下同名 .log。
   - 启动包装用 evaluation/pi05_v4_20261015/run_place.sh，没有用 run_train3.sh。环境变量与 run_train3.sh 相同，只多了 TMPDIR（指向 /nvme4，根分区只剩 30 GB），并且只允许 GPU7；日志也写到 v4 目录。
   - 截止时间 2026-10-16T02:00:00+00:00，比启动时间晚 7 小时，按 E1 的速度不会触发提前停止。E1 用的是 23:30，只要不触发，截止时间不影响训练。
   - 两边 config.json 对比：native_config 除名字外完全相同，seed/batch/steps/lr/warmup/eval_every/ema/state_mode/phase_input/checkpoints/transition_weight/init_params 全部一致。不同的只有 place_* 字段、sampling（choice）、截止时间、代码哈希，以及 transition_sampling_probability（0.1198 → 0.1830，原因见第 3 条）。
2. **启动前复核（全部通过）**：
   - 文件：comparison_pi05_v4_place.py 4142b5cc…，run_place.sh 71dd18bd…，check_place_v4.py 7180a55e…，preflight_place_v4.py d951dda2…。本地镜像 pi05_v4_20261015/ 与服务器 sha256 一致，全部 LF。
   - CPU 等价检查（第二次，18:51 UTC，纯 CPU）：W=1 时抽到的窗口和每个 batch 的哈希与 v3 逐一相同（抽样 6cdc2043…，batch 链 3829c53a…），--transition-weight 2 时也相同（079e51c1… / 93356e04…），与第一次一致。W=3 抽 12000 个窗口，放置窗口占 34.38%，理论值 34.80%（z = −0.98）。
   - GPU7 预检（第二次，3 步，run pi05v4_preflight_place_r2_20261015）：用 V3Predictor 读回存档后，验证指标与训练内计算的差为 0，放置验证窗口 21/21。预检 run 已删除。
   - 结果在服务器 evaluation/pi05_v4_20261015/{place_check.json, preflight_place.json, logs/*_r2.log}。第一次的结果另存为 *_r1.json。本地镜像在 pi05_v4_20261015/results/*_r2.*，E2 的 config.json 在 e2_pi05v4_G_events_place3_config.json。
3. **E2 实际改变的采样分布（审查意见，解读时必须带上）**：W=3 改变的不只是"放置阶段的权重"。
   - 放置窗口：15.1% → 34.8%（训练窗口共 22973 个，其中放置窗口 3470 个）。
   - 夹爪开合窗口：12.0% → 18.3%。2753 个开合窗口中有 1360 个同时是放置窗口（release 阶段就是张开夹爪）。
   - 非放置窗口：84.9% → 65.2%；起始帧在 approach 的窗口：25.4% → 19.5%，抓取前段的更新约少 23%。
   - 3470 个放置窗口中有 1200 个（34.6%）的观测帧还在 transport，只是 16 帧目标的尾部进入了 place。
   - 因此，E2 相对 E1 的差异（变好或变差）不能单独归因于"放置几何"，也可能来自释放、夹爪开合，或抓取段样本变少。若之后要单独看放置动作的作用，可另跑只用 `--place-phases place` 的变体（本次未做）。
4. **启动证据**：MODEL_READY 10.8 s；第 1 步 loss 0.000197（与预检逐位相同）；第 50 步 75.3 s，约 1.20 s/步；GPU7 显存 88,057 MiB，利用率 100%。E1 速度不受影响（4750→5000 步约 1.195 s/步）。按 E1 实测含验证约 1.23 s/步，E2 预计约 21:30 UTC 完成，E1 预计约 19:50 UTC 完成。
5. **后续评测注意**：
   - E2 改变了训练分布，而 best 是在均匀抽取的验证窗口上选的，可能停在离 G42 很近的步数。Isaac 复刻环境里 E1、E2 都要同时测 best 和 final，与原版 G42 逐条配对，分 5 mm 和 10 mm 两种口径。
   - E1 与 E2 只差一个种子下的数据顺序，单次差值要结合已知的种子间波动来解读。
   - 以上只是训练已启动，不是评测成绩。

## 2026-10-15 晚：E1 完成并开始复刻配对评测；E3（Spatial Forcing）改在 GPU1 启动

1. **E3 改到 GPU1**（用户决定：与 ACT 端点共用 GPU1；同意下载 VGGT-1B，5.03 GB，CC BY-NC 4.0，经服务器代理）。
   - 新建 evaluation/pi05_v4_20261015/run_e3_chain_gpu1.sh，由 make_e3_gpu1.py 从 run_e3_chain.sh 生成，原文件不改。与原版只差两处：
     - `GPU=1`。空闲检查只容许 tower-task32-act 的主进程留在卡上，其他计算进程必须为 0，总显存 < 3 GiB。
     - 不再等 E1 结束：训练器启动时只读 E1 的 config.json 和第 1 步 progress，验证时再读 E1 的 metrics.jsonl。
   - 启动前 CPU 单元测试 31/31 通过。
   - 19:17 UTC 启动 systemd 单元 tower-e3-sf-chain，参数 `--fetch`：
     - 19:20:44 权重下载完成，SHA256 校验通过；
     - 19:21:14 CPU 冒烟测试通过，确定性检查的最大差值为 0；
     - 19:21:15 在 GPU1 上提取特征：27,687 帧，约 81 GiB，约 7 帧/秒，预计 20:27 UTC 完成；
     - 之后自动进行 3 步预检，然后正式训练（E1 设置 + SF，α=0.1，第 12 层），截止 10-16 08:00 UTC。
2. **E1 完成**：tower-e1-g42cont 于 19:48 UTC 结束。7500 步，没有提前停止，best = final = 第 7500 步，用时 9215 s。
   - 离线验证与原版 G42 第 15000 步对比，验证窗口相同：

     | 指标 | E1 | 原版 G42 |
     |---|---|---|
     | 归一化 MSE | 0.000859 | 0.001076 |
     | 关节 RMSE（rad） | 0.01046 | 0.01218 |
     | 首步动作 RMSE（rad） | 0.00570 | 0.00754 |
     | 夹爪 MAE | 0.000144 | 0.000158 |

   - 学习率重新升温后，第 500–2000 步验证误差先升到 0.0019，之后退火下降。
   - 离线指标不是闭环成绩。
3. **E1 复刻评测已启动**（只读使用冻结的 v006 配置，不改任何仿真参数）：
   - 策略服务：evaluation/pi05_v4_20261015/serve/。
     - serve_v3.py 与 deployment/task32_v3_20261014/serve_v3.py 逐字节相同，复制过来是为了让 manifest 和 obslog 写在评测目录里。
     - 启动脚本 run_serve_eval.sh。只监听本机，不经过网关或公网。
     - GPU6 上两个单元，显存比例各 0.42：

       | 单元 | 端口 | policy_id | artifact_identity |
       |---|---|---|---|
       | tower-eval-e1-raw | 9231 | eval-pi05-E1-G42cont7500-final | sha256:1bb79bb8… |
       | tower-eval-e1-hold | 9232 | eval-pi05-E1-G42cont7500-final-hold100 | sha256:85475692… |

   - 隧道：新单元 tower-eval-replica-tunnel-e1（run_replica_tunnel_eval.sh），映射 18790→9231、18791→9232。原有的 tower-replica-tunnel（18787–18789）不动。
   - 租用服务器上的批次：
     - 用 batch_task3.py，子进程设置与 task3_matrix 逐项相同（PathTracing spp16、同步采集、210 s、不录像），只有标签、端口、policy_id 不同。
     - 场景列表 task3_g42pairs22.json：原版 G42 在矩阵中跑满 210 s 的 22 个场景×种子组合。
     - 标签 e1_v006_raw 在 GPU0，e1_v006_hold100 在 GPU1，每批 1 个 worker，单条超时 1200 s。20:04 UTC 开始，预计 21:35 UTC 前后结束。
   - 配对比较脚本 /root/autodl-tmp/tower_sim/eval_e123/compare_pairs.py（只读，计算精确 McNemar）。
     - 用现有矩阵自检：G42+hold 对 G42 共 21 对，5/10/15 mm 下为 3/13/15 对 0/1/2，p = 0.25 / 0.0005 / 0.0002，与此前统计一致。
     - E1 原版与 G42 原版比较，共 22 对；E1+hold 与 G42+hold 比较，共 21 对。
4. **E2**：GPU7，19:20 UTC 到 1100/7500 步，预计 21:35 UTC 结束。之后按同样方式评测 best 和 final。

## 2026-10-15：Isaac 复刻 v007（按官方 HDF5 配置照抄，Isaac Sim 5.1.0）——回放验收完成，渲染验收未通过、待决定

详细过程见 isaac_sim_v007_20261015/PROJECT_LOG.md；服务器目录 /root/autodl-tmp/tower_sim/v007；冻结配置 configs/v007_frozen.json（sha256 d290e1c4…）。

1. **环境**：Isaac Sim 5.1.0 新装在 /root/autodl-tmp/envs/isaacsim51，torch 换成 2.7.0+cu128 以支持 Blackwell。apt 新增 libglu1-mesa、libxt6。6.2 环境与 v005/v006 均未改动。
2. **照抄的内容**：
   - 官方 stage（aliyun-rtx-training.usdz，sha 与官方一致）。
   - 关节 kp/kd/armature/摩擦/力上限/速度上限，按官方读回值写入，读回误差为 0。
   - 5/10 ms 延迟（采样方式按预先登记的规则在训练示范上选为 zoh_step_start）。
   - 120 Hz 物理、30 Hz 零阶保持；GPU 物理，每卡 4 个环境；物理结果写回 USD；官方 RTX 设置。
3. **修掉的复刻 bug**：
   - 引用 stage 时，手指的高摩擦材质绑定被丢掉，导致木块在夹爪中下滑约 8 mm。
   - 木块刚体带 1000 倍缩放，渲染时位姿与物理不一致。
   - Isaac Sim 默认走 Fabric 通道，绕过了 USD 写回。
   - 运动学底座不写回 USD。
   - 5.1 的 Replicator 同步截图会卡死。
4. **验证集 7 条回放**（不是策略成绩）：
   - 手臂 RMSE 0.000088 rad（v005 为 0.00168）。
   - 夹爪出力与官方一致（−2.39 N 对 −2.38 N）。
   - 木块全程 ≤ 2 mm：6/7；终态与官方记录相差 ≤ 1.5 mm：11/14 块。
   - 自写 5 mm 判定 5/7，未达到预登记的 7/7。官方自己的终态按同一判定为 3.1–4.8 mm。
   - 渲染与物理解耦，逐位一致。
5. **渲染**：几何与官方画面一致，但 SSIM 只有 0.12–0.83。原因有两个：
   - 容器缺 NGX，DLAA 不可用（6.2 同样如此）。
   - 官方运行时额外加了一盏环境光，没有记录。
   这两项待用户决定。
6. 另一会话的 E1 评测在同一服务器运行，v007 渲染测试一律 nice 19、限制 CPU 核数，E1 每条耗时未受影响。

### 2026-10-15 22:30 UTC：v007 补 NGX、环境光与渲染验收（用户批准）
1. NGX：从 download.nvidia.com 下载 580.82.09 驱动包（sha256 3eecf832…，与 NVIDIA 公布的一致），只抽出 `libnvidia-ngx.so.580.82.09` 装入系统库目录，驱动本身未动。DLAA 生效。
   - 截图改为：先清掉 DLAA 历史，再渲染 64 帧收敛。原因是截图时仿真暂停，DLAA 会沿用旧画面。
2. 环境光（非官方，只用训练集）：从常见默认值中按预先登记的规则选定白色 DomeLight 强度 500。8 条训练首帧平均 SSIM 0.957；不加环境光时为 0.831。
3. 验证集 7 条渲染验收（`results/val_render4`）：
   - 左后、右前、左腕三路在 0/15/30/45 秒的 SSIM 为 0.94–0.97。
   - 后腕首帧 0.964；搬运中 0.78–0.89，原因是近距离下木块在手中有几毫米的位姿差。
   - 渲染不影响物理（逐位一致）。
4. 冻结配置 configs/v007_frozen.json（sha256 380c55ac…）。详细记录见 isaac_sim_v007_20261015/PROJECT_LOG.md。本次未读测试集、未跑策略、未提交 git。

## 2026-10-15 深夜：E1 复刻配对结果；E2、E3 训练完成，复刻评测排队中

1. **E1 复刻 v006 配对结果**（22:46 UTC 完成）。
   - 两批各 22 条，全部跑满 210 s。第一遍有 3+2 条超时，都用同一标签补跑完成。
   - 结果文件：本地 pi05_v4_20261015/results/replica_v006/，租用服务器 /root/autodl-tmp/tower_sim/eval_e123/。

     | 对比 | 对数 | 5 mm | 10 mm | 15 mm | 两块中较大 xy 误差的中位数 | E1 误差更小的对数 |
     |---|---|---|---|---|---|---|
     | E1 原版 对 G42 原版 | 22 | 0 对 0 | 0 对 1 | 4 对 2（p=0.69） | 34.2 对 39.2 mm | 11/22 |
     | E1+hold100 对 G42+hold100 | 21 | 8 对 3（p=0.23） | 17 对 13（p=0.34） | 20 对 15（p=0.13） | 5.8 对 9.1 mm | 15/21 |

   - 21 对是因为 000040_s44 只有 E1 跑满，G42+hold 没有。p 值为精确 McNemar。
   - 结论：不加 hold 时续训没有改善；加 hold 时放置更准，方向一致但不显著。只是本地复刻结果，不是官方成绩。
2. **复刻评测超时的现象**：每批的第一条，以及之后零星几条，从开始就很慢（约 1150 s 墙钟只跑到仿真 50–145 s），最后被 1200 s 超时终止；补跑后正常。正常一条约 4–4.5 分钟。此前矩阵中的 17 条超时很可能也是这种情况。
3. **我方失误**：我监视用的远程等待循环在监视到期后没有退出，其命令行里带有队列脚本要等的进程名，使队列误以为 E1 仍在运行，耽误约 25 分钟。已清理，规则记入备忘：远程循环必须设上限；pgrep 用 `[b]atch_task3` 写法。
4. **E2 完成**：21:28 UTC，7500 步，best = final = 第 7500 步。
   - 离线：归一化 MSE 0.000820，关节 RMSE 0.01031，首步 RMSE 0.00551，夹爪 MAE 0.000130，放置窗口 MSE 0.00103。
   - 评测服务：tower-eval-e2-raw 端口 9233（sha256:4e5e2974…），tower-eval-e2-hold 端口 9234（sha256:a75e6ce6…），都在 GPU7。
   - 隧道 tower-eval-replica-tunnel-e2：18792/18793。复刻批次 e2_v006_raw、e2_v006_hold100 于 22:46 UTC 开始。
5. **E3 完成**：23:16 UTC，7500 步，best = final = 第 7500 步，用时 9787 s。
   - 离线：归一化 MSE 0.000883，关节 RMSE 0.01075，首步 RMSE 0.00575，夹爪 MAE 0.000129。
   - 对齐：预对齐 1000 步（只训投影头）后，验证对齐余弦已有 0.935；正式训练结束为 0.966。π0.5 第 12 层的视觉特征本来就和 VGGT 特征高度线性相关，SF 能改变的部分有限。
   - E1 评测服务（tower-eval-e1-raw / tower-eval-e1-hold）及其隧道已停。GPU6 上起了 E3 服务：tower-eval-e3-raw 端口 9235（sha256:d8e78c5d…），tower-eval-e3-hold 端口 9236（sha256:05d20c6d…）。
   - 隧道 tower-eval-replica-tunnel-e3：18794/18795。
   - 租用服务器上的 queue_e3.sh 会在 E2 队列退出后自动跑 E3 两批，并补跑超时的条目。

## 2026-10-16 凌晨：E2 复刻结果；官网 Task1–3 静态相机朝向问题；E2+hold 正式部署（原版与朝向修正版）

1. **E2 复刻 v006 配对结果**：00:41 UTC 完成，两批各 22 条全部跑满 210 s。

   | 对比 | 对数 | 5 mm | 10 mm | 15 mm | 两块中较大 xy 误差的中位数 |
   |---|---|---|---|---|---|
   | E2+hold100 对 G42+hold100 | 21 | 17 对 3（p=0.0005） | 20 对 13（p=0.04） | 21 对 15（p=0.03） | 3.6 对 9.1 mm（20/21 对 E2 更小） |
   | E2+hold100 对 E1+hold100 | 22 | 18 对 9（p=0.012） | 21 对 18 | 22 对 21 | 3.6 对 5.8 mm |
   | E2 原版 对 G42 原版 | 22 | 1 对 0 | 2 对 1 | 3 对 2 | 23.7 对 39.2 mm |

   - E2+hold100 单独看：5 mm 18/22，10 mm 21/22。
   - 结果文件：pi05_v4_20261015/results/replica_v006/。只是本地复刻结果，不是官方成绩。
2. **用户决定部署并要求测试**（"部署 需要测试"）。
   - 新部署目录 deployment/task32_v4_20261016/，本地副本在 deployment_v4_20261016/。
   - serve_v3.py 和 episode_check.py 与 v3 逐字节相同。
   - **tower-task32-v4-e2h**：GPU7，9210，task32-pi05-E2place3-hold100-v1。identity 为 sha256:a75e6ce6…，与复刻环境评测过的 eval 服务相同。协议自检和双连接状态自检均通过。
   - 第一轮只读多代理审查（3 个审查方向，可疑项交给反驳者复核）：没有 blocker。审查中发现 tower-v007-act-tunnel 占用了复刻服务器上的 18796，属于另一个会话，我方改用 18797。
3. **重大发现：官网 Task1–3 发给模型的静态相机图像，比训练数据旋转了 180°**。另一个会话先发现，我方独立核实。
   - 训练 HDF5 的根属性：
     - schema_version=jenga_nero_hdf5_v8_camera_orientation，image_source=isaac_rgb_role_oriented；
     - camera_transforms：left_back、right_front 为 rotate_180，两个腕部相机为 identity；
     - 55 条示范全部一样。
   - 官方文档：results.md 写明“原始视频文件和模型输入图像保留原始字节”；observations.md 只保证 Task4/5 与数据集方向一致，并要求选手在适配器里自行做变换。
   - 实测：官网录像（d3adef0d repeat01/02）第一帧与训练帧做相关。left_back 原样为 0.06/0.06，转 180° 后为 0.996/0.997；两个腕部相机原样为 0.999/0.998。
   - 影响：此前所有官网评测（A15000、G15000-hold100、ACT、Y）看到的 left_back 都是倒的；复刻环境 v005/v006 按数据集方向喂图，所以从来没暴露这个问题。
4. **朝向修正版**：deployment/task32_v4_20261016/serve_v4.py（CamFixCandidate）。
   - 做法：按训练数据的 camera_transforms，把官网送来的图像转回训练方向，再交给原有的图像路径；其余部分与 serve_v3 相同。
   - 启动时核对训练 HDF5 中的 transforms。transforms 和 serve_v4.py 都计入 identity，plugin 为 task32-pi05-v4-events-camfix / 1-hold100。
   - **tower-task32-v4-e2hc**：GPU7，9211，task32-pi05-E2place3-hold100-camfix-v1，identity 为 sha256:9c7a086b…，Restart=on-failure。
   - 测试：
     - 等价性测试 test_camfix_equivalence.py（8 步，示范图像作输入）：v4 吃官网方向、v3 吃训练方向，动作逐位相同，最大差 0.0。方向错时，每个 chunk 的关节偏差最大 0.0047 rad，平均 0.0005 rad。
     - 协议自检、双连接状态自检均通过。
   - 仅测试用的旋转代理 evaluation/pi05_v4_20261015/serve/rot_proxy.py（9212→9211）：把训练方向的客户端伪装成官网方向。经代理的动作与 v3 直连逐位相同。
   - 复刻服务器 18797 经 tower-eval-replica-tunnel-e2h 接到 9212。E3 跑完后，queue_prod_check.sh 用这条链路跑 2 条闭环（000021_s0、000044_s42）。**官网评测开始前必须停掉这条隧道和代理。**
5. **上线脚本** enable_public_route_v4.py：由用户运行。
   - 默认 pi05-e2hc，必须带 --confirm-no-pending-evaluations，另有 --rollback 模式。
   - 运行前检查：pinned identity、模型端口无其他客户端、隧道 active 且主机一致、网关两次采样都空闲且 gateway.log 已有 120 s 没有写入、每个后端的基线问候。
   - 写文件：原子替换；新路由经网关验证后才写私有文件；连接单按 URL 去重；回滚时复用原 path。
   - 退出码：0 完成，1 未改动，3 已重启但检查失败，4 重启失败。
   - 经两轮沙盒审查：第一轮发现的 major 都在重跑和回滚路径上，首次运行路径正确、无泄密，已全部修复；第二轮进行中。
6. **E3 阶段结果**（02:00 UTC，13 对）：E3+hold100 在 5 mm 下与 E1+hold100 持平（6 对 5），比 E2+hold100 差（6 对 12，p=0.03）。Spatial Forcing 没有带来额外收益。

## 2026-10-16 凌晨（续）：E3 复刻结果；camfix 产线闭环通过；上线脚本四轮沙盒审查通过

1. **E3 复刻 v006**：03:04 UTC 完成，两批各 22 条全部跑满。

   | 对比 | 对数 | 5 mm | 10 mm | 中位数 |
   |---|---|---|---|---|
   | E3+hold100 对 G42+hold100 | 21 | 10 对 3（p=0.04） | 21 对 13（p=0.008） | 5.0 对 9.1 mm |
   | E3+hold100 对 E1+hold100 | 22 | 10 对 9（p=1.0） | 22 对 18 | 5.5 对 5.8 mm |
   | E3+hold100 对 E2+hold100 | 22 | 10 对 18（p=0.008） | 22 对 21 | 5.5 对 3.6 mm |
   | E3 原版 对 G42 原版 | 22 | 2 对 0 | 4 对 1 | 48.4 对 39.2 mm |

   结论：Spatial Forcing 在 E1 基础上没有额外收益。三个实验中 E2（放置阶段加权）最好。
2. **camfix 产线闭环**，标签 e2hc_prod_check_v006。
   - 链路：复刻服务器 18797 → Aliyun rot_proxy 9212（静态相机转 180°，模拟官网）→ 9211。
   - 2/2 跑满 210 s，在 5 mm 内成功：000021_s0 为 4.6/4.7 mm，000044_s42 为 1.1/2.6 mm。同组合的 E2+hold100 评测结果是 3.6/3.3 mm 和 3.1/2.7 mm。
   - 首次请求的动作：一条完全相同；另一条差 0.0015。这是复刻渲染的非确定性，策略本身的逐位等价已经离线证明过。
3. **清理**：tower-eval-replica-tunnel-e2h、tower-eval-rotproxy-e2hc、tower-eval-replica-tunnel-e3、tower-eval-e3-raw/hold 已停。9210/9211/9212 上没有已建立的连接。复刻服务器已交给 v007 会话，对方 03:29 UTC 开跑，预计 06:30 结束；运行期间不在该机器上开 Isaac 进程。
4. **上线脚本** deployment/task32_v4_20261016/enable_public_route_v4.py，sha256 cb22dacb…，本地副本相同。共四轮审查：
   - 第一轮：发现的 major 都在重跑和回滚路径上。
   - 第二轮：16/16 通过，另有 edge 问题。
   - 第三轮：70 个场景中核心全部通过，8 个 edge 失败。
   - 第四轮：105/105 通过，泄漏扫描 0 命中，只剩 info 级备注。
   - 每轮都在沙盒中用只做环境重定向的副本运行：mock 网关、mock 后端，stub 掉 systemctl 和 ss。审查从未连接真实 9107，也未改动任何真实单元。
   - 运行时会在 private/ 下留下一个空锁文件 .enable_public_route_v4.lock，这是预期行为。

### 2026-10-16 05:00 UTC：v007 闭环对照官网（G15000events-hold100、ACT）
- 7 条验证标称场景、种子 0、210 秒，本地复刻，不是官方成绩。详见 isaac_sim_v007_20261015/PROJECT_LOG.md。
- 官方朝向下：
  - G：GSR 1.00、PSR 0.00（10 mm 下 0.50）、LHPR 0.50，7/7 在约 60 s 后静止。官网为 1.00 / 0.10 / 0.55，10/10 在 57–76 s 后静止。
  - ACT：GSR 0.79、PSR 0、LHPR 0.39，一直在动。官网为 0.65 / 0.05 / 0.35，一直在动。
  - 两个模型的结果模式都与官网一致。
- 相机朝向（官网静态相机相对训练数据倒置，已与 G2A 主会话交叉证实）：对 G 几乎没有影响；ACT 换成数据集朝向后变差，原因待查。
- 新建 Aliyun 单元 tower-v007-act-tunnel（18796→9106，transient），目前仍在运行。

### 2026-10-16 07:30 UTC：v007 作为本地评测环境——候选对比与录像
- 用户决定把 v007 作为本地评测环境。G2A 主会话为各候选在 AutoDL 上起了评测专用端点，没有连 9211。两边协调机时，全机最多 2 个 Isaac 进程。
- 7 条验证场景、官方朝向下的 5 mm / 10 mm 放置率：

  | 候选 | 5 mm | 10 mm |
  |---|---|---|
  | E1+hold camfix | 0.50 | 1.00 |
  | E2+hold camfix | 0.29 | 1.00 |
  | E3+hold camfix | 0.29 | 0.86 |
  | E2+hold 原样 | 0.14 | 0.93 |
  | G42+hold | 0.00 | 0.50 |
  | A15000 原样 | 0.00 | 0.29 |
  | A15000 camfix | 0.00 | 0.36 |

  每组只有 14 次放置，差距尚不显著。
- A15000 原样 + 官方朝向的松手时刻、闭爪次数和持续运动，与官网网关日志逐项吻合。v007 至此已对官网上的三个模型（G42+hold、ACT、A）完成了行为校准。
- 新增录像功能：每条 episode 一个 mp4，左侧观察视角，右侧四路相机。录像不改变模型输入；不过 RTX 渲染噪声本来就使闭环在运行间不可逐位复现。
- 详见 isaac_sim_v007_20261015/PROJECT_LOG.md；结果在 v007/results，录像在 isaac_sim_v007_20261015/videos/。

## 2026-10-16 上午：v007 复刻评测（与另一会话合作），用户选定 v007 作本地评测环境

1. v007（Isaac 5.1，AutoDL；由另一会话“Isaac环境配置与RL训练”负责）按官方原始朝向喂图，7 条验证标称场景、种子 0、210 s。
   - 我方在 Aliyun GPU6 上起仅用于评测的端点：serve_v4 camfix，或 rot_proxy 加原样服务。经反向隧道接到 AutoDL 的 18798–18803。每个端点都核对过握手。A15000 经代理的等价性测试：动作逐位相同；朝向错一次，每个 chunk 的偏差为 0.0147 rad（E2 为 0.0047）。
2. 结果。PSR 一栏依次为 5 mm / 10 mm / 15 mm；所有组 GSR 都是 1.00，ODR 都是 0：

   | 模型 | PSR | LHPR | 末段状态 |
   |---|---|---|---|
   | E1+hold camfix | 0.50 / 1.00 / 1.00 | 0.75 | 约 61.5 s 后静止 |
   | E2+hold camfix | 0.29 / 1.00 / 1.00 | 0.64 | — |
   | E3+hold camfix | 0.29 / 0.86 / 0.86 | 0.64 | — |
   | E2+hold 原样 | 0.14 / 0.93 / 1.00 | 0.57 | — |
   | E2+hold 原样，数据集朝向（桥接组） | 5/14、14/14 | 0.68 | — |
   | G42+hold 原样 | 0.00 / 0.50 / 0.64 | 0.50 | 约 60 s 后静止 |
   | A15000 原样 | 0.00 / 0.29 / 0.79 | 0.50 | 持续运动 |
   | A15000 camfix | 0.00 / 0.36 / 0.93 | 0.50 | 持续运动 |

   - 每组只有 14 次放置，渲染噪声约 0.01，组间差距都不显著。
   - G42+hold 两种朝向结果几乎一样，说明它放不准的主因不在相机朝向。
3. 校准：A15000 原样加官方朝向，与官网网关日志（12 条）逐项吻合。
   - 吻合项：松手时刻约 24、48–49、100–103、141–146 s；第 2 次松手后闭爪 5 次；首次空夹约 72 s；末 60 s 后臂活动 1.4–1.6 rad，官网为 1.38–1.78 rad。
   - 唯一不符：末帧后爪开度。
   - G42+hold、ACT 的模式也与官网一致。用户据此选定 v007 作本地评测环境。
4. v006 与 v007 的分歧：v006 中 E2 在 5 mm 下明显优于 E1（18 对 9/22，p=0.012），v007 上没有这一优势（E1 7/14，E2 4/14）。两者 10 mm 都是 14/14，都远好于 G42+hold。
5. 收尾：评测端点、代理和隧道全部停掉，GPU6 已空。官网 A 的逐条成绩仍需用户用 tower_submit 拉取。E2+hold camfix 产线（9211）仍在等用户执行上线脚本。

## 2026-10-16 上午（续）：用户决定 E1 与 E2 都送官网；E1 camfix 正式部署

1. 用户选择"E2 和 E1 都送"。
2. 新单元 **tower-task32-v4-e1hc**：GPU6，9213，task32-pi05-E1cont7500-hold100-camfix-v1，serve_v4.py。
   - 模型：run pi05v3_G_events_s42_cont7500_lr5e6_20261015 final（第 7500 步），hold100。
   - identity sha256:5dbc0a9e…，Restart=on-failure。
   - 测试全部通过：协议自检、双连接状态自检、等价性测试。
   - 等价性测试的对照是临时起的原样服务（identity sha256:85475692…，即 v006 复刻中评测过的 E1+hold100 服务），测完已停。结果：v4 吃官方朝向与 v3 吃数据集朝向，动作差 0.0；朝向错时最大差 0.0056 rad。
   - 与 v007 评测用的 e1hc 服务相比，manifest 只有 serve_v4.py 的路径不同（内容哈希相同），其余条目逐一相同。所以 v007 的 E1 结果直接代表该产线。
3. 上线脚本 enable_public_route_v4.py：sha256 ca393125…，增加 pi05-e1hc 选项和按模型区分的说明文字。
   - 第 5 轮沙盒全部通过，包括 r4 核心 39/39、e1hc 11/11，以及真实顺序 5/5：先 e2hc，立刻 e1hc 被 120 s 规则拒绝，122 s 后 e1hc 成功（只重启 1 次、e2hc 不受影响、两个 URL 各一次），之后回滚 e1hc 只删掉它自己。
   - 泄漏扫描 0 命中。
4. 待用户执行：先在官网确认没有排队、运行中或待 Retry 的评测，再依次运行上线脚本两次（e2hc，然后在第一次运行结束 2 分钟以上之后运行 e1hc）。之后由我做公网自检，用户在官网分别保存两个模型、执行 Check、排队。

## 2026-10-16 补记：Task1–3 多任务训练已于 10-15 完成（此前漏记）；项目总结文档

1. **多任务训练**（tower-mt-train，GPU7，run comparison_mt/runs/pi05mt_t123_s42_20261015）：10-15 04:52 UTC 启动，15:05 UTC 正常完成，没有提前停止。
   - 30000/30000 步，用时 36721 s，best = final = 第 30000 步。
   - 最后一次验证共 168 个窗口：6 任务平均归一化 MSE 0.00244，平均关节 RMSE 0.01344 rad，夹爪 MAE 0.27 mm。
   - 各任务的归一化 MSE：

     | 任务 | 归一化 MSE |
     |---|---|
     | task1-2 | 0.00119 |
     | task1-3 | 0.00279 |
     | task2-2 | 0.00617 |
     | task2-3 | 0.00124 |
     | task3-2 | 0.00094 |
     | task3-3 | 0.00229 |

   - 尚无服务适配器，也没有闭环评测。这只是离线指标。
   - 之后 E2 能从 18:54 UTC 起独占 GPU7，也是因为这次训练已经结束。
2. **项目总结**：PROJECT_SUMMARY_20261016.md，中文，约 590 行，存于仓库根目录。
   - 写作流程：5 个读取代理分头整理，汇总后写成终稿，再由 2 个独立核对代理检查。
   - 核对共查 432 条陈述，发现 18 处问题，已全部改正。另补了上面这条多任务完成信息。
   - 文中不含任何端点地址或密钥。

## 2026-10-17：用户批准训练期例外条款（随机化场景、读取仿真状态）

1. 背景：用户计划在 v007 上做 RL 训练，提升各场景泛化。先做了只读调研，没有运行训练，也没有连服务器。
   - 全参数在线 RL（πRL、ReinFlow 等 PPO/GRPO 方法）本期不可行：v007 闭环一条 210 s 约 4 分钟，全机最多 2 个 Isaac 进程，一天最多约 700 条；模型与仿真分在两台服务器。
   - 可行方向按成本从低到高：拒绝采样微调、DSRL（噪声空间 SAC）、残差 RL 加蒸馏（ResFiT / PLD / ResiP）。光照泛化仍靠增强和数据。
   - 前置诊断：E1 在官方随机化类别上的表现还没测过（示范初始布局只在约 6 mm 内变化，官方平移可达 15 mm / 10°）。
2. 规则核查：现行官网文档 13 页没有训练数据或仿真用法的条款。唯一的成文规则在官方仓库 README.md:123-131（快照 711dac86）：策略只能用提供的观测，人工干预、用脚本读仿真器状态、按测试布局硬编码都会取消成绩；排名靠前的队伍要交方法说明（含训练数据），并提供推理代码或镜像。
3. 用户批准例外条款，已写入 AGENTS.md 新增一节“例外：训练期随机化场景与读取仿真状态”。要点：
   - 训练期可按官方公布范围随机化场景参数，v007 冻结配置不改；训练集与开发评测集分种子段生成、开训前冻结并记 sha256。
   - 训练期可读物体位姿，只用于奖励、判定、critic 和教师标签；交付的 policy 只读官方观测，交付前做输入审计。
   - 禁止用官网录像、日志或结果反推官方评测场景，禁止按官网逐条成绩收窄范围。
   - 训练期使用的自建仿真数据和特权状态，都在方法说明中申报。
4. 给组委会的问询由用户本人发送，尚无答复。
5. 尚未开始：OOD 场景清单生成、E1 分类诊断、吞吐测量都还没有做。

## 2026-10-17：E2、E1 camfix 公网路由上线并通过自检

1. 用户本人依次运行了 enable_public_route_v4.py：pi05-e2hc（00:57 CST）和 pi05-e1hc（01:00 CST，即 10-17 17:00 UTC）。
   - 网关 routes.json 现有 6 条路由：pi05、act、pi05-a15k、pi05-g42h、pi05-e2hc（→9211）、pi05-e1hc（→9213）。原有 4 条未变。
   - 网关最后一次重启在 17:00:49 UTC，NRestarts=0。隧道自 10-13 起一直运行，NRestarts=0，所以域名和所有旧 URL 都不变。
   - 脚本经网关对 6 条路由逐一做了握手检查，gateway.log 中都有记录。备份文件 routes.before_v4_20261016.json 仍是 10-15 的版本。
2. 本机连接单 submission/TASK32_MODELS_PRIVATE.txt（gitignore）追加了两条 URL，未打印。按哈希比对，与服务器 private 配置中的 URL 一致。
3. 服务器公网自检：deployment/task32_20261012/public_probe_v4_pi05-e2hc_20261017.json、public_probe_v4_pi05-e1hc_20261017.json，两份输出都不含 URL。两个端点均 passed：

   | 端点 | metadata | RTT | 其余检查 |
   |---|---|---|---|
   | e2hc | 2.5 s | 4.6/3.0 s | 16×16，重复 reset 一致，identity 匹配，错误路径被拒 |
   | e1hc | 2.4 s | 3.9/1.3 s | 同上 |

4. 本机握手（tools/check_task32_endpoint.ps1）：两个 URL 都在 0.6–0.7 s 内收到 greeting，模型名正确，错误路径返回 404。
5. 下一步由用户完成：在官网分别保存两个模型，只选 Task3-2、10 Hz，Check 后排队。从排队到评测（含 Retry）全部结束前，不动网关、隧道、GPU6、GPU7，也不做探测。

## 2026-10-17 18:28 UTC：E4（放置段损失加权）与 E2b（只对 place 段采样加权）启动

1. **目的**（用户选定：放置精度，2 个变体做消融）：v007 上 E1/E2 的 10 mm 已基本解决，差距在 5 mm。E2 的采样加权混杂了 approach 样本减少、夹爪开合窗口放大，且 34.6% 的放置窗口观测帧还在 transport（见 10-15 E2 条第 3 点）。本轮分开检验两种做法。E1 作对照，不重训。示范末尾（第二次松手后的 retreat/settle/park）不加权，完成后停住仍由 done_hold=100 负责。
2. **E4**：新训练器 comparison_pi05_v5_placeloss.py（本地 pi05_v5_20261017/，sha256 63bc8560…）。
   - 抽样与 E1 完全相同（均匀）。只改损失：目标步 i+t 的官方 sim/task_phase ∈ {place, release} 时权重 W=3，否则 1；step loss = mean(w · chunked_loss) / c，c = 1.1976 是一个 (窗口, 步) 的期望权重，使期望损失尺度与 E1 相同。
   - place/release 目标步占全部 (窗口, 步) 的 9.88%，加权后占损失权重的 24.75%；含加权步的窗口 3470 个，与 E2 的放置窗口集合相同。
   - weighted_train_step 逐行照抄 openpi scripts/train.py 的 train_step，只把 jnp.mean 换成加权均值，另返回未加权均值作对照。phase 只进损失权重，不进模型输入，服务端不变。
   - run：comparison/runs/pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017，systemd 单元 tower-e4-g42placeloss，GPU2。
3. **E2b**：E2 的训练器原样（comparison_pi05_v4_place.py 4142b5cc…），只把 `--place-phases` 改为 `place`（去掉 release），W=3。
   - 放置窗口 2580 个（11.2%），抽样概率 27.5%，每 batch 期望 2.20 个；夹爪开合窗口的抽样概率 12.0% → 17.0%，仍有混杂，解读时要带上。
   - run：comparison/runs/pi05v4_G_events_place3only_s42_cont7500_lr5e6_20261017，单元 tower-e2b-g42placeonly，GPU3。
4. **共同设置**：与 E1 逐项相同。从 G42 第 15000 步续训 7500 步，峰值 lr 5e-6，warmup 100，seed 42，batch 8，events，best_and_final，每 500 步验证，截止 10-18 01:28 UTC。启动包装 evaluation/pi05_v5_20261017/run_v5.sh（3510afd4…）：只允许 GPU2/3，所选卡上有计算进程时拒绝启动。
5. **启动前检查（全部通过）**：
   - CPU 检查 check_placeloss_v5.py（8e14acd1…），各跑 300 步：
     - W=1 时，与 v4（E1 设置）的抽样和每个 batch 逐一相同，调用的是官方 train_step。
     - W=3 时，抽样和 batch 仍与 v4 完全相同，调用 weighted_train_step；传入的权重与按 phase.npy 独立重算的表一致（最大差 3.9e-8）。
     - c 与解析值一致；全 1 权重时的加权均值与 jnp.mean 逐位相同。
   - GPU2 预检 preflight_placeloss_v5.py（af9c48d6…），跑 3 步：
     - 第 1 步未加权损失 0.000263832276687026，与 E1 第 1 步逐位相同（相对差 0），说明前向、batch、rng 与 E1 一致。
     - 存档经 V3Predictor 读回，验证指标差全为 0；放置验证窗口 21/21；设置与 E1 逐项相同。
     - 预检 run 已删除。
   - 结果镜像在 pi05_v5_20261017/results/（placeloss_check.json、preflight_placeloss.json、e4_config.json、e2b_config.json 及日志）。
6. **启动证据**：两边 MODEL_READY 约 16.6 s；E4 第 1、2 步与预检逐位相同；第 50 步时约 1.18 s/步，GPU2/3 显存各 88,057 MiB、利用率 100%。预计 21:10 UTC 前后完成。
7. **资源约束**：GPU6/7（e1hc/e2hc，官网评测中）、网关、隧道都未触碰。GPU4 上有另一会话的多任务服务本地测试（serve_mt.py，端口 9250），未触碰。
8. **之后的评测计划**：
   - v007，官方朝向 + camfix + hold100；7 条验证标称场景 × 种子 {0, 42, 43}，每组 42 次放置；E1 在相同种子上配对重跑。
   - 主指标：PSR 5 mm 和逐块 xy 误差（配对 Wilcoxon）。机理指标：local_release_fk.py 算出的松手偏移与速度。
   - best 与 final 都测。离线 MSE 下降不算闭环改善。
   - 不部署，是否送官网由用户决定。以上只是训练已启动，不是评测成绩。

## 2026-10-17 晚：关停已评测的旧端点；Task1–3 多任务模型 camfix 服务（本机）通过测试并启动；v007 Task3-2 闭环开始

1. **关停**（用户：“除了 E1E2 以外的部署节点都可以关了，都测评过了”）。
   - 18:10 UTC 停掉以下服务，停之前每个端口都确认 0 个已建立连接：
     - tower-task32-pi05（GPU0:9105）
     - tower-task32-act（GPU1:9106）
     - tower-task32-v2-a15k（GPU2:9205）
     - tower-task32-v3-g42（GPU3:9208）
     - tower-task32-v3-g42h（GPU5:9209）
     - tower-replica-tunnel（AutoDL 18787–18789）
     - tower-v007-act-tunnel（AutoDL 18796）
   - 启动命令存档在 evaluation/pi05_v4_20261015/tmp/stopped_units_20261017.txt。
   - 保留：e1hc、e2hc（官网评测中）；e2h（与 e2hc 同在 GPU7，等 E2 评完再关）；网关、隧道；tower-minimal-policy/tunnel（最早的 hold 端点，按用户早先要求保留）。
   - 网关里 pi05、act、pi05-a15k、pi05-g42h 四条路由的后端已停，等 E1/E2 评完、可以重启网关时一并清理。
   - 关停时 E1/E2 的评测连接不受影响，隧道 NRestarts=0。
2. **多任务服务**：deployment/task_mt_20261017/serve_mt.py，本地副本在 deployment_mt_20261017/。
   - 用于 run comparison_mt/runs/pi05mt_t123_s42_20261015 的第 30000 步，支持 6 个 Task1–3 变体。
   - 相机：按训练数据的 camera_transforms 做 camfix。331 个 Task1–3 HDF5 全部是 left_back、right_front 转 rotate_180，腕部相机 identity。
   - 提示词：observation.instruction 加层数后缀（mt_prompt.prompt_for）。各任务按训练时的均值填充非活动维，不用 done-hold。
   - identity sha256:2539cf13…，plugin task123-pi05-mt-camfix/1。
   - 测试与审查结果：

     | 项目 | 结果 |
     |---|---|
     | 输入与训练器逐字节一致 | 168/168 窗口；审查者另取的 12 个新窗口也一致 |
     | batch-8 与 batch-1 服务路径，对训练器的 evaluate() | 差 0.0 |
     | 对 GPU7 训练时记录的指标 | 每个键差 0.0 |
     | 经网络 24 个窗口 | 差 0.0 |
     | 协议自检（6 个变体） | 通过 |
     | 非法变体 | 被拒绝 |
     | 两名审查者 | 都没有发现 blocker |

   - 未决：
     - 缺官方 Task1–3 10 Hz track.json，需用户在网页下载；tower_submit 只支持 Task3-2。
     - 公网路由要等 E1/E2 评完，max_connections 至少 9。
     - Task1/2 的 camfix 还没用官网画面验证过。
     - v007 只有 Task3-2 场景。
3. **启动**：tower-mt-camfix，GPU5，127.0.0.1:9260，显存比例 0.40，Restart=on-failure。
   - 用本地六变体测试 track 启动（key pi05-mtc-local，policy task123-pi05-MT30000-camfix-local-v1）。
   - 6 个变体的 instruction_check 都是 matches_official=true。
   - 改 GPU5 是为了避开另一会话在 GPU2/3/4 的使用，并已发消息通知该会话（FT策略调整建议）。
4. **v007 Task3-2 闭环**：AutoDL 18804 → Aliyun 9260，单元 tower-eval-replica-tunnel-mt。
   - 18:58 UTC 起运行 run_mt_v007.sh，标签 cl_MT30000_camfix_official：7 条验证标称场景、种子 0、官方朝向、带录像，1 个 Isaac 进程，在 GPU0。
   - 这只是本地复刻，不是官方成绩。

## 2026-10-17 19:35 UTC：多任务模型 v007 Task3-2 闭环结果

1. **设置**：标签 cl_MT30000_camfix_official。AutoDL 18804 → Aliyun 9260，服务为 tower-mt-camfix（无 hold）。7 条验证标称场景、种子 0、官方朝向、210 s、带录像，exit 0。结果镜像在 pi05_v4_20261015/results/v007/。
2. **汇总**：TSR 0.00，GSR 1.00，PSR 在 5/10/15 mm 下分别为 0.07（1/14）、0.86（12/14）、1.00，LHPR 0.54，ODR 0。7 条都持续运动到 210 s。
3. **逐条 xy 误差**（第一块/第二块，mm）：

   | 场景 | 误差 |
   |---|---|
   | 000021 | 8.3/4.0 |
   | 000023 | 8.4/7.1 |
   | 000032 | 6.0/10.3 |
   | 000033 | 6.8/7.7 |
   | 000040 | 6.1/6.7 |
   | 000044 | 7.6/13.3 |
   | 000046 | 9.4/8.0 |

   第一块都偏 6–9 mm。
4. **对照**：同一口径下，E1+hold camfix 为 0.50/1.00，E2+hold camfix 为 0.29/1.00，A15000 camfix 为 0.00/0.36。
   - 多任务模型在 10 mm 下远好于同样无 hold 的 A，但在 5 mm 下不如 E1、E2。
   - 多任务模型不带 hold，也没有事件计数器，210 s 内一直在动。
5. **收尾**：AutoDL 端隧道 tower-eval-replica-tunnel-mt 已停。tower-mt-camfix（GPU5:9260）继续运行。
6. **待办**：
   - Task1/2/3-3 没有本地闭环环境，v007 只有 Task3-2。
   - 官方 Task1–3 track 需要用户下载。
   - 可选：给多任务模型的 Task3-x 变体加 done-hold。hold 只依赖本连接返回的命令，不依赖模型的事件输入。

## 2026-10-18 00:40 UTC：E4、E2b 训练完成；v007 闭环配对评测（对照 E1，3 个种子）

**本节全部是本地复刻 v007 的结果，不是官方成绩。离线 MSE 下降不算闭环改善；只有相对 E1 配对显著才算改善。**

1. **训练完成**：两个 systemd 单元都以 Result=success 结束，comparison/runs/ 下都有 complete.json。
   - E4（pi05v5_G_events_placeloss3_s42_cont7500_lr5e6_20261017）：7500 步，没有提前停止，用时 9180 s。
   - E2b（pi05v4_G_events_place3only_s42_cont7500_lr5e6_20261017）：7500 步，没有提前停止，用时 9195 s。
   - 两个 run 都是 best = final = 第 7500 步，checkpoints/ 下只有 7500。因此"best 与 final 都测"合并为同一个检查点，各测一次。
2. **离线对比**：脚本 evaluation/pi05_v5_20261017/offline_compare_v5.py（本地副本在 pi05_v5_20261017/，sha256 8e7666bf…），在 GPU2 上运行。
   - 窗口：四个 run 都用 7 条验证示范 × 16 个固定窗口，随机 key 与训练时相同。各 run 的补算值与训练时记录的 best_metrics 差 0。
   - 为什么要补算：E1 的训练器不算放置窗口指标；E2b 训练器记录的放置窗口只含 place（14 个），E2/E4 记录的是 place+release（21 个）。这里两种口径都对四个模型重算了一遍。

   | 模型 | 均匀 MSE | 关节 RMSE (rad) | 首步 RMSE (rad) | 放置窗口 MSE（place+release，21 窗） | 放置窗口 MSE（只 place，14 窗） |
   |---|---|---|---|---|---|
   | E1 | 0.000859 | 0.01046 | 0.00569 | 0.001259 | 0.001680 |
   | E2 | 0.000820 | 0.01031 | 0.00551 | 0.001034 | 0.001302 |
   | E4 | 0.000848 | 0.01044 | 0.00564 | 0.001252 | 0.001676 |
   | E2b | 0.000864 | 0.01047 | 0.00558 | 0.001038 | 0.001337 |

   - 逐窗口与 E1 配对做 Wilcoxon：
     - E4：放置窗口上与 E1 几乎相同，p=0.89 / 0.95。只给损失加权，几乎没有改变放置段的预测。
     - E2b：只 place 口径 p=0.03（14 窗中 9 窗更低），place+release 口径 p=0.08。
     - E2：p=0.17 / 0.07。
3. **闭环设置**（照 10-16 v007 流程，只读使用冻结配置）：
   - 服务：阿里云 GPU2/3 上的评测专用服务，只监听本机，用 start_v5_v007.sh 启动；启动器为 run_serve_eval4.sh → serve_v4.py（camfix + hold100，sha256 4d1349ef…，与产线相同）。

     | 单元 | GPU | 端口 | policy_id | identity |
     |---|---|---|---|---|
     | tower-eval-v5-e1hc | GPU2 | 9271 | eval-pi05-E1-cont7500-final-hold100-camfix | sha256:89792d22…，与 10-16 种子 0 那次相同；沿用 key v007-e1hc，serve_v4 启动时会断言冻结的 identity 没变 |
     | tower-eval-v5-e4hc | GPU2 | 9272 | eval-pi05-E4-placeloss3-cont7500-final-hold100-camfix | sha256:8ae03474… |
     | tower-eval-v5-e2bhc | GPU3 | 9273 | eval-pi05-E2b-place3only-cont7500-final-hold100-camfix | sha256:ec0dac94… |

   - 隧道：tower-eval-replica-tunnel-v5，AutoDL 18805/18806/18807 → 9271/9272/9273，避开了 18804 和 9260。
   - AutoDL：v007/run_v5_v007.sh。参数与 run_round2_v007.sh 相同：官方朝向、210 s、带录像；GPU0、GPU1 各 1 个 Isaac 进程。
   - 开跑前确认：多任务闭环 19:35 UTC 已结束，AutoDL 两卡空闲、没有 Isaac 进程。
   - 运行时间：21:46 UTC 开始，8 组都在第一次尝试时 exit 0，没有段错误，00:31 UTC 全部结束。
   - 场景：7 条验证标称场景 × 种子 {0, 42, 43}，每个模型 21 条 episode、42 次放置。种子影响策略的采样噪声（sample_seed）。
   - E1 种子 0 复用 10-16 的 cl_E1_camfix_official：closed_loop_v007.py、v007_metrics.py、v007_env.py、v007_frozen.json 的 sha256 与本轮相同，参数也相同（带录像，只是 GPU 序号不同），服务 identity 相同。用本轮的分析脚本复算，得到 0.50 / 1.00，LHPR 0.75，与当时的记录一致。
   - 已知限制：RTX 渲染噪声使闭环在运行之间不可逐位复现。
4. **结果**（每个模型 21 条 episode / 42 次放置；GSR 全部为 1.00，ODR 全部为 0）：

   | 模型 | PSR 5 / 10 / 15 mm | TSR | LHPR | xy 误差中位数（全部 / 第一块 / 第二块，mm） | 各种子 PSR 5 mm（0/42/43） | 末段静止时刻 |
   |---|---|---|---|---|---|---|
   | E1+hold camfix | 0.52 / 0.98 / 1.00 | 0.19 | 0.76 | 4.8 / 5.7 / 3.9 | 0.50 / 0.64 / 0.43 | 61.1–61.5 s，21/21 |
   | E4+hold camfix | 0.48 / 0.98 / 1.00 | 0.24 | 0.74 | 4.8 / 4.8 / 5.3 | 0.50 / 0.79 / 0.14 | 59.8–61.6 s，21/21 |
   | E2b+hold camfix | 0.36 / 0.86 / 0.95 | 0.10 | 0.68 | 5.5 / 6.0 / 5.2 | 0.21 / 0.21 / 0.64 | 59.8–61.5 s，21/21 |

   与 E1 配对比较，共 21 对 episode、42 对放置：

   | 对比 | 逐块 xy 误差（Wilcoxon） | 任务成功（两块都在 5 mm 内），按 episode 的 McNemar | 两块都在 10 mm 内，按 episode 的 McNemar | 逐块 5 mm（补充） |
   |---|---|---|---|---|
   | E4 对 E1 | 中位差 +0.32 mm，19/42 块更小，p=0.65 | 4 对 3，p=1.0 | 0 对 0 | 6 对 8，p=0.79 |
   | E2b 对 E1 | 中位差 +1.20 mm，13/42 块更小，**p=0.013（E2b 更差）** | 2 对 4，p=0.69 | 1 对 6，p=0.13 | 8 对 15，p=0.21 |

   - 补充说明：
     - 逐块检验把同一 episode 里的两块当作独立样本，p 值偏乐观。
     - 分块看，E4 第一块略好、第二块略差（p=0.10 / 0.07），方向相反，相互抵消。
     - 种子间波动很大：E4 的 5 mm PSR 在 0.14–0.79 之间，E1 在 0.43–0.64 之间。只看单个种子（每组 14 次放置）会得出相反的结论。
5. **松手运动学**：脚本 analyze_v5_v007.py，规则照抄 pi05_v3_20261014/local_release_fk.py（sha256 92c82607…）。
   - 方法：用 MuJoCo 代理 FK 算后爪中心。取前两次"夹住木块后张开"的时刻；命令 FK 偏移以训练示范松手位置的均值为参照。
   - 本轮新增三项：松手前 0.2 s 的观测速度、最后 0.1 s 的命令速度、松手 1 s 后该木块到目标的 xy 距离（取 v007 木块位姿）。
   - 每个模型 21 + 21 次松手，全部检出。

   | 模型 | 松手时刻（中位数） | 命令 FK 偏移 xy 中位数（第 1 次 / 第 2 次） | 观测速度中位数，mm/s（第 1 次 / 第 2 次） | 松手 1 s 后木块到目标 xy，mm（第 1 次 / 第 2 次） |
   |---|---|---|---|---|
   | E1 | 25.3 / 49.7 s | 4.3 / 3.4 mm | 14.4 / 10.5 | 5.7 / 3.9 |
   | E4 | 25.3 / 49.7 s | 3.7 / 4.5 mm | 14.9 / 10.9 | 4.9 / 5.3 |
   | E2b | 25.4 / 49.7 s | 4.2 / 2.6 mm | 4.6 / 11.7 | 6.0 / 5.2 |

   - 与 E1 配对，42 对松手：
     - E2b：松手时更慢，速度中位差 −3.6 mm/s，p=0.003；但落点更远，中位差 +1.2 mm，p=0.015。
     - E4：两项都不显著，p=0.21 / 0.70。
   - 解读：E2b 主要在第一次松手前减速，落点却没有更准。可见"放慢松手"本身不能解决 5 mm 精度问题。E1 的剩余误差在松手时就已经形成：第一块松手 1 s 后约 5.7 mm，终态约 5.7 mm。
6. **结论**：
   - E4（放置段损失加权）：离线和闭环都与 E1 没有可分辨的差别。
   - E2b（只对 place 段做采样加权）：闭环上逐块误差显著差于 E1，5 mm、10 mm 的放置率也更低（不显著）。
   - 两个变体都不算改善，E1 仍是 5 mm 口径下最好的候选。按 10-17 的计划不部署；是否送官网由用户决定，本轮结果不支持送。
7. **证据文件**：
   - 本地 pi05_v5_20261017/：offline_compare_v5.py、start_v5_v007.sh、run_v5_v007.sh、analyze_v5_v007.py。
   - 本地 pi05_v5_20261017/results/：offline_compare_v5.json、offline_compare_v5.log。
   - 本地 pi05_v5_20261017/results/v007/：v007_analysis.json，含逐条 episode 的误差、静止时刻和松手记录；另有 9 组的 *_summary.json 与 *_aggregate.json。
   - 服务器：
     - Aliyun evaluation/pi05_v5_20261017/：上述脚本与 json，v007_rollouts/（npz，不含录像）。
     - 服务日志与 manifest 在 evaluation/pi05_v4_20261015/serve/（v5-e4hc*、v5-e2bhc*、v007-e1hc.log）。
     - AutoDL v007/results/cl_{E4,E2b}_camfix_official_s{0,42,43}、cl_E1_camfix_official_s{42,43}（含录像）；日志在 v007/logs/，完成记录在 v5_done.txt。
8. **收尾**：
   - 已停：tower-eval-v5-e1hc、tower-eval-v5-e4hc、tower-eval-v5-e2bhc、tower-eval-replica-tunnel-v5。停之前 9271–9273 都是 0 个已建立连接。
   - 状态：GPU2/3 已空；AutoDL 没有 closed_loop 进程，两卡显存为 0。
   - 未动：GPU5/6/7、tower-mt-camfix、e1hc/e2hc/e2h、网关和隧道，全程未触碰。

## 2026-10-18：E1、E2 camfix 官网评测的初步分析（服务器日志 + E2 录像 repeat 4–6）

1. **官网评测时间**：由我方服务器 obslog 推断。
   - E1（task32-pi05-E1cont7500-hold100-camfix-v1）：10-17 17:45–18:13 UTC，10 个会话。
   - E2（task32-pi05-E2place3-hold100-camfix-v1）：18:14–18:42 UTC，10 个会话。
   - 每条都是 132 次推理、仿真 209.6 s，正常关闭，seed 0。gateway.log 中 e1hc/e2hc 的 connection_error 为 0。
   - e2hc 的 obslog 里另有 2 条 10-16 03:04 的会话，是我方经 rot_proxy 做的 v006 闭环测试，已排除。
2. **行为**（脚本 evaluation/pi05_v4_20261015/tmp/official_obslog_stats_v4.py，结果 official_pi05-e1hc_obslog_stats.json / official_pi05-e2hc_obslog_stats.json）。两个模型 20/20 条行为一致：
   - 第 1 次松手：E1 25.1–25.5 s，E2 25.4–25.8 s。
   - 第 2 次松手：E1 49.2–50.3 s，E2 49.5–50.5 s。
   - 第 2 次松手后闭爪 0 次；60.7 s 起返回命令不再变化（hold100 生效）。
   - 最后 60 s 后臂活动 ≤0.0014 rad；结束时后爪张开 100 mm。
   - 与 v007 中同一模型的行为相同。官网上已不再有松手后重抓的问题。
3. **E2 录像 repeat 4–6**（run 6feb2a1f-7990-4c10-a4ee-ab53c544c059，用户下载到 official_results/videos/6feb2a1f-…/）。
   - 在 Aliyun 上抽帧，静态相机转 180° 仅用于显示。将最后一帧的目标堆与示范 episode_000001 的最后一帧对比，对比图为 frames/e2_official_r04-06_vs_demo_stack_zoom.jpg。
   - r04：与示范几乎一致。
   - r05：顶块明显偏转，目测超过 10°，第二次放置很可能失败。
   - r06：顶块平行，但相对中间块略有错位。
   - 这只是目测，确切成绩以官方结果为准。
4. **待办**：E1、E2 的官方逐条成绩（result JSON）和 E1 录像需要用户用 tower_submit 拉取。我方不登录官网，也不代为派发需要登录的任务。

## 2026-10-18：项目总结更新到 10-18

PROJECT_SUMMARY_20261016.md 更新为“截至 2026-10-18”（785 行），补入 PL:906-1185 的内容：E1/E2 上线与官网评测（按服务器日志）、旧端点关停、多任务服务与 v007 结果、E4/E2b 与 3 种子配对评测、训练期例外条款。两名核对代理检查改动部分共 357 条陈述，指出 16 处问题（主要是把“服务器日志显示会话结束”写成“官网评完”、E4/E2b 完成日期、“本机”用词、两处引用），已全部改正；没有数字错误，未含任何 URL 或密钥。

## 2026-10-18：项目总结发布为个人站加密页面 /project-summary/

1. **工具**：在 lauyihong.github.io 仓库新增 `scripts/encrypt-page.mjs` 和 `npm run encrypt-page`，开发依赖加 marked@15.0.12。
   - 做法：markdown 先转成 HTML，再用 PBKDF2-SHA256（60 万次）+ AES-256-GCM 加密，生成单文件页面，浏览器本地解密。
   - 自检两项：能解密还原；去掉密文后的页面骨架里没有原文片段。
   - `.gitignore` 加了 `private/`，明文原稿只放在那里。
2. **发布**：PROJECT_SUMMARY_20261016.md（785 行）→ `public/project-summary/index.html`（128.3 KB）。密码由用户在终端里隐藏输入，没进聊天，也没写进任何文件。
3. **检查**：
   - 11 个原文关键词 grep 结果均为 0；页面骨架约 8 KB，只有标题和界面文案。
   - `private/` 被忽略；`npm run build` 后 dist 中的页面与源文件一致。
   - 部署前用一次性测试密码在本地验证过：错误密码会提示，正确密码能显示 23 张表、57 个目录项；深浅色主题、手机宽度都正常。
4. **提交与上线**：网站仓库提交 ea362e4（工具）和 345c0b5（页面），用户同意后在终端推送 f3f2a5a..345c0b5。
   - GitHub Actions 运行 39178275924 成功。
   - 线上 /project-summary/ 返回 200，与本地文件逐字节一致；主页和 /g2a-challenge/ 仍为 200。
   - 用正式密码在线上解密，需用户自己确认。
5. **目录与滚动条改版**（同日，按用户要求）：
   - 左侧目录按大标题分组、默认收起：点大标题展开小节并跳到该节，再点一次原地收起；正在阅读的位置会高亮。
   - 滚动条改为细条、轨道透明，滑块颜色随深浅色主题变化；目录栏的滑块只在悬停时出现。
   - 脚本新增 `--reskin`：沿用原密文重建页面，不需要密码。线上页面就是这样更新的，密文与 345c0b5 一致。
   - 用一次性测试密码在本地验证了展开、收起、高亮和深浅色。
   - 提交 9badb39（脚本）、07b743b（页面），用户说“直接提交即可”后推送 345c0b5..07b743b。

## 2026-10-19：E1、E2 camfix 官网成绩（第一次 TSR > 0）

1. **来源**：用户用 tower_submit 拉取。结果文件为 official_results/result-E1hc.json（run 972b4268…）和 result-E2hc.json（run 6feb2a1f…）；两次评测各 10 条录像都在 official_results/videos/。track 为 tower-sim-task3-2 / 20261010-v2-ood，10 Hz，status official，metric_protocol tower-paper-v1。
2. **结果**：

   | 模型 | TSR | GSR | PSR | LHPR | ODR | 每条放置成功数（2 / 1 / 0 块） |
   |---|---|---|---|---|---|---|
   | E1+hold camfix（5dbc0a9e…） | 0.30 | 1.00 | 0.45（9/20） | 0.725 | 0 | 3 / 3 / 4 |
   | E2+hold camfix（9c7a086b…） | 0.10 | 1.00 | 0.50（10/20） | 0.75 | 0 | 1 / 8 / 1 |

   成功的 episode 在仿真 59.6–60.7 s 判定完成；两个模型的平均 completion_time_sim_s 分别为 60.1 s、60.7 s。
3. **与 v007 对照**：E1 的 v007 3 种子结果为 PSR 0.52、TSR 0.19、LHPR 0.76，与官网一致，在波动范围内，v007 对 E1 的预测得到印证。E2 的 v007 只有种子 0（PSR 0.29），官网为 0.50。E1 与 E2 在官网上的差别不显著：PSR 9/20 对 10/20，TSR 3/10 对 1/10。
4. **失败模式不同**：E1 是“两块都成或都不成”，E2 是“几乎每条只成一块”。E2 r05 的录像显示顶块偏转，推测 E2 主要失败在第二块。结果文件中 episode 的 id 与录像 attempt_id、我方 obslog 的 trial_id 都对不上，无法直接对应，要逐条看录像确认。
5. **对比之前的官网成绩**：G15000-hold100 为 TSR 0、PSR 0.10；ACT 为 TSR 0、PSR 0.05。PSR 从 0.10 提高到 0.45–0.50。v007 中 G42+hold 换朝向后 5 mm 仍是 0/14，所以提升主要来自续训（E1/E2），而不是相机朝向修正本身。

### 补充（同日）：失败出在哪一块、偏多少

1. **官网录像（20 条，看最后一帧的后腕相机俯视图和右前静态相机）**：
   - 18 条两块都叠在了塔上，肉眼看不出偏差。
   - 明显失败只有 2 条：
     - E1 r07：第二块掉到了第一块旁边，侧立在底座上。
     - E2 r05：顶块明显转歪。
   - 两个模型各漏掉 9–10 块，其余都是肉眼看不出的毫米级偏差。
   - 拼图见 official_results/videos/e1hc_e2hc_final_backwrist_grid_20261019.jpg：第 1–2 行是 E1 r01–r10，第 3–4 行是 E2 r01–r10；各条的截图在各 run 的 frames/ 目录。
2. **v007 每块误差**（AutoDL v007/results/*/summary.json 与 npz 只读重算）。按 target_mapping 的顺序，先放的是 source_l2_center，后放的是 source_l1_center。

   | 模型 | n | 先放的块：5 mm 通过数 / xy 中位误差 | 后放的块：5 mm 通过数 / xy 中位误差 |
   |---|---|---|---|
   | E1（3 种子） | 21 | 9 / 5.7 mm | 13 / 3.9 mm |
   | E4（3 种子） | 21 | 12 / 4.8 mm | 8 / 5.3 mm |
   | E2b（3 种子） | 21 | 8 / 6.0 mm | 7 / 5.2 mm |
   | E2（种子 0） | 7 | 1 / 7.2 mm | 3 / 5.3 mm |
   | E3（种子 0） | 7 | 0 / 8.1 mm | 4 / 3.8 mm |

   - 角度误差中位约 1°，最大 2.3°（E2b 有一例 9.3°）。失败几乎全是位置偏差，不是转角。
3. **系统偏差（目标块坐标系）**：
   - E1 先放的块：平均 (dx, dy) = (−3.3, −0.3) mm，各轴标准差约 3.4 mm。
   - E1 后放的块：平均 (+1.7, +3.2) mm，标准差 2.9 / 1.9 mm。
   - z 方向所有模型都一样：先放的 −1.0 mm，后放的 −2.2 mm。这可能是复刻环境的几何或接触造成的，模型无法控制；但如果官方按 3D 5 mm 判定，它会挤占 xy 的余量。
   - 结论：约 3 mm 的系统偏移，加上约 3 mm 的随机散布，正好跨在 5 mm 门槛上。10 mm 下几乎全过。
   - 这份数据只用于诊断，不据此对动作做补偿。
4. **10 条样本说明不了 E1 的双峰**：官网 E1 是“两块都成或都不成”（3 / 3 / 4），但 v007 里 E1 是 4 / 14 / 3，以只成一块为主。

## 2026-10-19：放置精度方案设计与复核（数据划分问题如实记录）

1. **事件**：放置精度设计 workflow（wf_e4ef9961）的诊断脚本在 scratchpad 里只读运行。其中以下脚本用 `*.hdf5` 通配读取了全部 55 条示范，其中包括 8 条 test 划分：dest_comp.py、inhand_comp.py、blind_test.py、lossangle/demo_release*.py、lossangle/inhand.py、inhand2.py。
   - 项目约定 test 划分不读（make_scenes.py:31；closed_loop_v007.py:49）。
   - 没有训练，也没有选模型。
   - 受影响的是方案初稿里的几项统计：专家跟随目标堆的 R² 0.70–0.85、手中偏移标准差、示范偏差 (+2.06, +3.18)。
2. **复核**（wf_51949181）：只用 train 划分（40 条）重算示范偏差。
   - 先放的块：(2.13, 3.21, −1.10) mm，xy 中位数 4.01。
   - 后放的块：(0.34, 0.60, −2.23) mm，xy 中位数 1.50。
   - 与全量结果基本一致。
3. **今后约定**：E6 改写标签、AUX 标签、归一化常数、裁剪框，一律只从 split['train'] 计算。验证集（7 条，即 v007 的 7 个评测场景）只用于评测。test 不读，脚本要写成根本读不到 test。

## 2026-10-19：放置精度实验方案定稿（待用户批准，未开始）

1. **文档与来源**：方案写在 PLACEMENT_PRECISION_PLAN_20261019.md。先由设计 workflow（wf_e4ef9961）出方案，再经五个视角复核加最终排序（wf_51949181）。全程只读。
2. **排序**：
   1. E5-det：零噪声一步推理，作为部署和评测模式。
   2. E6-first：按目标修正第一块的松手标签。
   3. AUX-src：在动作专家上加源块偏移辅助监督，只用接近段的帧。
   4. 有条件：ATT-census（注意力测量）加 E4-PC（关键时段损失加权）。
   - 不做：hybrid、R1a、目标跟随类标签、ATT 原设计。
3. **复核对初稿的修正**：
   - E5 的预期收益被高估约 4 倍。现在的估计是 ΔPSR 0 到 +0.07，主要价值是消除抽签、降低可检出的最小差异。
   - 误差中种子约占 25%，系统性部分（偏差加场景）约占 69%。
   - 先放的块的偏差来自示范标签；后放的块的偏差是闭环中产生的，不是标签问题。
   - 示范里，松手前约 5 s 起手臂状态就已经决定了松手位置，所以只在放置/松手窗口加权无效。
   - 官方场景的目标底座是固定的，因此删掉“跟随目标堆”的标签。
   - 原采用规则 PSR@5 ≥ +0.10 没有统计效力，改为：E5 模式下逐场景配对的平均 3D 误差，加上预先登记的机理指标。
   - MT v2 尚未启动。启动后 GPU0–3 约被占 23 h，GPU4 约被占 80 h。
4. **需要用户决定**：
   - E5 是否作为评测模式，以及是否采用新的采用规则；
   - 是否借用 GPU5 的显存余量；
   - E6 的两项批准（改写动作标签、同步改写状态输入）；
   - 是否先冻结姿态开发集；
   - 批次 1 第 3、4 张卡的用途。

## 2026-10-19：用户对放置精度方案的批准（原文选项）

- **E5**：“同意，现在开始”。现在开始写 serve_v6，借 GPU5 余量跑离线测试和 v007 评测；E5 作为默认评测模式，采用新的采用规则。
- **E6**：“两项都批准”，即改写动作标签，并同步改写状态输入；两项都要在方法说明中申报。
- **开发集**：“建”。只含姿态变化，使用单独 manifest，在第一批训练前冻结。
- **第一批第 3、4 张卡**：只选了“E4-PC 关键时段加权”，需注意力测量结果支持才训练。第 4 张卡暂不安排。
- 以上已写入 AGENTS.md 的“补充批准：放置精度实验（2026-10-19 用户批准）”一节。

## 2026-10-19：GPU 调整（用户批准）与 e2h 退役

1. **用户选择**：
   - “GPU4 先给精度训练”：MT v2 主训练照常用 GPU0–3。MT v2 对照组推迟到 GPU4 上的精度训练（E6、AUX）完成后再启动，预计推迟 3–6 小时。
   - “退掉 GPU7 上旧的 e2h”。
   - 用户确认：官网目前没有排队或进行中的评测。
   - GPU5 上的 MT30000 本地测试服务保留。
2. **e2h 退役**（约 17:3x UTC）：
   - 停服前检查：端口 9210 无已建立连接；obslog 最后一次活动是 10-16 03:40 UTC。
   - unit 定义已追加存档到 evaluation/pi05_v4_20261015/tmp/stopped_units_20261017.txt，然后执行 `systemctl stop tower-task32-v4-e2h.service`。权重未删。
   - 现在 GPU7 只剩 e2hc，占 34.5 GB，约 61 GB 空闲，留给 E5 的 v007 评测服务。
   - e1hc、e2hc、gateway、tunnel 均为 active。网关里 pi05-e2h 的路由暂时悬空，等以后网关重启时再清理。
3. **MT v2 优先**：用户要求优先准备和启动 MT v2。build 工作流已从中断处恢复，预检通过后立即启动主训练。

## 2026-10-19 18:1x UTC：GPU5 交给官方 Task1–3 端点，精度工作流改用 GPU7/GPU4

1. **GPU5 切换**：另一会话的 swap_mt_official.sh 在 18:12 UTC 拿到 gpu5.lock，把 tower-mt-camfix 换成 tower-task123-mt-camfix（官方用的 MT30000 camfix，127.0.0.1:9260，identity 2539cf13…）。
2. **清理我方占用**：我方精度工作流立即在 GPU5 上重新排队，于是停掉了工作流（wlvk158ef）。
   - 遗留的 GPU5 进程由用户手动 kill：AUX 兼容性检查、census 等待、d0 等待。
   - 还剩一个 E4 的注意力 census（run_census.py，timeout 1800 s）在 GPU5 上运行，会自行结束。
3. **新用卡规则（用户同意）**：
   - GPU5 不再用于精度工作。
   - E5 的离线测试和服务自检使用 GPU7 余量（gpu7.lock，显存 fraction 0.22）。
   - 其他 GPU 测试等 MT v2 预检结束后在 GPU4 上运行（gpu4.lock，需要 GPU4_OPEN 标记）。
4. 工作流已按新规则恢复（winfxgoyc）。

## 2026-10-19 18:12 UTC：多任务模型 MT30000 换用官方 Task1–3 track（本机）；公网路由脚本待用户执行

1. **官方 track**：用户从官网下载 Task1–3 · six tasks 的 track.json，10 Hz 和 30 Hz 各一份。
   - deployment_mt_20261017/official_track_task123_10hz.json：sha256 4ef1c2ad…，id tower-sim-all，version 20261010-v2-ood，policy_track_version 20261008-v1。
   - official_track_task123_30hz_reference_only.json：sha256 3bb8d1b7…，只留档。serve_mt.py 断言 action_dt_s == 0.1，会拒绝它。
   - 与本地测试 track 相比，变体、指令原文、动作边界、相机、dt、超时完全相同，只有标识字段不同。
2. **切换**（用户选“现在换”）：
   - 脚本 swap_mt_official.sh（sha256 a69fc02d…），以一次性单元 tower-mt-swap-official 运行。
   - 18:05 UTC 开始等精度会话的 evaluation/precision_20261019/gpu5.lock，18:11:50 拿到。确认 GPU5 上只有旧服务、9260 无连接后：
     - 把旧单元定义追加存档到 stopped_units_20261017.txt；
     - 停 tower-mt-camfix；
     - 启动 tower-task123-mt-camfix：GPU5，127.0.0.1:9260，显存比例 .40，key pi05-mtc，policy task123-pi05-MT30000-camfix-v1，checkpoint best（即 30000）。
   - 18:12:17 READY，随即释放锁。
   - 身份仍是 sha256:2539cf13…：track 不在身份哈希里，文件清单与旧 manifest 逐项相同。manifest 中 track_official=true。
3. **本机协议自检**：test_mt_protocol.py，官方 track，用 w4、w16 两份参考，全部通过。结果在 tests/protocol_official_w4.json、protocol_official_w16.json。
   - 通过的项：握手、6 个变体、reset_required、非法变体（含 task4-2）以 1008 关闭、9 路并发。
   - 经网络 24 个窗口与训练器逐位相同，最大差 0.0。
   - GPU 空闲时推理中位 79 ms，最大 155 ms。
   - 这只是接口自检，不是闭环成绩。
4. **独立复核**：workflow wf_ebac89fc-57e，4 路只读检查（路由脚本、切换后状态、自检结果、官方文档），没有 blocker 或 major。
5. **公网路由脚本**：deployment/task_mt_20261017/enable_public_route_mt.py（sha256 a5ed4704…）。
   - 由 enable_public_route_v4.py（ca393125…）改出，只改了模型表、备份和私密文件名、连接单说明。
   - 逻辑、max_connections=12、锁文件都与 v4 相同。
   - 4 条已停后端的路由（pi05、act、pi05-a15k、pi05-g42h）会列为“pre-existing”，不会中止脚本。
   - 已上传。用户在本会话选了“确认没有，准备脚本”（官网无排队、运行或待 Retry 的评测），由用户本人在服务器上执行。
6. **注意事项**（复核结论）：
   - 官网登记、Check、排队都要在“Task1–3 · six tasks”加 10 Hz 的选择下进行。tower_submit 只支持 Task3-2。
   - 本端点评测进行中不要再对它点 Check：8 个 worker 加 6 个探测连接可能超过 12 的上限。
   - 60 条评测预计 2–4 小时，占用全队唯一的运行名额。期间：
     - 不能重启网关、不能加路由；
     - serve_mt、网关、隧道都不动，直到成绩最终、没有待 Retry。
   - serve_mt 崩溃后，只要 GPU5 上还有别的计算进程，就无法自动重启。评测期间最好只让它独占 GPU5。
   - 提示词加了层数后缀，需要在方法说明中申报。
   - Task1/2 的 camfix 还没用官网画面验证。首批 Task1/2 录像出来后，与训练划分的帧对照。
   - obslog/pi05-mtc.jsonl 的前 43 个连接是本机测试；分析官网流量时只看 18:20:24Z 之后的记录。
7. **旁注**：18:11:50Z 前后，精度会话的以下作业被终止：
   - G42 census（exit 143）；
   - census 链；
   - chain4 中一个 D0 作业的 flock。
   切换脚本没有 kill 任何进程，journal 里只记录了停 tower-mt-camfix，看起来是该会话自己在调整队列。已请该会话确认。

### 补充（同日 18:31 UTC）：MT 公网路由上线

1. **上线**：用户本人运行 enable_public_route_mt.py，输出 ROUTES_ENABLED。
   - 网关已重启，隧道 NRestarts=0，域名和已有 URL 不变。
   - e1hc、e2hc 前后都是 OK；4 条已停后端的旧路由列为 pre-existing，不是这次弄坏的。
   - 新路由 pi05-mt：后端 127.0.0.1:9260，max_connections 12。
2. **公网自检**：public_probe_mt.py（sha256 641db32d…），从服务器经 Quick Tunnel 和网关运行，结果在 tests/public_probe_mt_20261019.json（文件中不含 URL）。全部通过：
   - 握手与登记时保存的 metadata、manifest 相同；
   - 6 个变体；
   - reset_required，以及非法变体经网关以 1008 关闭；
   - 9 路并发；
   - 24 个验证划分示范帧与训练器逐位相同（最大差 0.0）；
   - 错误路径返回 404。
3. **连接单**：URL 已写入本地 submission/TASK32_MODELS_PRIVATE.txt 第 55–58 行（gitignore），与其他条目同一域名。名称为 task123-pi05-MT30000-camfix-v1，只用于 Task1–3 · six tasks / 10 Hz。
4. **之后**：登记、Check、排队都由用户在网页上做。评测期间 serve_mt、网关、隧道、routes.json 都不动，GPU5 尽量只留这个服务。

## 2026-10-19：Codex / Claude 共用交接机制

用户明确要求在 Codex 与 Claude 交替布置工作时同步信息。本次新增 docs/COLLABORATION.md 和 docs/collaboration/tasks/architecture-pipeline-sim-20261019.md，并在 AGENTS.md、CLAUDE.md 接入同一规则。记录了 pipeline、Isaac Sim 核验、数据生成及 VLA + RL 的目标；助手提出的实现路线明确标为待定提案。

约定两端在接手及新操作前读取共享记录，登记任务归属，阶段后保存证据；保留现有未提交修改，资源操作使用实际状态和既有锁。此机制依靠共享文件，不是聊天实时互通，Claude 尚未确认读取。本次没有访问服务器、启动训练、改动评测环境或部署服务。

## 2026-10-19 20:22 UTC：Isaac Sim 场景研究现状核对（Codex，本地只读核对）

用户指定在本对话共同研究与开发 Isaac Sim 实验场景，先报告现状。任务登记：`docs/collaboration/tasks/isaac-scene-research-20261019.md`。本轮未连接服务器或运行仿真。

补充主日志尚未汇总的已有证据：`precision_20261019/devset/README.md` 与 `review/attempt3/README.md` 记录 21 个姿态开发场景已冻结，21/21 settle 通过，runner v2 的 48 项检查及 10 s dummy hold 冒烟通过。本轮仅重算本地 manifest 哈希，得到 `e96fb204b4392bd184bb95cdc0a83139366251d9f66c437a6d7a7a4c4c2f1a07`，与冻结记录一致。上述通过项来自已有报告，未重新执行；本地 runs 目录仅见 dummy hold 记录，不能据此宣称真实策略开发集评测或 RL 训练完成。远程最新作业状态待核验。

## 2026-10-19 20:32 UTC：000046 标称与三类姿态扰动的静态画面交付

用户要求展示一个标称场景及对应三个扰动版本的总览与四路相机，并检查布局和目标。使用既有 `precision_20261019/devset/isaac_run.sh` 与 `isaac.lock`，在 AutoDL 独立 `scene_inspection_20261019/` 目录运行 `capture_initial.py`；20:30:10 UTC 正常退出。仅加载四个冻结场景的初态，4 个环境、1 个进程，不调用策略，不推进物理。全景使用现有 display-only observer API，不改变四路评测相机。

- 证据：`scene_inspection_20261019/results_000046/capture_report.json`。捕获前后关节与木块状态逐位一致，初始化木块位置与场景差 <1e-6 m；六个冻结 v007 文件及四场景文件前后哈希不变。本地下载的 48 个证据文件逐项哈希通过。
- 交付：每版本 5 个视角的原图/显示版、拼图、场景 JSON；`scene_inspection_20261019/viewer.html` 提供场景/朝向切换及独立坐标布局示意。静态相机只在显示版转 180°，原始朝向保留。
- 设置核对：六个固定底座、机械臂初态、target_mapping 在四版本完全相同。先将源堆上层放到目标 z=45 mm，再将源堆下层放到 z=75 mm；目标 xy=(427.308584, -274.377630) mm。Shifted 为 (+13.713,-3.192) mm/-1.120°，Combined 姿态部分为 (+7.871,-0.866) mm/+5.889°，Irregular 使用已冻结的各层独立偏移。
- 视觉观察：初态腕部视角中源堆靠近画面边缘且受夹爪遮挡；总览和静态相机可检查源堆及目标底座。仅为场景检查，不是训练或策略评测成绩。作业退出后确认 AutoDL 无 GPU 计算进程；未触及训练服务器与官方服务。

## 2026-10-19T20:54:22Z：机器人强化学习基础与框架深入调研（Codex，讨论完成）

用户要求调研当前 robot RL 的基础及常见框架。已核验 PPO/SAC/IQL、非对称 actor-critic、Isaac Lab/RSL-RL/ManiSkill/MuJoCo Playground、SERL/HIL-SERL/LeRobot、RLinf、DPPO/pi_RL、RECAP/RLT/DSRL、FQL/Q-chunking/TD-MPC2 的论文或官方文档。结论与一手来源见 docs/collaboration/tasks/robot-rl-research-20261019.md。

讨论建议（未批准执行）：保持 v007 冻结，先验证训练 adapter、合法 actor 输入与训练专用 critic/reward 的隔离，测真实闭环吞吐，再选择现有 pi0.5 的直接 RL 后训练或轻量策略路线。动作 chunk 的信用分配、毫米级奖励可信度和观测可辨识性比直接替换算法更关键。既有精度方案及资源分配不变，本次没有访问服务器、安装框架、生成训练数据或运行训练/评测；没有新增成绩。

## 2026-10-19 20:54 UTC：木块暗边历史搜索、控制对照与独立预览（Codex 场景会话）

按用户“搜索和对齐”的要求，找到 10-14 PathTracing/OptiX 的旧对照图与配置；10-15 v007 的既有 train000001 对照图已显示宽暗带。使用冻结训练场景000001初态做8组独立渲染对照，另做同值法线重写和normal贴图断开诊断，均不推进物理、不调用policy、不读HDF5或test。运行时 AO=true、rayLength=35；关闭AO使贴桌边缘和块间暗带显著减弱，恢复AO后重现。单改旧灯光、单改法线贴图均不能消除，切PathTracing后仍有接触暗带。

证据与完整限定见 `docs/collaboration/tasks/isaac-scene-research-20261019.md`，文件在 `scene_inspection_20261019/alignment/`。以既有train首帧JPEG为参考，四相机平均MAE从8.961降至7.582；这是单初态图像描述，不是正式视觉验收或策略成绩，不能据此宣称完全对齐。

为前述000046及三类扰动生成 `ao_off_diagnostic_v1` 独立预览，仅关闭AO，其他设置保持原样；`results_000046_ao_off/capture_report.json` 记录覆盖项及 evaluation_approved=false。48个下载文件哈希通过，物理步数0，捕获前后状态逐位一致，六个冻结v007文件哈希未变。查看页增加预览/冻结基线切换。未将修改用于任何策略评测、训练或官方服务。所有诊断均通过既有isaac.lock串行执行，最后作业20:53:35 UTC退出，随后确认AutoDL无GPU计算进程。

## 2026-10-19 21:05 UTC：用户补充旧版也存在黑边，收窄诊断结论

用户查看 10-14 版本后反馈同样存在贴桌边缘、块间缝隙发黑。此为用户观察，本轮未新增仿真。历史版本不能作为“已解决黑边”的证据；此前对照只证明 AO 会加重当前 v007 的暗带，未证明 AO 是唯一来源、官方关闭 AO、或旧版没有该现象。AO-off 仍仅为诊断预览，不代表还原官方渲染。冻结环境与服务未改动。

## 2026-10-19T21:08:17Z：GitHub机器人RL框架选型（Codex，研究结论）

用户授权自主研究GitHub等来源并判断合适框架。本轮检查仓库实现、配置、维护记录及本地策略代码，推荐RLinf作为保留pi0.5的主RL训练框架，skrl作为小策略/SAC实验备选，继续使用冻结v007并编写独立adapter。完整证据见 docs/collaboration/evidence/robot_rl_framework_audit_20261019.json 与 robot-rl-research-20261019任务记录。

关键新发现：RLinf已有pi0.5+IsaacLab堆块PPO完整配置链，但上游两相机/7维末端动作与本地三相机/18维关节等动作不匹配；现有JAX权重须转换并验证数值/预处理一致性；原封装正奖励success_once不能用于稠密奖励后的正式计分；RLT示例的真值阶段切换不能用于本项目推理。ReinFlow的pi系列实现指向RLinf。建议先做独立接入验证，再试仅训action expert的Flow-SDE PPO；尚未批准或执行训练。本轮无服务器访问、安装、GPU作业和评测成绩。

## 2026-10-19 21:18 UTC：用户批准 RLinf 接入，首份权重转换与输入等价通过

用户选定 RLinf，授权自主推进现有 pi0.5/v007 接入，先权重转换和等价验证，保持正在运行的训练和官方服务。归属与细节见 docs/collaboration/tasks/rlinf-integration-20261019.md。

独立目录 rlinf_integration_20261019（远端位于 /nvme4/tower-challenge-training/ 下），固定 RLinf commit 196d40b6dec6f7a4063edee31cfeaa6ca0ee435a。只读使用原 OpenPI Python 依赖，未安装或改变共享环境。首份固定 MT30000 checkpoint 转换为 PyTorch safetensors，3,353,433,872 参数元素完整、667张量严格加载通过、序列化逐位一致、源 checkpoint 哈希前后未变；输出 sha256 e5701bc41e29f472f5339b6cd79eea149edc94003a87755e5ad56d75377c1149。

4 个 train-only 观测的新旧图像、归一化状态、token、mask 逐位一致。只读 images.npy/state.npy，不读动作标签、物体真值或 test。证据远端 reports/conversion.json、input_equivalence.json。JAX/PyTorch 输出比较尚在进行，不能据此宣称动作等价。所有计算强制 CPU，限制四核、低优先级和独立写入目录；官方模型、hold、网关与隧道未操作，v007 未改，未开展 RL 训练或仿真成绩评测。

## 2026-10-19 21:27 UTC：RLinf 权重与 FP32 验证通过，BF16 未通过门槛

本轮独立验证结束。权重逆映射覆盖51个源叶子、667个转换张量、全部3,353,433,872个参数元素，逐位一致。发现RLinf SigLIP/Gemma的GELU公式与原Flax默认不同；通过独立进程内具名兼容修正，保留固定上游源码不改。4个train观测×1/10步采样共8组FP32检查全部通过；10步最大归一化动作误差8.9407e-7，最大关节误差5.3644e-7 rad，最大夹爪误差1.4901e-8 m。FP32策略核心封装后与验证脚本逐位一致。

BF16三版均未通过预注册门槛：同一初始观测的10步最大关节差分别0.0022543 rad（原版）、0.0018348 rad（仅GELU）、0.0014905 rad（进一步修embedding/norm），门槛0.001 rad。最后版本单步更差，未采纳或部署。现有服务使用BF16，因此不能宣称与生产服务已等价，不能由FP32结果授权替换官方端点。

静态v007桥接通过：合成官方观测的相机朝向/resize/token/state与原服务一致，模型32维→数据18维→协议16维、归一化及公布边界限幅一致。未运行Isaac、socket、reset/rollout或RL训练；无仿真成绩。所有验证CPU-only，作业结束；源checkpoint、原服务/track哈希未变，上游源码pin/工作树未变，原hold、三模型及网关隧道仍active。报告、输入审计、具名补丁和manifest见 rlinf_integration_20261019/reports/ 与 README.md；任务详细记录见 docs/collaboration/tasks/rlinf-integration-20261019.md。后续仍需BF16/目标GPU检查及独立v007闭环接入。

## 2026-10-19 21:51 UTC：RLinf 第二轮精度诊断与真实协议验证

用户要求“独立进行”，继续在独立目录自主执行，保持原训练和官方服务。完成 BF16 算子舍入、视觉逐层和共享参考特征隔离诊断：有限 GELU/softmax 测试逐位对齐；发现并修复候选中“先量化 BF16 再转回 FP32”损失原 stem/位置编码/归一化精度的问题，恢复原 safetensors 数值。具名候选和失败结果均保留；共享参考特征诊断不是端到端通过证据。

BF16 v3 扩展到四个合法 train-only 观测，每个1步及10步，共8组仍全部未通过原门槛。10步最坏关节差0.004019022 rad，超过0.001 rad；1步最坏0.010804117 rad。未放宽门槛、未把失败候选用于服务、仿真或训练。第一轮 FP32 通过结论不变。

独立 CPU FP32 真实 WebSocket 检查通过：复用冻结协议 handler/观测校验，原 seed 流及 JAX fold_in 噪声映射，RLinf/PyTorch 执行模型；metadata/reset/种子序号/16×16 float32动作/公布边界均正确，reset后动作逐位复现。三次模型推理约12.25/10.95/11.00秒，小于180秒协议超时，但不构成实时性能或仿真成绩。仅使用系统分配的localhost临时端口，测试结束自动关闭。实际读取键记入 `reports/v2/websocket.json` 的manifest：task_variant、instruction、关节、夹爪、三路模型相机；schema/step_index/sim_time_s和第四路相机只作协议校验，不读取物体位姿、未来示范或阶段。

最终核验：源checkpoint、转换权重、原服务文件、首轮37份证据不变；RLinf源码pin/工作树不变；原hold、MT/E1/E2、网关与隧道PID/启动时间不变。所有本轮验证CPU-only，独立作业已结束；没有GPU、Isaac、完整RLinf runtime、RL训练或官方端点探测。证据：`rlinf_integration_20261019/reports/v2/summary.json`、`bf16_restored_four_cases.json`、`websocket.json` 与 `artifact_manifest.json`。任务记录同步更新。当前未通过生产BF16迁移门槛，冻结v007真实闭环仍未执行。

本地交付追加核验：第二轮31个新增代码/报告sha256全部匹配，首轮manifest哈希不变；本任务34个Python文件AST解析通过。未下载大权重、训练图像或模型激活。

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

## 2026-10-19 22:20 UTC：侧面分区明暗的纯色与材质网络诊断完成

用户批准独立材质隔离实验。最终有效证据：`scene_inspection_20261019/alignment/side_shading_train000001_v2/`（7组四相机、28张PNG）与 `material_components_train000001_v2/`（6组四相机、18张原始贴图，共42文件）。下载后各文件sha256全部匹配；所有有效捕获物理步数0、关节/木块状态逐位不变、v007六个固定文件和冻结train000001场景哈希不变。仅匿名进程内材质/着色法线诊断，不连接policy、不访问HDF5/test、不改变评测环境。

结果：AO关闭时原材质仍有明显侧面分区；统一无贴图灰色哑光使分区消失。原法线、从三角形计算的法线、最近轴向着色法线的纯灰组均无明显分区；原法线与几何法线最大L2差5.2643e-7，不支持原网格法线算错的解释。进一步复制完整材质网络、保留原贴图与PreviewSurface输入值、重映射节点连接并显式绑定后，木纹保留而分区明显消失。说明应优先调查原材质绑定/网络翻译/缓存路径；尚未定位具体触发点，不能断言颜色贴图、粗糙度或法线贴图是唯一原因。

控制限制：fresh_all_maps本身已改变明暗（high源堆ROI MAE5.600、目标ROI3.170/255），因此各单分量变体不能解释为相对原管线的纯单因素消融。首轮移除session子层导致PhysX tensor view失效（退出139）；首轮跨材质引用贴图失败（木纹丢失）；两次失败均保留，未混入成功结论。v2显式恢复原绑定/法线，不在运行时卸载session层；完整网络复制版本使用解析后的资产路径。

交付：`material_components_train000001_v2/summary.png` 为原材质/纯灰/原木纹重建网络三列对照；`viewer.html`新增独立诊断区，保留既有四场景。图片已实际查看，HTML新增图片/报告链接已核对；没有声称浏览器交互验收通过。最后作业22:19:20 UTC退出0，随后现场无GPU计算进程；不操作RLinf任务或阿里云服务。无新训练/策略成绩，也未据此宣称已复现官方渲染。

## 2026-10-19 22:35 UTC：四场景重建材质预览交付

按用户批准，将已认可的fresh_all_maps方法应用于标称000046、Shifted、Irregular、Combined姿态部分。profile为rebuilt_wood_ao_off_preview_v1，输出scene_inspection_20261019/results_000046_rebuilt_v1；每场景48个材质网络，共192个，原贴图/参数复制校验通过，连接重映射、资产路径显式解析及绑定校验通过。网格全部属性（含顶点、法线、UV）前后相同；AO关闭，原灯光与四路相机保持不变。

AutoDL沿用isaac.lock单进程完成，22:33:29 UTC退出0，随后无GPU计算进程。capture_report.json确认物理步数0、policy_called=false、evaluation_approved=false、捕获前后关节与物体状态逐位不变、六个冻结v007文件及四个场景文件哈希不变。48个下载文件sha256全部通过；报告sha256为bf4d43ae715081d307fdf9f789b0bb766cf7eb2076d2db21946420fa376c22a6。首次资产路径对象相等校验失败保留，不混入完成证据。

交付包含每场景四路相机和展示用总览的原图/显示版、场景JSON、拼图，以及four_scenes_four_cameras.jpg（2800×2110，行=场景，列=相机）和四张1280×1120独立四视图。display_manifest.json记录派生图片哈希。16张相机图已逐组查看，源堆扰动可见，腕部初态遮挡如原场景保留。viewer.html默认展示重建材质预览，仍可切回原材质AO-off和冻结原基线，新增十六视图对照与大图链接。JS语法和本地资源路径检查通过；未声称浏览器交互验收。冻结评测环境、训练/策略服务均未修改；不构成策略成绩或官方渲染完全一致的证明。

## 2026-10-19 22:37 UTC：用户确认默认预览方法并要求显式跨 agent 记录

用户明确认可当前渲染，要求记录实现、后续沿用且其他agents能够读取。已新增docs/ISAAC_RENDERING_STANDARD.md，完整说明AO关闭、完整木块材质网络重建、资产路径解析、连接重映射、显式绑定、匿名层生命周期、静态捕获与验收、脚本入口和已知失败陷阱。新增scene_inspection_20261019/render_profile_rebuilt_v1.json，记录用户批准范围、参数、代码哈希、冻结v007哈希与参考证据；核心实现哈希与已交付capture_report完全一致。

已在AGENTS.md、CLAUDE.md、docs/COLLABORATION.md的显式入口登记用户决定并链接规范。后续获准的独立场景预览、布局检查和四路相机展示默认复用rebuilt_wood_ao_off_preview_v1，无需重复询问外观偏好。沿用用户前条“先不改冻结评测环境”的边界，不扩大为修改正式评测、策略观测或训练数据生成管线的授权。具体明暗分区触发点仍未证实，不把方法有效写成根因已确定。

本轮只新增规范、机器可读配置和协作入口；未改渲染实现、未新增服务器/GPU作业、未变更冻结环境或服务。共享文件可供其他agent下次接手读取，不声称对方已经读取或实时同步。

## 2026-10-19 22:43 UTC：MT v2 阶段 1 主训练已启动

1. **代码与预检**：MT v2 build 工作流（wf_d1a45c40）的 build 代理完成了全部 CPU 测试，并完成了 GPU 预检。结果见 evaluation/mt_v2_20261019/reports 和本地 multitask_v2_20261019/。
   - 本次运行使用的文件：train_mt_v2.py 55e88a16…、mt_phase.py 4e799428…、launch_mt2.sh 932d5a52…、run_mt2.sh 91279038…。
   - 预检 A（GPU0–3，带 events）：1.229 s/step，显存峰值 54.2 GiB；float32 精确性检查梯度差 6.2e-6。
   - 预检 B（GPU4，K=4）：4.743 s/step。
   - 两个审查代理和工作流的 preflight 阶段因会话额度中断没有跑完。启动后另开只读 CPU 审查（wf_ebb43fb4），审查期间训练照跑；发现 blocker 再决定是否停训。
2. **启动命令**：`launch_mt2.sh main1 2026-10-20T18:00:00+00:00 --est 1.30`，对应 systemd 单元 tower-mt2-main1。
   - 配置：GPU0,1,2,3，K=1，--phase-input events，38,400 步，peak lr 2e-5，cosine 降到 2e-6，warmup 100，按窗口比例采样，batch 32，seed 42；每 2000 步做一次验证；每 5000 步存一次可续训检查点，保留最近 2 个。
   - 运行目录：comparison_mt/runs/pi05mt2_t123_events_s42_stage1_20261019。
3. **早期状态**：
   - loss：step 1 为 0.171，step 2 为 0.129，step 100 为 0.0131。step 100 时 grad_norm 0.143、lr 1.98e-5。
   - 速度：1.318 s/step，阶段 1 约需 14.1 h，加上验证和存盘，预计 10-20 13:30–14:30 UTC 结束。
   - 显存：GPU0–3 各约 89 GB，利用率 100%。
   - config.json 记录了 phase_input=events 和 phase_constants。
4. **后续安排**：
   - 阶段 2（main2）在阶段 1 跑满 38,400 步后，从阶段 1 的 final params 继续。
   - 对照组（control）按用户 10-19 的决定，等 GPU4 上的精度训练（E6、AUX）跑完再启动。build 代理建议把对照组改到主训练结束后在 4 卡上跑，约 20 h，单卡则要 76 h，待用户定。
   - MT v2 预检已结束，GPU4 已交给精度工作：创建了 GPU4_OPEN 标记。

## 2026-10-19 22:52 UTC：精度第一批训练直接开跑（用户：“别冒烟测试了，直接开始跑”）

1. **精度工作流**：wcb2mztxg 已停止，不再做冒烟测试，并删除了 GPU4_OPEN 标记。
   - 停止前，E6 的门控预检在 GPU4 上已跑完（22:49–22:51 UTC）：e1ref 第 1 步 loss 为 0.000263832276687026，与 E1 逐位相同；e6 数据 3 步，loss 有限。
2. **E6 已启动**（systemd 单元 tower-prec-e6，GPU4）：
   - 运行 pi05v6_G_events_relabel_s42_cont7500_lr5e6_20261019：E1 配方，从 G42@15000 起，data seed 42，7500 步，lr 5e-6，训练数据为 prepared_relabel_v6。
   - 第 1/2 步 loss 为 0.000252349 / 0.002543733，与预检逐位一致。
   - 预计约 2.5 h 完成。
   - **预注册的配对回放预检 P1 未过**（0.792 mm，阈值 0.7 mm）；P2–P4 通过。改写后第一块的落点误差中位数从 4.28 mm 降到 0.67 mm，标签本身精确（差 0.024 mm）。按用户“直接开始跑”的指示，越过 P1 门槛启动训练。
   - 因 run_e6.sh 的 train 模式只接受 GPU0–3，这次用等价的 systemd-run 命令在 GPU4 启动，GPU4 用于精度训练已获用户批准。
3. **AUX-src 排队**（systemd 单元 tower-prec-aux，脚本 aux/queue_aux_after_e6.sh）：
   - E6 结束且 GPU4 空闲后，自动在 GPU4 上启动 aux_src_bauto_s42_g42at15000_cont7500_lr5e6_20261019：E1 配方加 AUX-src，beta 自动，ratio target 0.35。
   - 第 1 步 loss 与 E1 相对差超过 2e-2 时自动中止。
   - AUX 的 CPU 测试全部通过；GPU 冒烟测试没有做完，按用户指示跳过。
4. **E5 离线门槛结果**（GPU5，在用卡规则调整前跑完）：
   - zero1 未过：与 128 次采样平均的距离，松手窗口 7.25 mm、抓取窗口 5.16 mm，门槛 0.5 mm；事件一致率 72.9%，门槛 95%。
   - mean8 与 128 次采样平均的距离：中位数 0.94 / 0.56 mm。
   - 结论：零噪声一步推理本身有偏差。E5 改用 mean8，下一步把它改成固定随机数的确定性版本。
5. **MT v2 对照组**：GPU4 上的 E6、AUX 跑完后再定（单卡约 76 h，或等主训练结束后用 4 卡约 20 h）。

## 2026-10-19 23:0x UTC：AutoDL 用途（用户决定）

- AutoDL 的两张 RTX PRO 6000 留给用户自己做仿真造数据，以及之后的 RL 训练，不放 openpi/JAX 训练。
- v007 闭环评测仍在 AutoDL 上运行（Isaac 渲染只能用 RTX 卡），最多同时 1–2 个 Isaac 进程；用户的造数据或 RL 在跑时，评测让路。
- 精度实验和 MT v2 的训练都只用阿里云的 GPU0–4。

## 2026-10-19 23:3x UTC：MT v2 启动后复核（wf_ebb43fb4，只读、只用 CPU）

1. **结论**：两个审查都认为 main1 应继续跑，没有 blocker。
2. **counters-leakage-serving**：
   - 独立实现的计数器在 331 条示范、327,919 帧上与训练器逐行一致。
   - 在 20,641 个截断点上做未来信息干扰检验，0 失败。
   - 经过反归一化、裁剪和 EpisodeHistory 的服务路径回放，三种执行节奏共约 39 万次请求，0 异常。
   - token 绝对上界 120（< 128）。
   - **major**：v2 的服务端还不存在。现有 serve_mt.py 没有计数器特征，状态只补 14 个零，所有连接共用一个 candidate。v2 模型上线前必须新写 serve_mt2.py，参照 pi05_v3_candidate 的写法，并核对 phase_constants 和 mt_phase 的 sha。
   - **minor**：阶段 2 只核对计数器常量，不核对 mt_phase.py 的 sha，启动 main2 前要手动核对。
3. **parallelism-numerics-schedule**：
   - 学习率调度与 optax 独立计算逐点一致。
   - 数据并行下 loss 和梯度都是全局量；随机数和采样都按全局 batch 生成，各卡不会重复取同一批数据。
   - step 2000 验证 nmse 0.00666；作为对照，旧版 train_mt.py 在 8000 步时为 0.0103。显存峰值 53 GiB。
   - **阶段 1 预计 10-20 约 12:55 UTC（美东 08:55）完成。**
   - **minor**：
     - stage 2 的 --init-params 不核对 stage 1 是否跑满。
     - --resume 前需要先 systemctl reset-failed。
     - main2 应使用 --est 1.35。
   - **info**：建议对照组改在 main 结束后用 GPU0–3、K=1 跑，约 21 h，代码路径和舍入与 main 一致，配对比较更干净；是否这样做由用户决定。
4. **启动 main2 前的检查清单**：
   - stage 1 跑满 38,400 步，且没有提前停止；
   - checkpoints/38400/params 存在；
   - mt_phase.py 的 sha 等于 4e799428…；
   - 使用 --est 1.35。

## 2026-10-19 23:42 UTC：E5 的 v007 评测轮已启动（E1，本地复刻，不是官方成绩）

- **由谁启动**：脚本由后台代理（wf_a978e212）准备；代理写服务器时被权限拦下，没有生效，所以改由主会话审阅后部署。
  - Aliyun：evaluation/precision_20261019/e5/v007/queue_aliyun_e5v007.sh，以 systemd 单元 tower-eval-e5v007-queue 运行，自管两个单元：tunnel 和 e1mean8 / e1sample10。
  - AutoDL：precision_20261019/e5_v007/queue_autodl_e5v007.sh（nohup 运行），配套 greeting_probe.py。
- **服务**：v007-e5-e1-mean8，127.0.0.1:9281，GPU7，MEM .22，identity 8236008317420458。23:43:27 READY，greeting 校验通过。隧道把 AutoDL 的 18810/18811 转到 9281/9282。
- **链 1（mean8）**：
  - 开发集 dev_E1_mean8_s42：21 个场景。
  - v007 标称场景：cl_E1_mean8_official_s0 / _s42 / _s43。
  - 23:43 起已开始，最多同时 2 个 Isaac 进程；AutoDL 上出现别人的任务时自动减为 1 个。
- **链 2（sample10，即现部署方式）**：
  - 开发集 dev_E1_sample10_s42。
  - v007 标称场景：cl_E1_camfix_official_s44 / _s45 / _s46。
  - 链 1 写出 CHAIN1_DONE 后，自动换成 sample10 服务开跑。
- **预计完成**：链 1 约 02:50 UTC（美东 22:50）；链 2 约 05:30 UTC（美东 01:30）。

## 2026-10-20 00:25 UTC：Claude 校对 Codex 的 Isaac 场景与 RLinf 工作（只读）

- **范围**：用户要求“先校对”。工作流 wf_add74356 从四个视角只读审查：RLinf 数值、RLinf 接口与 RL 就绪度、Isaac 场景与渲染、跨会话一致性。报告见 docs/collaboration/evidence/claude_proofread_isaac_rlinf_20261020.md。
- **已核实**：
  - MT30000 的 51 个源参数转为 667 个张量，共 3,353,433,872 个元素，逐位一致。
  - GELU 差异属实：OpenPI JAX 用 tanh 近似，RLinf 用精确 GELU。
  - FP32 等价成立：4 个 fixture（各跑 1 步和 10 步）加 7 个真实观测，最坏误差约 5e-7 rad。
  - 证据哈希：37/37、31/31、42/42 全部通过。
  - 冻结 v007 的 6 个文件，以及 devset 的 e96fb204…（33/33），都没有改动。
  - 渲染误差数值能复现。
- **主要修正**：
  - **R1 BF16 门槛未校准**：用已有 fixture 只读重算，JAX BF16 与 JAX FP32 在 10 步时相差 2.07–3.62 mrad，1 步时 8.2–18.6 mrad。生产精度本身就过不了 0.001 rad 的门槛。
  - **R2 GELU 补丁**：开启 torch.compile（上游默认）时会失效；在 Ray worker 中也不生效。
  - **R3 RL 采样路径未验证**：flow-SDE 与 log-prob 没有测过；action_env_dim 16 与 18 混用；Task3-2 没有 log-prob 掩码。
  - **R4 没有回到部署的路径**：缺少 PyTorch 转回 Orbax/JAX 的通道。
  - **R5 适配器只支持 MT30000**：它在 Task3-2 上的 v007 PSR@5 只有 0.07。
  - **R6 v007 缺 RL 环境语义**：不能单独 reset，只有终局评分，131 个 chunk 会丢掉最后 4 步，截断被当作终止处理。
  - **R7 吞吐受渲染限制**：每个 Isaac 进程每小时约 10–13 个 episode。
  - **R8 缺训练准备**：还没有 train_rand 场景清单，也没有特权 critic。
  - **I1 侧面明暗分区**：只重新绑定原材质也能消除。“重建网络”是充分条件，但没有证明是必要条件。
  - **I2 渲染方案未定**：造数据和 RL 用哪种渲染还没决定。
  - **I3 碰撞网格**：rebuild 重新绑定了碰撞网格的子面，物理不变只在静态条件下得到验证。
  - **C1 AGENTS 的 GPU 条款**过时且自相矛盾。
  - **C2 isaac.lock 不再代表独占 AutoDL**：Claude 的标称评测不经过这把锁。
- **违规自报**：校对子代理误写了 Aliyun 的 /dev/shm/.nonexistent_never（1605 B，内容是 MT30000 检查点的文件清单）。主会话核对后已删除。
- **待用户决定**：BF16 门槛方案、RL 起点模型、部署路线、造数据和 RL 用哪种渲染、AutoDL 的时间分配、RL 评测口径、GPU 表与共享启动器由谁改。

## 2026-10-20 00:4x UTC：用户修订 AGENTS 例外第 4 条（引用组委会说明）

- **用户原话**：“AGENTS.md 第 4 条明确禁止用官网录像和成绩反推场景参数。这个是可以的 不要明文暴露策略即可 来自组委会的说明”。
- **修订内容**：官网评测的录像和成绩可以用于：
  - 校准本地仿真；
  - 诊断失败；
  - 指导数据生成。
- **保留条件**：“不要明文暴露策略”。Claude 的理解是：交付的策略不得写入针对具体测试用例的显式逻辑。该理解待用户确认。
- **其余约束不变**：冻结 v007、不读 test、交付的策略只读官方观测、申报义务。
- 原文已在 AGENTS.md 末尾的“修订：官网录像与成绩的使用”一节中标注。

## 2026-10-20 01:46–02:45 UTC：渲染与 RL 路线决定；D1 代码与首批物理验证（RL/环境会话）

- **用户决定**
  - 01:46，原话“不需要对比了 直接用这个就行”：造数据和 RL 采用 `rebuilt_wood_ao_off_preview_v1`。冻结 v007 评测环境不变。
  - 01:5x，原话“选B，D1现在开工写代码”：截止前 AutoDL 主要用于 D1 教师示范。F1 在 10-24 前过门槛，就做一轮 DAgger。RLinf PPO 不进入本次交付路径。
  - 两项决定已登记在 docs/COLLABORATION.md 和 claude-main 任务记录。
- **代码**：`sim_datagen_20261020/`，远程同名新目录。冻结 v007、devset、RLinf 未改。
  - `kin_np.py` / `export_chain.py`：纯 numpy 后臂运动学，与 MuJoCo 代理（scene.mjb f283cf93）在 2000 组构型上误差 1e-15，IK 往返 300/300。
  - `make_templates.py`：从 40 条 train 示范提取模板，validation/test 一打开就报错。示范统计：
    - 抓取在夹爪坐标系中对中，误差 0.008 mm；世界系 y 向约 −3.5 mm 的偏差来自夹爪约 5.4° 的倾斜。
    - 命令与实际位置差 15–30 mm（重力下垂补偿），示范之间的 sd 只有 0.1–2 mm。
    - 第一块松手前偏差 (2.0, 3.1) mm。
    - 示范在离塔面 9–12 mm 处松手。
  - `scenes_rand.py` / `freeze_train_rand.py`：train_rand_v1 生成 320 个候选，种子 920000+，只用 train 底座，复用 devset 生成器的扰动和几何检查。Isaac 沉降检查 319/320 通过，已冻结 319 个场景，MANIFEST sha 0f441f71。
  - `teacher.py`：示范模板加关节修正。抓取对准实测木块，运送开始时登记在手位姿，放置到 goal。闭合前保留抓取门控。
    - 放置前门控已关闭：试跑中它因运送末端跟踪滞后，预测误差约 3 mm，反而把落点推偏。
    - 新增 `resume`/`label_chunk`，供 DAgger 从任意状态接手。
  - `v007_gen.py` / `run_gen.sh`：settle、teach（pass1 纯物理）、replay（加 `--images 5hz` 即 pass2 渲染）、student（DAgger rollout）。run_gen.sh 用自己的 datagen.lock，纯物理作业可与评测并行，渲染作业在已有 ≥2 个 GPU 进程时拒绝。
  - `dagger_label.py`、`prepare_gen.py`、`train_d1.py`：E1 配方，demo 与生成数据按窗口比例混合，DAgger 用块标签。已写，未运行。
- **验证**
  - CPU 运动学单测（320 场景）：理想条件下落点误差 ≤0.003 mm；加 2 mm 级关节误差时 ≤0.70 mm。
  - DAgger 接手测试（687 个状态）：中位标签误差 0–0.013 rad，运送段 p95 0.11 rad。
  - **I3 物理 A/B（8 场景，AutoDL 纯物理）**：重建材质下重放，以及原材质跨进程重放，都与原运行逐位一致，木块偏差 0.0 mm。重建材质不影响物理，确定性成立。
  - **教师 pass1 试跑（16 场景，放置门控关闭）**：
    - 16/16 任务成功，0 次扰动其他木块。
    - 两块 xy 都 ≤2 mm 的保留率为 11/16。
    - 第一块 xy 中位 0.47 mm、最大 1.24 mm；第二块中位 1.53 mm、最大 3.36 mm。
    - 吞吐约 128 条/小时/进程。
- **运行中**：AutoDL `runs/d1v1_pass1`，319 场景纯物理 pass1，单进程，02:41 UTC 起，预计约 05:15 结束。不渲染，E5 评测进程未受影响。
- **待批准**：DART 噪声（默认关）；生成数据从 AutoDL 回传到 Aliyun 用于训练；pass2 渲染生成正式训练数据。
- 以上均为本地 v007 复刻结果，不是官方成绩。

## 2026-10-20 08:3x UTC：E6/AUX 训练完成、E5 评测结果、E6/AUX 评测已排队

1. **E6 训练完成**（tower-prec-e6）：7500 步，final val 0.000567，run 为 comparison/runs/pi05v6_G_events_relabel_s42_cont7500_lr5e6_20261019。
2. **AUX-src 训练完成**（tower-prec-aux）：7500 步，用时 14,640 s；final val 0.000852。
   - 第 2500 步门槛通过：head R²_y 0.543，只用状态的 ridge 为 −0.043，要求 0.3。
   - 第 7500 步：val R²_y 0.800，R²_x 0.505，RMSE_y 0.75 mm。
   - 第 1 步 action loss 与 E1 相对差 1.4e-3，不是逐位相同，但在 2e-2 容差内。
   - run 在 evaluation/precision_20261019/aux/runs/，并在 comparison/runs/ 下建了同名链接，供 serve_v6 加载。
3. **E5 的 v007 结果**（E1；本地复刻，不是官方成绩）：
   - 标称场景，同样的种子 0/42/43：
     - sample10：PSR5 22/42，TSR 4/21；
     - **mean8：PSR5 31/42，TSR 10/21**；第一块 xy 中位 3.3–3.7 mm，sample10 为 4.8–6.9 mm。
   - sample10 另跑种子 44–46：PSR5 27/42，TSR 10/21，说明种子之间波动很大。
   - 姿态开发集（种子 42，21 个场景）：mean8 PSR5 18/42，sample10 16/42。
     - 其中 shifted 类只有 4/14 和 3/14，PSR10 都是 9/14。源堆整体平移是主要弱点。
4. **E6/AUX 评测已排队**（mean8，GPU7 余量，隧道端口 18812/18813 → 9283/9284）：
   - 服务：v007-e6-mean8（identity 5cd51ba2…）已就绪；AUX 服务在链 1 完成后自动启动。
   - 结果标签：
     - 开发集：dev_E6_mean8_s42、dev_AUX_mean8_s42；
     - v007 标称：cl_E6_mean8_official_s0/42/43、cl_AUX_mean8_official_s0/42/43。
   - **目前暂停**：AutoDL 上用户的渲染占着 2 个 GPU 进程（foreign=2），按规则不启动新的 Isaac；渲染结束后自动开始。
5. **新任务**：用户希望用 E1 的做法，把底座换成 MolmoAct2。可行性调研 workflow（wf_df33872c）进行中。

## 2026-10-20 09:0x UTC：MolmoAct2 版 E1（用户批准“快速开始”）

1. **调研**（wf_df33872c；paper、ours 两路已完成，code 和汇总进行中）：
   - **模型**：MolmoAct2 约 5.4B 参数，HF 上为 F32、约 22 GB。VLM 为 Qwen3-4B + SigLIP2，后接 621M 的 flow matching 动作专家。
   - **格式限制**：动作维度 ≤ 32，horizon ≤ 30；状态作为离散 token 输入；支持多视角，图像 378×378。
   - **框架与许可**：PyTorch / LeRobot，lerobot 0.6.1 自带 molmoact2 extra，要求 Python ≥ 3.12；Apache-2.0。
   - **微调建议**：官方建议示范 < 200 条时 VLM 用 LoRA、动作专家全量训练。全量微调约需 87 GB 以上，单张 H20 装不下。
   - **网络**：阿里云可以通过 hf-mirror.com 下载，huggingface.co 本身不通。
2. **用户批准**：在 /nvme4 建新环境、通过 hf-mirror 下载 MolmoAct2 权重和 FAST tokenizer、使用 GPU4。
3. **构建并启动**（wf_0ac046e8，进行中），工作目录 B/molmoact2_20261020/：
   - 环境：Python 3.12 venv，lerobot[molmoact2]==0.6.1；
   - 数据：LeRobot v3.0 数据集，与 E1 的 3 路相机和 10 Hz 时间网格一致；状态为后臂 8 维加 2 个计数器，动作为后臂 8 维；指令用官方 serving 的那句；
   - 服务：serve_molmo.py，实现 tower-infer-v1，带 camfix、计数器和 done-hold 100；
   - 训练：GPU4 上做 LoRA 加完整动作专家的微调，总样本量与 E1 相同（18 万），batch 16 时为 11,250 步，systemd 单元 tower-molmo-e1；
   - 训练期间做只读审查。
4. GPU4 原定给 MT v2 对照组。如果 MolmoAct2 占用 GPU4，对照组顺延，或在主训练结束后放到 GPU0–3。

## 2026-10-20 09:2x UTC：MolmoAct2 可行性调研完成；按复核修正后继续搭建

1. **调研结论**（wf_df33872c；全文见 MOLMOACT2_FEASIBILITY_20261020.md，内含汇总与对抗审查）：可做，但有风险。
   - 没有证据表明它在约 40 条示范上能胜过 pi0.5：论文的优势都来自大数据量。
   - 技术栈要整体换成 PyTorch/LeRobot。
   - 单卡放不下 fp32 主权重的全量微调。
2. **复核指出的关键问题**，已写入搭建工作流的提示词，并覆盖原先的要求：
   - lerobot 0.6.1 的默认值是全量微调（enable_lora_vlm=False）、decay_steps 100k、model_dtype bf16。所有相关参数都要显式设置。
   - **纯 bf16 主权重会把 lr 1e-5 量级的更新舍入掉**，造成“看起来不行”的假阴性。可训练参数必须用 fp32，计算用 bf16 autocast；冒烟时要统计更新一步后完全没变的参数比例。
   - cosine 衰减跨度要等于总步数。
   - 打开训练期图像增强，对齐 E1。
   - 两个计数器用恒等归一化。
   - 服务端默认用 mean8 推理。
   - 之后的对照基线为 E1 mean8（PSR5 31/42）。
3. **搭建工作流**（wf_0ac046e8）：在 Env 阶段停下修改提示词后恢复，已下载的约 13 GB 权重和部分环境保留复用。

## 2026-10-20 11:3x UTC：MolmoAct2-E1 已在 GPU4 开训；MT v2 阶段 2 自动接力已排好

1. **搭建工作流 wf_0ac046e8 完成**，四个阶段均无 blocker：环境、数据、服务、启动，另加一次复核。工作目录 W=B/molmoact2_20261020。
   - **环境**：Python 3.12.15，lerobot[molmoact2,training]==0.6.1，torch 2.11.0+cu128，transformers 5.5.4，peft 0.21.2；锁定文件 requirements.lock.txt。
     - 权重：allenai/MolmoAct2@e432d85f，FAST-Tokenizer@d45593b4，共 21.78 GB，与 LFS 的 sha 一致。
     - GPU4 实测：bf16 推理单样本 185 ms，mean8 约 0.7–0.8 s。
   - **数据**：W/data/task32_e1 共 40 条、23,573 帧，W/data/task32_e1_val 共 7 条。
     - 3 路相机，原生 640×480，PNG 无损；state 10 维（qpos[8:16] + 2 个计数器）；action 8 维（leader/qpos[8:16]）；10 Hz 网格与 E1 相同。
     - 指令使用官方 track 的那句。q01/q99 采用与 E1 完全一致的值，计数器采用恒等归一化。
     - test 一条都没有打开；40 条训练数据与 E1 的 prepared 数据逐位相同。
   - **服务**：W/serve/serve_molmo.py（b3a2288d），实现 tower-infer-v1，带 camfix、计数器和 hold100。
     - 默认 mean8，另有 sample；精度可选 bf16 / fp32-amp / fp32。identity 覆盖检查点、代码和设置。
     - 左臂发训练中的常量指令。
   - **训练**：systemd 单元 tower-molmo-e1，GPU4，2026-10-20 10:48:34Z 启动。
     - 方式：LoRA r64（LLM、ViT、connector）+ 完整动作专家，共 7.27 亿可训练参数。
     - **精度**：fp32 权重 + bf16 autocast，已在运行中实测；动作专家单步“完全没变”的参数比例为 1e-4。
     - 优化：所有参数组 lr 5e-5（0.6.1 在 LoRA 模式下写死），cosine 衰减跨度 6000 步，warmup 200。
     - 数据侧：E1 风格的数据增强（只对 left_back 做裁剪和旋转，三路都做颜色抖动）；drop_n_last_frames=15，与 E1 的 22,973 个窗口一致；action 的 q01/q99 改为训练集 min/max，因此不会被 clamp 截断。
     - **步数缩减**：实测 6.05 s/step（batch 16），所以步数从 11,250 降到 6,000，即 9.6 万样本，相当于 E1 的 53%。预计 20:56Z（美东 16:56）完成。检查点在 2000 / 4000 / 6000 步。
   - **复核要求在评测前完成**：
     - 评测用 fp32-amp 精度，与训练一致；
     - 先用检查点 2000 做验证集回放，确认训练和服务两端一致；
     - 事先登记机理指标，种子 0 不参与挑选；
     - 不劣于 E1 mean8（31/42，允许 −2）。
2. **MT v2 阶段 2 自动接力**（systemd 单元 tower-mt2-queue-main2）：
   - 等 main1 结束后逐项核对：complete.ok、38,400 步、没有提前停止、checkpoints/38400/params 存在、mt_phase sha 为 4e799428（已核对一致）、GPU0–3 空闲。
   - 全部通过后执行 `launch_mt2.sh main2 2026-10-21T06:00Z --est 1.35`。
   - 日志：evaluation/mt_v2_20261019/logs/queue_main2.log。
3. **E6/AUX 的 v007 评测**：仍在等待。用户在 AutoDL 上的渲染占着两张卡（foreign=2）。

## 2026-10-20 16:3x UTC：MT v2 阶段 1 结果；评测准备与精度第 2 批（用户决定）

1. **MT v2 阶段 1 完成**（12:36Z）：complete.ok，38,400 步，schedule_completed，lr 降到 2e-6，best=final=38400。
   - full mean normalized active MSE 为 0.00133（MT v1 为 0.00351）。
   - 各任务验证集 active joint RMSE（v1 → v2）：

     | 任务 | v1 | v2 |
     |---|---|---|
     | task1-2 | 0.0125 | 0.0064 |
     | task1-3 | 0.0183 | 0.0047 |
     | task2-2 | 0.0077 | 0.0042 |
     | task2-3 | 0.0099 | 0.0028 |
     | task3-2 | 0.0127 | 0.0066 |
     | task3-3 | 0.0196 | 0.0098 |

   - 自动接力的检查清单全部通过，12:36:47Z 启动 main2（tower-mt2-main2）。16:26Z 时在第 8,350 / 19,200 步，1.29 s/step，预计约 19:45Z 结束。
2. **用户决定**：
   - 开始做评测准备。
   - **GPU0–3 在 MT v2 结束后暂定给精度第 2 批**。对照组顺延，以后再定。
3. **准备工作流**（wf_d07c8dc9，只准备不启动），四路并行：
   - MT v2 的 serve_mt2.py，加上它的 v007 评测链；
   - MolmoAct2：用检查点 002000 做训练端和服务端的一致性核对，加上它的 v007 评测链，并写好预登记；
   - 精度第 2 批的 4 个训练脚本和排队脚本：
     - (a) E6+AUX 合并；
     - (b) E1 孪生，seed 43；
     - (c) AUX 用更高的 β；
     - (d) E4-PC，前提是注意力 census 支持，否则换成 E6 孪生；
   - 写一份 E6/AUX 对比 E1 mean8 的分析脚本。

   测试只用 GPU7 余量（gpu7b.lock）。不碰 GPU5，那是另一个会话的 F1 训练，17:30Z 开始。
4. **E6 的 v007 评测**：15:55Z 用户的渲染结束后开始。cl_E6_mean8_official_s42 正在跑，AUX 排在其后。

## 2026-10-20 17:21 UTC：D1 v1 数据完成，F1 在 GPU5 开训（RL/环境会话）

- **GPU5 让给 F1**：约 03:00 UTC 应用户指令停掉了 GPU5 上的官方 Task1–3 端点（tower-task123-mt-camfix），GPU5 改给 F1 用。端点恢复前不要提交 Task1–3 官网评测；恢复命令见 claude-main 任务记录。
- **D1 pass1**：319 场景，264 条合格（83%）。
- **D1 pass2**：rebuilt profile，三路相机，2.5 Hz。
  - GPU0 一半回放 132/132 条与 pass1 逐位一致。
  - GPU1 那一半起初回放 GPU0 上的 pass1 结果，轨迹偏离 0.3–2.8 mm：PhysX 的复现只在同一块 GPU 上成立。偏离的条目都被丢弃。随后改在 GPU1 上本卡 teach+render。同一进程内的回放大多不逐位一致，数据按 pass2 的状态重新判分，所以自洽。
  - 共得到 253 条带图示范。
- **prepared_d1_v1**：
  - 253 条，154k 帧，38.6k 个图像窗口起点。
  - G2 PASS，33/33 条 nominal_exact 的帧 0 三路相关系数 ≥0.995。
  - 状态超出 E1 归一化范围的帧平均约 20%，按维度看是 1–4%，最大 |z| 约 1.2。
- **3 步训练检查**（06:19 UTC）：通过，峰值显存 57 GB，约 1.2 s/step。
- **F1**：`pi05v3_F1_d1v1_s42_cont7500_lr5e6_20261020`，17:20:58 UTC 在 GPU5 开训。
  - 配方与 E1 相同：G42@15000，种子 42，7500 步，lr 5e-6，events。
  - 混合：示范窗口 ×2，D1 实际占 45%。
  - 预计约 20:00 UTC 训完，之后按 E5 方式与 E1、E6 做 v007 配对评测。
- 以上都是本地结果，不是官方成绩。

## 2026-10-20 17:5x UTC：用户决定；精度第 2 批排队；三个官方评测接口已启动

1. **用户决定**（AskUserQuestion）：
   - auxr07 按比例 0.7 跑，记为超出方案范围（0.2–0.5）的探索实验；
   - **种子 0 不参与任何判定，否决条件也只用种子 42/43**（E1 mean8 在 42/43 上为 21/28）；
   - MolmoAct2 训完后，在 GPU4 上起它的 v007 评测服务，按 PREREG 的规则判（只算种子 42/43）；
   - AutoDL 评测顺序：E6/AUX → MT v2 → MolmoAct2 → 精度第 2 批；
   - 用户要求：本地评测开始前尽快给官方评测接口，效率优先，不做过量的保护性测试。
2. **精度第 2 批排队**：systemd 单元 tower-prec-b2-queue，17:45Z 启动，35/35 项启动器测试通过。
   - 等 tower-mt2-main2 完成且 complete.json 通过检查后，在 GPU0–3 上启动四个单元：
     - auxe6：E6 + AUX；
     - e1twin：data seed 43；
     - auxr07：β 为参考值的 2 倍，约合比例 0.7；
     - e6s43。
   - E4-PC 不训：census 显示 E1 在 approach 段对相机的注意力占比 0.185，place 段 0.169，approach 更高，14/14 对一致。
3. **准备工作流**（wf_d07c8dc9）：
   - **serve_mt2.py**：counter replay 66 万次请求逐位一致；与 trainer 的 parity 为 0.0；协议测试全部通过；mean8 延迟约 378 ms。
   - **MolmoAct2**：检查点 002000 的 parity gate 通过（nmse 0.00223，base 为 0.171）；评测精度定为 fp32-amp；PREREG.md 已写好。
   - **端口冲突已修正**：MOLMO 隧道改用 18818，因为 18816 已被另一会话的 F1 评测占用；MT2 隧道不再转发 9286，那是 F1 的评测服务。
   - **E6 部分结果**（种子 42）：第一块的 y 偏差已经消除（+3.06 → +0.07 mm，7/7 个场景一致）。但第一块的 3D 误差没有下降：原本就居中的场景被统一挪过了头。PSR5 为 10/14，与 E1 相同。
   - 审查记录：10-19 的审查脚本 rv_counters.py 遍历过多任务 test 划分的 48 条（只读）；train_mt_v2 的 MTData 和 comparison_pi05 的 Data 会把 test 数组读进内存，但不参与 loss。均为已有情况，如实记录。
4. **官方评测接口**（serve_v6，mean8，hold100，camfix，只监听 localhost）。启动脚本 deployment/task32_v6_20261020/run_serve6_prod.sh；三个均为 systemd 单元，Restart=on-failure：

   | 单元 | 位置 | 策略 | identity |
   |---|---|---|---|
   | tower-task32-v6-e1m8 | GPU6:9214 | task32-pi05-E1cont7500-mean8-hold100-camfix-v1 | 8236008317420458…，与 v007 E1 mean8 评测时完全相同 |
   | tower-task32-v6-auxm8 | GPU6:9216 | task32-pi05-AUXsrc-mean8-hold100-camfix-v1 | ebca0c5f… |
   | tower-task32-v6-e6m8 | GPU7:9215 | task32-pi05-E6relabel-mean8-hold100-camfix-v1 | 5cd51ba2…，与 v007 E6 评测相同 |

   - 显存：GPU6 92.6/97.9 GB，GPU7 68 GB。
   - 路由脚本 deployment/task32_v6_20261020/enable_public_route_v6.py：从 v4 复制，pin 的 identity 从各自的冻结 manifest 读取。由用户本人运行，每次运行会重启网关。
   - 我方后续的只读检查被权限分类器以“Production Deploy”为由拦截，未绕过；协议自检没有做（用户要求效率优先，官网 Check 会做一次）。
