# π0.5 全量微调：独立可行性实验

## 最新：独立离线与接口验收已完成

2026-10-12 12:57:41 America/New_York：step1750 checkpoint通过49文件哈希、严格全参数恢复、112窗口指标完全复现、448窗口验证、512窗口旧测试回归、5条件输入扰动和localhost WebSocket验收。一键任务success/exit0，随后CPU从8组保存预测独立复算通过。最终目录comparison/full_ft_acceptance/20261012T165517_024248201；本机pi05_full_acceptance_results。

扩大验证关节RMSE0.0227669682rad、夹爪MAE0.0007472751、共同MSE0.0046222401；旧测试回归0.0232868381rad、0.0007443939、0.0045867162。关节误差优于本次旧LoRA和ACT代表，但共同MSE略差于ACT；相对ACT的episode bootstrap区间跨0，夹爪平方误差更大，不能宣称全面胜出。建议保留全量π0.5与冻结ACT两个候选。

接口与离线动作最大差0；100次计时请求localhost往返p50约77.15ms、p95约78.68ms，活跃显存无增长。没有官网提交、闭环成功率或新模型公网部署，没有新增训练。详见PI05_FULL_ACCEPTANCE_REPORT.md、PI05_FULL_ACCEPTANCE_GUIDE.md与PI05_FULL_ACCEPTANCE_DIAGRAM.mmd。以下内容为训练完成时的历史状态，其中“尚未评估”描述不再代表最新状态。

用户于 2026-10-12 明确授权由 sub agent 启动全量微调。沿用仅离线、不购买资源、不上传第三方、不提交官网、最多两张卡独立实验的边界；本轮只使用 GPU0 的一张 H20。

## 当前状态

2026-10-12 15:27:02 UTC 完成核验：正式训练已成功完成2000步；训练与TensorBoard同步服务均success/exit0、inactive，GPU计算进程为空。总用时2702.18秒（约45.0分钟，包含初始化、编译、验证和保存），实际分配峰值53.20 GiB。

| 固定112窗口验证 | 最佳step1750（实际保留） | 末步2000 |
|---|---:|---:|
| 活动关节RMSE（rad） | 0.0216180645 | 0.0231504738 |
| 夹爪MAE | 0.0004179818 | 0.0005304658 |
| normalized_active_mse | 0.0036871454 | 0.0043401592 |
| 前250步训练loss均值 | 0.0028408297 | 0.0023011110 |

末步即时训练loss为0.0013912583。末阶段训练loss下降，但验证误差未优于1750，因此保留1750而不是最后一步；这还不足以单独断言已过拟合，不能按训练loss选择模型。

最佳checkpoint实际位于comparison/runs/pi05_full_s42_20261012/checkpoints/1750，包含参数与优化器状态。TensorBoard cursor与实际scalars末点均到2000。完成文件complete.json已经写出；没有启动额外训练、稠密验证、测试集评估或闭环评估。

15:29:23 UTC文件验收通过：CPU-only Orbax metadata可读取，参数树51个数组、共3,353,433,872元素；优化器/训练状态树105个数组。全部checkpoint文件逐一读取并记录SHA256，共32,273,801,083 bytes，清单在pi05_full_results/completion_audit.json及服务器run同名文件。该验收未把全部张量恢复进模型，也没有推理；证明元数据可读、文件可读取和保存哈希基线，不替代后续模型恢复及推理检查。

以下为15:21:47 UTC历史快照：当时正式训练仍正常运行（systemd active/running，PID3460874），已记录step1775/2000，约89%。GPU0利用率100%，其余七卡空闲；nvidia-smi约88 GiB为预分配。

最新即时 loss（step1775）0.00113920；最近验证点 step1750 的前250步平均训练 loss 为 0.00284083。当前最佳 checkpoint 是 step1750：固定112验证窗口的关节 RMSE 0.0216181 rad、夹爪 MAE 0.000417982、normalized_active_mse 0.00368715。按近阶段约1.20秒/步估计，剩余训练及末次验证/保存约5分钟；这是估计，不是完成承诺。

同一112验证窗口对照：旧 LoRA seed42 的最佳step1750分别为0.0279979 rad、0.000631406、0.00618800；当前全量候选分别降低约22.8%、33.8%、40.4%。旧 LoRA seed43 最佳step2000为0.0289752 rad、0.000563410、0.00614875。这里只比较同一组验证指标：全量仅一个种子，学习率/日程不同，还没有本轮稠密验证、保留集回归、扰动和闭环评估，不能断言全量路线普遍胜出。

在该历史快照时尚无complete.json；已由上面的完成核验更新。以下为启动验收历史：

2026-10-12 14:42:26 UTC：正式 batch8 已完成至少两次原生更新，后台训练继续。服务于 14:40:43 UTC 启动，PID 3460874；TensorBoard API 已返回 pi05_full_s42_20261012/tensorboard，首次验证指标成功接入。

正式 step1/step2 loss 分别为 0.0543397963、0.0510008857，梯度范数 1.183584、0.917613。第一次更新的语言主干、动作专家、视觉参数样本均已发生实际变化；冻结参数为 0，全部 3,353,433,872 参数进入优化器。正式 batch8 实际分配峰值 57,120,047,360 bytes（53.20 GiB），未发生 OOM。

首次验证 step1 的活动关节 RMSE 为 0.196993 rad、共同归一化活动动作 MSE 为 0.516810；这是基座刚开始适配的数据点，不是最终性能结论。step1 最佳 checkpoint 已保存；随后按既定验证指标择优替换。

实测模型参数 3,353,433,872，全部可训练，冻结参数 0。原 LoRA 版本包含适配器，参数总量不同。小批量预检 loss 为 0.0802507、0.0469274，全局梯度范数 2.47122、1.23105；视觉、语言主干与动作专家的抽样参数均有非零实际更新。预检实际分配峰值 56,303,128,576 bytes（52.44 GiB）。nvidia-smi 约 88 GiB 为 JAX 90% 预分配，不代表实际峰值使用量。

## 固定实验定义

- 数据：Task3-2 全部 55 条，沿用固定 40/7/8 episode split 和训练集归一化。无 Task3-3 数据加入，无测试集调参。
- 输入：同原 LoRA 的三张 224×224 RGB、当前 18 维状态与任务文本；状态离散 token，最长 128 tokens；原生图像增强。
- 输出和 loss：16×18 未来绝对动作，补齐至 16×32；原生 flow matching，平均全部 32 维，不改既有 loss。
- 模型：官方 pi05_base；gemma_2b + gemma_300m，无 LoRA；freeze_filter=nnx.Nothing，核对全部参数数目。
- 正式 run 计划：pi05_full_s42_20261012，seed42，batch8，2000 步；AdamW，峰值 LR 1e-5，100 步 warmup，cosine 至 1e-6；EMA 关闭。
- 对比限制：旧 LoRA 峰值 LR 5e-5、warmup50，并分阶段延长 cosine。本次不是严格仅改变可训练参数的控制实验，也不等计算预算。以明确的 full FT 起点验证其可行性。
- checkpoint：固定 7×16 验证窗口的共同 normalized_active_mse 最低者；只保留一份最佳完整优化器+参数 checkpoint，不覆盖旧 run。
- 有限截止：2026-10-12 16:45 UTC，另有 systemd 超时；达到 2000 步提前完成，不自动扩大实验。

## 预检与运行路径

入口：comparison_pi05_full.py，复用 comparison_pi05.Data；旧 LoRA 入口不修改。

服务器根目录：/nvme4/tower-challenge-training；比较目录 comparison。

预检服务：tower-pi05-full-preflight-20261012，success/exit0。预检 run：comparison/runs/pi05_full_preflight_s42_20261012；batch2，两步，warmup1，验证原生 loss/梯度与三个主模块实际权重变化。启动命令漏传 --preflight，因此实际还执行了验证和保存一份 step1 checkpoint；保留记录但不作为候选、不用于续训。正式训练重新从基座初始化。

预检编译时 XLA Triton GEMM autotuner 报候选 kernel 与参考结果不符；原生更新仍完成。正式 run 显式设置 XLA_FLAGS=--xla_gpu_enable_triton_gemm=false，避开该 autotuner 路径，并已重新通过正式 batch8 原生更新。正式日志没有对应 autotuner 精度错误；有编译内存 rematerialization 优化未达其目标的提示，但实际更新和采样都成功。它与旧 LoRA 的编译选项不同，完整记录保留。

预检日志：comparison/full_ft/preflight.log。

正式服务：tower-pi05-full-train-20261012；日志 comparison/full_ft/train.log；指标 comparison/runs/pi05_full_s42_20261012/metrics.jsonl；训练进度 progress.jsonl；参数更新验收 parameter_update_audit.json。

TensorBoard 同步服务 tower-pi05-full-tensorboard-20261012 已启动，使用独立 run pi05_full_s42_20261012/tensorboard，原有端口与历史日志保留；首次验证指标已显示。指标在 step1、100、每250步和末步写出；训练控制台与 progress.jsonl 在前两步及每25步更新。

查看后台状态：systemctl status tower-pi05-full-train-20261012。

查看训练日志：tail -n 30 /nvme4/tower-challenge-training/comparison/full_ft/train.log。

完成的判据已满足：正式run出现complete.json，训练服务success/exit0，最佳验证指标与1750 checkpoint一致。只完成本次单seed训练及保存验收，尚未完成更全面的模型比较。

原公网 hold endpoint、VNC :1/:2 与其他实验不修改。接口通过与离线误差均不等于正式仿真成绩。
