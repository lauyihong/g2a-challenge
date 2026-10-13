# 第二轮离线稳健性实验复现说明

本轮沿用第一轮服务器、环境、55条示范、40/7/8 episode划分和训练集归一化。数据准备及依赖版本见REPRODUCE_EXPERIMENTS.md；实验范围和选择规则见OVERNIGHT_PLAN.md。不是官方闭环评测，不得用这些数字表示比赛成功率。

## 路径与环境

在用户服务器shell中，下文`R=/nvme4/tower-challenge-training`、`C=$R/comparison`。PyTorch环境为`$R/.venv/bin/python`，π0.5环境为`$C/vendor/openpi/.venv/bin/python`。官方仓库版本见`$C/sources.json`，实际依赖为requirements-torch.txt及requirements-pi05.txt。没有重新下载示范或上传到第三方。

所有训练脚本从TOWER_DEADLINE读取UTC截止时间，未设置时仍使用第一轮历史截止时间。第二轮固定为2026-10-12T12:26:00+00:00。未来复跑必须使用新run名称和获授权的新截止时间，不覆盖本轮目录；不要直接重启本轮驱动器来生成一套伪独立复现。

## 本轮固定矩阵

| run | 方法 | seed | 训练步数 | batch | 目的 |
|---|---|---:|---:|---:|---|
| act_s44、act_s45 | 冻结ResNet18特征的ACT | 44、45 | 各4000 | 32 | 与已有42/43形成4种子范围 |
| dp_minmax_s43 | 修正版官方UNet DP | 43 | 12000 | 32 | 复现seed42，minmax动作+采样clip |
| act_e2e_s42、act_e2e_s43 | 视觉微调ACT | 42、43 | 各4000 | 32 | 与冻结视觉比较 |
| pi05_lora_s43 | 原生OpenPI π0.5微调 | 43 | 1000 | 8 | 第二独立种子第一阶段 |
| pi05_lora_s43_extended | 从上项最佳checkpoint恢复 | 43 | 总step至2000 | 8 | 恢复优化器与数据随机序列、延长cosine终点 |

π0.5的第二阶段是续训，不是又一个独立seed；报告训练时间时按累积值计一次，不能将父run重复相加。若第一阶段最佳step早于1000，恢复点及总样本访问次数应以config.start_step与complete.json为准。

ACT视觉微调共享三视角ResNet18，ImageNet初始化，BatchNorm运行统计固定、卷积与BN affine参数可训练。视觉学习率1e-5，ACT头1e-4，其他batch、损失、结构、224×224输入和训练数据沿用冻结版本；本轮没有图像增强。初始化视觉网络会消耗PyTorch随机数，因此同seed不是完全相同的dropout随机序列。两种子对照用于观察效果方向，不宣称严格配对的全部随机数控制。

## 命令与后台执行

本轮由run_overnight.py调度，GPU0顺序执行所有PyTorch实验及稠密验证，GPU1执行π0.5两阶段及验证；每lane同时只有一个GPU进程。所有命令及返回码保存在comparison/overnight/torch_status.json、pi_status.json和完成记录中。systemd的tower-overnight-torch、tower-overnight-pi独立于本机SSH；tower-overnight-evaluation和tower-overnight-finish在依赖完成前只等待。

未来复跑某一项的命令形状如下，运行前设置获授权的TOWER_DEADLINE，保留单卡CUDA_VISIBLE_DEVICES；同一时间最多两项独立实验。

```sh
export WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
R=/nvme4/tower-challenge-training
C=$R/comparison
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_run.py" --method act --name act_visual_repro_s42 --seed 42 --steps 4000 --batch-size 32 --train-vision
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_run.py" --method dp --name dp_repro_s43 --seed 43 --steps 12000 --batch-size 32 --normalization minmax
CUDA_VISIBLE_DEVICES=1 "$C/vendor/openpi/.venv/bin/python" "$R/comparison_pi05.py" --name pi_repro_s43 --seed 43 --steps 1000 --batch-size 8
CUDA_VISIBLE_DEVICES=1 "$C/vendor/openpi/.venv/bin/python" "$R/comparison_pi05.py" --name pi_repro_s43_extended --seed 43 --steps 2000 --batch-size 8 --resume-from pi_repro_s43
```

## 检查、选择与评估

check_overnight.py使用8个训练窗口执行32步，确认初始缓存/原图ACT前向接近、视觉梯度非零、权重实际更新且BN统计不变。该模型丢弃，不作为候选。check_robust_inputs.py只用CPU，比较π0.5新评估路径和原生Data.batch的图像、状态、tokens、mask完全一致；验证112个窗口施加状态噪声时重新生成tokens。

训练checkpoint按7条验证episode各16窗口的normalized_active_mse选择；模型之间比较用各64窗口。freeze_overnight.py等待两训练链完成，再保存全部预定模型配置SHA、权重SHA及稠密验证指标到FROZEN_CANDIDATES.json；每路线选验证normalized_active_mse最低者参加扰动诊断。新增模型均做8×64窗口的旧测试集回归检查；这个测试集在第一轮已公开结果，不再称独立盲测。

扰动诊断由overnight_robustness.py执行，所有路线使用同一7×16验证窗口、原始RGB、目标动作和随机噪声，batch8，采样种子100+batch起点。五种条件：clean、亮度0.7、亮度1.3、外部视角全黑、活动后臂关节状态加标准差0.01rad高斯噪声。夹爪与静止关节不加噪声。亮度在uint8空间裁剪并转换；全黑在π0.5的[-1,1]空间为-1，不能用归一化0代替。π状态变化同时重新tokenize；同一模型各扰动条件固定随机采样噪声。比较的是传感器扰动下的离线动作误差，不是机器人闭环抗扰能力。

report_overnight.py验证各模型索引、状态和目标一致，检查全部预测有限以及配置/数据未改变。置信区间按episode重采样10000次、seed20261012，以sqrt(mean episode MSE)计算；同seed视觉微调差值使用配对episode bootstrap。种子均值/标准差另行报告，不能混淆seed方差与episode置信区间。所有种子均展示，不能只挑获胜seed。

## 候选、接口与归档

export_overnight_candidate.py从两类ACT各自的验证最佳候选中选择normalized_active_mse最低者，导出model/norms/config/step到comparison/overnight/report/act_candidate.pt，不包含优化器；不依据回归集或扰动成绩挑权重。该导出文件仍需要本项目代码、固定vendor源码、环境与记录的ResNet18文件（当前构造器会读取它）。

check_comparison_interface.py通过临时localhost鉴权WebSocket测试两连接、各三组真实验证观测，检查16×18有限动作、相同输入重复一致、输入变化时输出变化。使用`--report`指定新文件，拒绝覆盖已有记录。不会替换原hold公网endpoint。

```sh
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/check_comparison_interface.py" --checkpoint "$C/overnight/report/act_candidate.pt" --report "$C/overnight/report/interface_check.json"
```

上述记录存在时不能原样重跑，应选新的report路径。接口通过不等于正式仿真通过。

package_overnight.py只归档白名单代码、配置、指标、预测、审计和项目文档，排除秘密、原始图像、完整训练checkpoint和预训练基座。候选权重单独导出。归档内部每个文件与最终压缩包均记录SHA256；下载本机后再核对。原始数据及完整训练模型留在用户服务器。

最终结论与完成状态见OVERNIGHT_RESULTS.md及OVERNIGHT_STATUS.md。自动导出的act_candidate.pt为干净验证分数最佳的视觉微调ACT；审查扰动、配对区间与成本后，select_overnight_deployment.py将原冻结ACT的同字节权重复制为act_frozen_candidate.pt作为默认候选，deployment_recommendation.json说明依据。没有改训练权重或使用回归成绩改选checkpoint。audit_overnight.py重新计算各模型和各扰动条件的数值指标，重新校验冻结清单中的实际权重文件，确认两导出与接口报告SHA一致以及GPU/训练服务退出。
