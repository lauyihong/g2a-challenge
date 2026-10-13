# Task3-2 离线实验复现

本轮比较的对象是55条公开示范上的动作预测与训练可行性。比赛闭环评测未执行。所有数据、权重和日志保存在用户本机与阿里云服务器，未向第三方上传。

## 数据与输入

服务器工作目录`/nvme4/tower-challenge-training`，下文记为`R`；新实验目录`$R/comparison`，记为`C`。`data_protocol.json`和`data_protocol.sha256`固定数据revision及40/7/8 episode划分；旧实验见过的前三条只在训练集。所有文件已按官方manifest校验SHA256。两个重复初始布局组均在训练集，没有跨划分。此划分不代表官方隐藏测试分布。

输入为当前18维测量状态及三张图像：left_back_camera、left_wrist_camera、back_wrist_camera；四路接口中不使用right_front_camera。图像沿用公开数据朝向，RGB、PIL双线性resize到224×224，不重复旋转。按sim/time最近邻抽样至10Hz，排除无效terminal action；目标是当前行开始的16×18绝对动作。sim状态只参与审计和分阶段统计，不作为模型输入。

活动动作是索引8至15；静止动作输出使用训练集均值。所有共同指标以同一训练集归一化或原始单位计算；不让静止关节稀释活动关节误差。ACT/DP视觉使用冻结ImageNet ResNet18的3×512×7×7空间特征缓存。部署适配器包含相同视觉编码器。

## 环境与来源

PyTorch环境：`$R/.venv/bin/python`；OpenPI环境：`$C/vendor/openpi/.venv/bin/python`。实际依赖分别保存于`$C/requirements-torch.txt`、`requirements-pi05.txt`，官方源码commit见`sources.json`。首轮代码快照`code_snapshot/v1`；后续代码和配置包含SHA256。随机种子默认为42。

数据固定revision为`cefb113993c526c59f9eef474bb2be52e93fe4d4`，划分文件SHA256为`496fe9cf2c535e0676b082da7c0ab95a6fe3f3e73b42bf4ab9346d6ed5d76841`。bootstrap_comparison.py现在按sources.json对应的三个确切commit初始化仓库，不追踪浮动HEAD；prepare_first_batch.py固定本轮数据revision，不覆盖其他版本。

首次在新的同结构服务器准备数据时，依次运行prepare_first_batch.py、comparison_data.py、comparison_features.py。先安装requirements-torch.txt对应依赖并运行bootstrap_comparison.py；OpenPI使用其固定commit自带uv.lock执行`uv sync --frozen --no-dev`。数据下载任务可能需要本轮服务器已经存在的HTTP代理；不要将该代理地址当作其他服务器的通用配置。

π0.5采用官方JAX训练步骤与公开pi05_base权重；官方LoRA过滤会训练LoRA及视觉等非LLM模块，本次可训练466957072/3403421456参数，不能称为仅训练LoRA矩阵。18维状态经训练集q01/q99归一化后输入离散状态tokens；动作同样按训练集分位数缩放，补零至32维，推理取前18维。原生图像增强用于训练，采样10步。固定instruction取自数据属性，单任务没有使用其他任务文本。

## 重跑命令

以下在服务器shell执行。使用新的run名称，不覆盖已有证据。程序保留了本轮截止时间2026-10-12 09:43:54 UTC；未来新实验需先获得新的时间预算，再将截止时间更新为该轮记录的值。

```sh
R=/nvme4/tower-challenge-training
C=$R/comparison
export WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_run.py" --method state --steps 4000 --name state_repro --seed 42
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_run.py" --method act --steps 4000 --name act_repro --seed 42
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_run.py" --method dp --steps 12000 --normalization minmax --patience 6 --name dp_repro --seed 42
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 "$C/vendor/openpi/.venv/bin/python" "$R/comparison_pi05.py" --steps 1000 --batch-size 8 --name pi05_repro --seed 42
```

最多同时运行上述两条独立GPU命令。ACT/DP batch32、AdamW lr1e-4、grad clip1；DP100训练噪声步、DDIM20推理步、EMA0.99，修正版范围归一化并启用采样clip。ACT隐层256、3层encoder、4层decoder、CVAE latent32、KL权重10；推理latent为0。完整结构见comparison_models.py。

π0.5在1000步后仍持续改善，本轮增加一次有限续训（共2000步）：

```sh
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 "$C/vendor/openpi/.venv/bin/python" "$R/comparison_pi05.py" --steps 2000 --batch-size 8 --name pi05_repro_extended --resume-from pi05_repro
```

新目录保存续训结果，从原run最佳checkpoint恢复权重和优化器，延续相同数据随机序列与step折叠的JAX种子；余弦学习率的终点扩到2000步，因此恢复时学习率有所升高。这是明确记录的续训策略，不等同于一开始就训练2000步的恒定实验。原1000步记录完整保留。

本轮已完成，最终使用续训的1750步checkpoint。结果与逐轨迹记录见EXPERIMENT_RESULTS.md及comparison_results。复现包内的code目录对应`R`下脚本，interface目录对应`C/interface`；其余文件保持在`C`下的相对布局。代码当前使用上述服务器绝对路径，迁移到其他目录时需统一调整ROOT/R常量。推理还需要固定commit的vendor仓库和记录的ResNet18权重，ACT导出文件本身不包含这些依赖。

用于诊断的独立实验：ACT加`--zero-vision`在训练和推理都使用零视觉特征；ACT第二种子`--seed 43`；状态MLP增加到12000步。已有z-score且不裁剪的DP首轮保留为失败配置证据，不建议直接用于后续模型。

每个训练过程按验证集每episode固定16窗口的normalized_active_mse保存best；最终固定64窗口/episode统一验证和测试。三个模型训练目标不同，训练loss不用于横向排名。训练步数、样本数、预训练来源与可训练参数量不同，本轮是实用路线筛选，不是严格等算力架构消融。

```sh
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_evaluate.py" --split validation --runs act_repro dp_repro
# 确定全部模型和checkpoint后才能对保留测试集运行；重复文件会拒绝覆盖。
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/comparison_evaluate.py" --split test --runs act_repro dp_repro
CUDA_VISIBLE_DEVICES=1 "$C/vendor/openpi/.venv/bin/python" "$R/comparison_pi05.py" --eval-only --split test --name pi05_repro
```

按episode记录结果与阶段误差；重叠时间窗口不当作独立统计样本。所有离线指标均不等价于完整任务成功率，尤其无法测量闭环误差累积和失败后的恢复。

## 离线策略接口与仪表盘

`comparison_policy.py`实现与比赛模板一致的`Policy.infer(obs,session)`，加载ACT/DP/状态模型，返回16×18动作。`check_comparison_interface.py`仅在服务器localhost通过临时鉴权WebSocket发送真实验证观测，检查两连接、每连接三请求、确定性和有限动作；接口自检不计为仿真评测。没有替换现有hold endpoint或提交官网。

```sh
CUDA_VISIBLE_DEVICES=0 "$R/.venv/bin/python" "$R/check_comparison_interface.py"
```

TensorBoard服务器仍仅监听127.0.0.1:6006，日志在`$R/runs`；π0.5通过watch_pi_tensorboard.py同步本地JSON指标。Windows SSH隧道恢复后访问http://127.0.0.1:16006。先看共同的active_joint_rmse_rad、gripper_mae、normalized_active_mse，再看各自训练loss和显存。

本轮脚本现在支持TOWER_DEADLINE环境变量，默认仍保留首轮截止时间；第二轮由run_overnight.py显式设置12:26 UTC。comparison_models.ACT新增可选train_vision参数，默认为false，不改变旧checkpoint结构。原始代码快照和第一轮结果保留。第二轮复现以新增配置、代码SHA及OVERNIGHT_PLAN为准。
