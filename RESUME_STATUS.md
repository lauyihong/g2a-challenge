# 本机重启恢复点

**最新状态：第二轮训练、评估、候选接口与数值验收均已完成，GPU已释放。** 优先读OVERNIGHT_RESULTS.md和OVERNIGHT_STATUS.md，复现步骤见OVERNIGHT_REPRODUCE.md，最终本地归档核验见overnight_results/delivery_verification.json。默认冻结视觉ACT，π0.5为备选；视觉微调ACT保留对照。heartbeat已停用，不重复启动旧矩阵。仍仅离线、未提交官网。下文为第一轮重启前历史记录，不代表当前任务仍在下载、等待或训练。

记录时间：2026-10-12 01:59 UTC（纽约时间2026-10-11 21:59；服务器时间2026-10-12 09:59）。用户需要退出并重启本机，本次先保存恢复点；不重启阿里云服务器。

## 已授权范围

Task3-2离线比较ACT、Diffusion Policy、真实π0.5预训练微调，形成可复现记录。8小时为筛选上限，开始2026-10-12 01:43:54 UTC，原截止2026-10-12 09:43:54 UTC；恢复时先检查剩余时间，不自动延长预算。已有8张H20均可用，先单卡，最多同时2张卡跑独立实验。不购买资源、不向第三方上传数据/权重/日志、不发消息、不提交官网。W&B禁用。

## 重启前真实状态

以下都是服务器systemd任务，独立于本机SSH会话；本机退出或重启不会终止它们。完成或到达各自超时限制后会退出，不会无限运行。服务器本身若重启，临时实验服务不保证自动恢复。

| 服务 | 本次检查状态 | 最长运行时间 | 工作 |
|---|---|---|---|
| tower-comparison-data | active/running | 2小时 | 下载并校验55条示范、10Hz重采样、数据审计；日志已有episode_000026完成 |
| tower-comparison-features | active/running | 2小时 | GPU0提取冻结ImageNet ResNet18三视角特征，跟随数据准备 |
| tower-openpi-setup-retry | active/running | 45分钟 | 安装官方OpenPI锁定依赖；evdev缺Python.h已通过安装python3.11-devel修复，依赖下载继续 |
| tower-pi05-base-download | active/running | 2小时 | 下载官方pi05_base的20个文件，约12.44GB，按大小/可用MD5校验 |

GPU0检查时使用约1525MiB，其他7张卡未使用。新一轮比较训练尚未启动，comparison/runs尚不存在；不要把后台准备描述为三条路线已经训练。上轮first_batch_dp_v0已完成，但不能当作本轮公平比较结果。

ACT官方CVAE和DP官方ConditionalUnet1D的CPU前向、反向及ACT先验推理检查已通过；comparison_run.py尚未实际运行验证。ACT已修复位置编码输入类型，并确保使用最后一层解码器输出。Pi0.5训练适配还未完成。

hold policy、公网隧道和TensorBoard均active。保留原VNC会话，不修改已有服务。Codex本机退出后，交互式研究与后续调度会中断；目前没有部署自动推进整套比较的调度器。

## 文件与环境

- 本地项目：`C:\Users\arche\Documents\Codex\2026-10-11\https-actiongapworkshop-github-io-challenge-html\outputs\tower-challenge`
- 服务器项目：`/nvme4/tower-challenge-training`
- 新实验目录：`/nvme4/tower-challenge-training/comparison`
- 通用Python：`/nvme4/tower-challenge-training/.venv/bin/python`（Python3.11、torch2.7.1+cu126）
- OpenPI独立环境：`comparison/vendor/openpi/.venv`，安装完成需重新核验。
- SSH密钥只记录路径：`C:\Users\arche\.ssh\aliyun_tower_deploy`；不要使用遗失口令的旧aliyun_tower密钥，不读取/记录私钥内容。
- 对外下载使用服务器现有代理`http://127.0.0.1:7890`，只设任务环境变量，不改全局。

本地和云端已有：comparison_data.py、comparison_features.py、comparison_models.py、comparison_run.py、check_comparison.py、bootstrap_comparison.py、download_pi05.py。正式实验配置见EXPERIMENT_PLAN.md，历史配置见PROJECT_LOG.md。环境修复、依赖和官方源码版本见comparison/sources.json及各服务journal。

## 恢复顺序

1. 读取AGENTS.md、PROJECT_LOG.md、EXPERIMENT_PLAN.md和本文件，先检查云端服务、日志、磁盘、GPU、原截止时间。
2. 确认55条数据完成、SHA校验/审计通过；检查comparison/data_protocol.json、norms.npz和features.complete。划分计划40/7/8，以实际协议文件为准，前三条旧数据只入训练。完全重复轨迹不得跨划分。
3. 核查OpenPI依赖和pi05_base/complete.json；失败先修复具体原因，不阻塞ACT/DP。安装过W&B包不等于允许上传，始终禁用上传。
4. 先单GPU运行state基线短测，确认训练、验证、checkpoint和TensorBoard真实工作，再独立运行ACT/DP；最多两GPU并行。比较脚本冻结ResNet18，以三路相机特征为输入，18维绝对动作、16步窗口；不能宣称完整原论文配置。
5. 完成π0.5原生JAX LoRA适配。PyTorch官方实现不支持LoRA；用OpenPI官方train.py里的init_train_state/train_step，保留真正预训练权重。Pi0Config(pi05=True, action_horizon=16, paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')。仔细检查离散状态token化与归一化，不能遗漏状态条件；原生32维需显式映射18维并padding。用相同三视角和划分，单卡先验证前向/反向/采样。模型与tokenizer下载、checkpoint保存和评估尚待实现。
6. 按共同原始动作指标比较，不能横比DP噪声loss、ACT重建/KL、π0.5 flow loss。按验证集选模型；测试集只在最终比较时使用。统一指标代码可能需从comparison_run.py拆出，避免π环境依赖ACT/DP模块。
7. 追加实验必须回答具体问题（视觉消融或第二seed等），保留失败记录、用量、配置和checkpoint，更新结果文档。尚无闭环成功率，不提交官网。

## 重启后的连接

在本机PowerShell运行并保持窗口：

```powershell
ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" -N -L 16006:127.0.0.1:6006 -L 15902:127.0.0.1:5902 root@101.132.253.253
```

TensorBoard：http://127.0.0.1:16006 。RealVNC：127.0.0.1:15902，密码沿用原独立VNC密码。若端口已经被旧隧道占用，不重复启动。

检查后台任务：

```powershell
ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" root@101.132.253.253
```

登录后执行：

```sh
systemctl list-units --all 'tower*' --no-pager
journalctl -u tower-comparison-data -u tower-comparison-features -u tower-openpi-setup-retry -u tower-pi05-base-download --no-pager -n 60
nvidia-smi
```

回到本聊天发送“本机已重启，按RESUME_STATUS继续Task3-2离线实验”，即可从现场核验继续。
