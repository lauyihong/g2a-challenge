# 当前协议的离线验收与后续闭环计划

本轮按用户 2026-10-12 的选择继续保持离线。新增适配器仅绑定 127.0.0.1，没有注册新端点、进行官网资格检查或提交模型评测。示范、权重、日志均只在用户自己的服务器和本机。

## 先看什么

1. 阅读 `PREPARATION_REPORT.md`，了解协议变化和当前结论。
2. 打开 `results/cpu_verification.json`，两模型与总体 `passed` 应为 `true`。
3. 分别打开 `results/act/acceptance.json`、`results/pi05/acceptance.json`：`protocol` 应为 `tower-infer-v1`，`passed` 为 `true`，动作形状 `[16,16]`，`dt_s=0.1`，25 个错误请求均通过。
4. 打开 `results/entrypoint_smoke.json`：两个实际 CLI 的身份、重复 reset、推理和进程回收应通过。
5. 打开 `results/*/prompt_bounds_diagnostic.json` 查看指令与裁剪影响；原始预测见 `predictions.npz`，校验清单见 `delivery_manifest.json`，冻结候选文件与 SHA 见 `candidate_manifest.json`。

这些验收只证明模型能按当前协议处理记录的观测。输入仍来自示范，动作没有被仿真执行；不能据此得到任务成功率、碰撞率或接触稳定性。

## 在阿里云上独立复算，不需要 GPU

从 Windows PowerShell 登录已有服务器：

```powershell
ssh -i C:\Users\arche\.ssh\aliyun_tower_deploy root@101.132.253.253
```

在服务器执行：

```bash
cd /nvme4/tower-challenge-training
.venv/bin/python closed_loop_20261012/verify_offline_checks.py \
  --results comparison/current_interface/20261012T175303_422795814
```

预期：`passed: true`；ACT 核验 18 个文件、π0.5 核验 17 个文件；各重算 30 个汇总指标；两模型的 episode/frame/target/state 完全相同。脚本遇到任一哈希、动作裁剪或数值不一致即失败退出。

## 从头执行同一轮 GPU 离线检查

确认 GPU0 空闲，在服务器执行：

```bash
cd /nvme4/tower-challenge-training
bash closed_loop_20261012/run_offline_checks.sh
```

它在单张 GPU0 上依次核验 ACT 和 π0.5，无训练，输出到新的时间戳目录，不覆盖本轮结果。π0.5 首次启动包含恢复与 JIT 预热；`latest_result.txt` 记录新目录。结束应出现 `BOTH_OFFLINE_CHECKS_PASSED`。112 窗口诊断使用单样本推理、每条 episode 重置 base seed 42、按调用序号使用官方 64 位种子；与旧 batch8/seed100+offset 的评估抽样不同，不直接替换旧报告数值。

如需同时复验实际服务启动入口，使用上述新结果目录：

```bash
.venv/bin/python closed_loop_20261012/smoke_entrypoints.py \
  --results comparison/current_interface/20261012T175303_422795814
```

它依次启动两种服务、用真实图像请求推理、验证重复 reset 后动作一致，最后停止自己启动的进程。仅使用随机 localhost 端口。

## 手动启动已冻结的本地模型

ACT 示例（服务持续运行，按 Ctrl+C 停止）：

```bash
cd /nvme4/tower-challenge-training
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled \
  .venv/bin/python closed_loop_20261012/tower_current_adapter.py \
  --kind act --port 9012 \
  --manifest comparison/current_interface/20261012T175303_422795814/act/candidate_manifest.json
```

全量 π0.5 示例（与上面的服务顺序使用 GPU0）：

```bash
cd /nvme4/tower-challenge-training
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled \
  XLA_FLAGS=--xla_gpu_enable_triton_gemm=false XLA_PYTHON_CLIENT_MEM_FRACTION=.60 \
  comparison/vendor/openpi/.venv/bin/python closed_loop_20261012/tower_current_adapter.py \
  --kind pi05 --port 9012 \
  --manifest comparison/current_interface/20261012T175303_422795814/pi05/candidate_manifest.json
```

启动会检查模型文件、归一化资产、源码与 track 的哈希；模型加载和预热后才监听。地址固定为 `ws://127.0.0.1:9012`。这不是可填写到官网的公网模型网址；当前不提供公网部署脚本，也不修改旧 hold 服务。

## 后续闭环实验的冻结计划（尚未执行）

问题：全量 π0.5 的离线改善能否转化为真实仿真任务收益，相对 ACT 是否值得增加推理成本？

获得新授权后再执行：

1. 重新下载当前 Task3-2 / 10 Hz track，比较 schema、动作边界、policy_track_version、evaluation version、runtime/scorer/scene manifest identity；变化则先判断是否需要复验，不能沿用旧接口合格结论。
2. 为两个冻结候选分别配置独立端点和访问保护，完成公网可达性与官网资格检查；保持原 hold 服务。记录 qualification 发现的 policy_id、artifact_identity、plugin_version 与本地清单一致。
3. 两模型各提交一轮，10 episodes、同任务、同控制率、同 210 秒仿真预算；核对具体 scene/case 身份和官方 reset seed。不能把模型 seed 当场景 ID，也不能仅凭各跑 10 次就宣称配对。
4. 只在基础设施失败且规则允许时重试，并保留原记录。不可看中途成绩后换 checkpoint、调整 chunk 或指令，再把结果合并为原候选成绩。
5. 每个 case 记录官方得分/成功状态、执行长度、错误原因、推理延迟、评测版本和录像链接。主判据为官方任务指标，离线 RMSE 仅作解释。检查抓取偏差、释放时机、堆叠碰撞、长 chunk 误差累积，以及固定左臂对新场景的影响。
6. 汇总 10 个场景的逐例对照及总成绩、成本。小样本领先视为候选证据，不宣称稳定的架构优胜；决定是否值得下一轮受控改动。

尚未取得官网结果或真实仿真回放，因此该计划没有填入假成绩。本轮也没有新增训练或根据这批验证窗口选择新超参。
