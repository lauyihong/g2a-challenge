# Task 2：快速评测入口

所有命令在租用服务器 `/root/autodl-tmp/tower_sim/replica` 执行。新入口使用 `boot.py` 禁用 NVIDIA 遥测；旧 `closed_loop.py`、`replica_env.py` 和 v005 配置保留不动。新入口默认 GPU1。

## 快速单条评测

```bash
bash run.sh closed_loop_fast.py --port 18787 --gpu 1 \
  --scene /root/autodl-tmp/tower_sim/reference/closed_loop/scenes/000046.json \
  --seed 0 --seconds 210 --tag my_A_000046_s0
```

默认：PathTracing、16 spp、同步捕获2子帧、首次12子帧、四路480×640 RGB、只在每16步请求边界渲染、无录像。同步捕获 `delta_time=0`，断言物理状态/120Hz步长没有改变。手动捕获参数只用于诊断：2/4次 `sim.render()` 在测试中返回缓存图像，不能用于评测。

`--video-fps 1` 使用最新请求图像生成低帧率录像，不额外渲染；画面标注当前控制时间和图像采样时间，重复帧不冒充新观测。若需要每一录像时刻的新画面，加 `--video-mode fresh`，代价是额外渲染。

每条目录包含 `trajectory.npz`、`requests.json`/流式 `requests.jsonl`、`events.json`、`config.json`、`summary.json`，运行中可读 `progress.json`，有录像时另含 `rollout.mp4`。summary 中 `full_210s_evaluation=true` 才是完整210秒评测；短测试与 hold dummy 不作为策略成绩。

## 批量与续跑

`batch_example.json` 是两个 `{scene, seed}` 对；scene 支持冻结场景编号或清单路径。输出总目录包含 `manifest.json`、`aggregate.json`、每次尝试的日志；每条的独立结果目录在 `results/<batch>__...__attemptNNN/`，汇总中给出路径。

```bash
# GPU0 原运行仍在时：真实策略只能新增1条并发，且使用GPU1。
bash run.sh batch_runner.py --episodes batch_example.json \
  --tag A_validation_s0 --port 18787 --workers 1 --gpus 1

# 原运行结束后，最多2条真实策略并发；可同卡两个进程或各占一张卡。
bash run.sh batch_runner.py --episodes batch_example.json \
  --tag A_validation_parallel --port 18787 --workers 2 --gpus 0,1
```

重复完全相同命令会跳过已完成条目；失败或中断的条目新建 attempt，不覆盖历史。配置、代码或场景指纹变化会拒绝复用 batch tag。可加 `--expected-policy-id <metadata中的policy_id>`，防止端口指向其他模型。更换模型请使用新 batch tag。跨进程文件锁限制同一端口的新增真实策略episode并发；GPU0 原tag仍活跃时禁止选择GPU0。只有本项目新入口纳入锁；其他人启动的任意客户端不在此锁的控制范围内。

每个新建子进程默认墙钟上限900秒（含初始化），可用 `--episode-timeout-s` 调整；超时只终止该子进程并保留尝试目录/日志，下次续跑重试。此限制不适用于受保护的旧GPU0运行。并行worker数、GPU分配和墙钟上限可在续跑时调整。

## 指标

- 仅在210秒终点报告双块成功的5/10/15mm档，沿用 Task 1 的z/upright/速度规则，不提前停止。
- 双块抓取：双指接触力>0.01N、离初始高度>20mm连续≥0.5秒，诊断采样10Hz。
- 夹爪命令事件：每臂<50mm闭、>70mm开滞回；统计每臂第二次释放命令后的闭爪次数。主标量使用后臂，保留双臂明细。它是命令行为指标，不将空夹后的张开称为真实成功放置。
- 非目标块0–5：任意时刻中心三维位移>10mm；输出最大与终态位移。冻结环境这六块为运动学底座，因此此指标受到结构限制，不能代表官方完整ODR。
- 汇总保留完成数、未完成数、已完成与计划总数两个分母；不会把缺失结果当完成或默默丢弃。

## M4：显式选择扰动，默认关闭

```bash
# 各项可分别添加在单条或批量命令之后
--mass-scale 1.5
--friction-scale 0.6
--layout-shift-mm 12 -10 --layout-yaw-deg 8
--layer-shift-mm 6 --layer-yaw-deg 4 --perturb-seed 23
--light-scale 0.7 --light-color 1 0.85 0.7
```

整体平移每轴≤15mm、绕全部底座中心的yaw≤10°。分层按初始z归组，每层平移每轴从±指定上限均匀采样（≤8mm）；每块绕自身中心施加该层共同yaw（≤5°）。分层后再整体变换，目标中心由变换后的目标底座计算。质量与已明确指定的惯量同步缩放；摩擦只修改木块的私有材质，保留其他表面。光照只缩放主光和Dome的强度并设置RGB。实际参数、分层样本、应用前后位姿/属性写入 config。原始资产不写回。

这些是所请求扰动类型的本地钩子。官方完整采样分布没有提供，不宣称与隐藏评测分布完全相同。扰动只用于明确标记的稳健性实验，不用于调高策略分数；默认基准不修改物理。

## 验收与复现

```bash
bash run.sh benchmark_render.py --gpu 1 --tag check_pt16 --episodes validation --replay
bash run.sh check_render_freshness.py --gpu 1 --tag check_fresh
bash run.sh test_task2_contracts.py
bash run.sh verify_task2.py
```

专家回放入口可以读示范用于诊断。闭环入口安装审计hook禁止读取示范/HDF5，图像和关节状态以外的物体状态仅供被动诊断，不发送给策略。

参数和性能是否通过验收，以 `REPORT_codex_2.md` 与 `results/task2_accept_*/summary.json` 中的完成证据为准。
