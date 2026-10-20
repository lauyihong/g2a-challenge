# RLinf / π0.5 / v007：第三阶段交付

TLDR：完成权重转换、FP32 数值等价和冻结 v007 的独立短程接线验证。BF16 数值等价未通过，尚不能替换生产服务；没有开展 RL 训练。

## 当前接通了什么

固定 MT30000 的原 JAX 权重已转为 RLinf/PyTorch 可加载权重，全部 3,353,433,872 个参数元素完成逆映射和逐位审计。第一阶段四个训练观测 × 一步/十步采样的 FP32 检查全部通过。

这次使用冻结 v007 的 train 场景 000001、种子 42、单环境运行 10 秒仿真。模型在 Aliyun 独立 CPU 进程运行，仿真经既有 Isaac 锁使用 AutoDL GPU0；独立 localhost 服务与专属隧道连接两端。沿用官方图像朝向、16 步动作 chunk 及原动作协议。

保存了 100 个动作、101 帧关节记录与 7 次真实模型调用的输入/显式噪声/输出。使用原 JAX FP32 模型逐一重放这 7 个实际观测并按原 acceptance.json 门槛比较，结果见 reports/v3/live_fp32_equivalence.json。最终验收汇总及最坏误差见 reports/v3/summary.json。

另行检查仿真实际执行的 100 个动作：全部 1,600 个数值与七个模型 chunk 经原协议边界限幅、顺序拼接、末段截断后的结果逐位一致，最大差为 0。证据为 reports/v3/executed_chunks.json。

CPU 平均单次请求 11.38 秒；10 秒仿真主循环耗时 98.30 秒。它证明观测、推理、chunk 和物理执行链路接通，不构成实时性能、完整 episode 或任务成功率成绩。

## BF16 结论

进一步定位到 JAX CPU XLA 的融合与中间舍入边界：独立算子测试逐位一致，不保证全模型一致。优化后 HLO 中部分残差加法和归一化的中间值保留 FP32，而 PyTorch 的通常表达会提前舍入。

新增具名 v4/v5 兼容诊断，不修改 RLinf vendor。四案例 × 一步/十步仍未全部通过，v5 十步最坏关节差约 0.004193 rad，大于预登记的 0.001 rad。单步也未通过。没有放宽门槛、挑选通过项掩盖失败，或把这些候选用于仿真与正式服务。CPU 结果不能替代目标 GPU 的数值检验。

## 退出记录异常与独立核验

原冻结 runner 在 app.close() 结束解释器，外层 Python 的收尾逻辑没有执行。原 smoke_record.json 停在 running，原 live_execution.json 如实保留 failed；其中仿真退出码为 0，且模型与隧道已清理。

新增 verify_smoke_external.py 在独立进程检查完整轨迹、有限数值、请求次数、policy_id、种子、官方图像朝向、运行日志，以及冻结源码/配置/场景/manifest 的前后哈希。结果为 smoke_verification.json。没有重写旧失败记录，没有为通过检查改动冻结 runner，也没有重复运行仿真。后续运行应将核验放在 Isaac 进程之外。

## 输入与资源边界

模型输入仅来自官方图像、任务/指令、关节与夹爪。输入审计沿用 reports/v2/websocket.json，并在 reports/v3/live_ready.json 记录本次服务身份。step_index 等字段用于协议校验/记录，不读取物体位姿、示范未来动作或任务阶段作模型输入。模拟器的评分快照保留在独立轨迹中，未交给 actor，也未用来调节策略。

原训练服务器 GPU 未使用；仿真 GPU 在结束后无计算进程。临时服务及隧道关闭。最终检查原 checkpoint、原服务文件、RLinf pin/工作树、前两轮证据和原服务 PID/启动时间，结果见 summary.json。没有依赖安装、官方端点推理探测、重启服务或修改冻结环境。

## 尚未完成的后续阶段

生产 BF16 和目标 GPU 的精度/吞吐验证；完整 RLinf Ray/FSDP actor/rollout runtime；训练专用 reward/critic、terminated/truncated、梯度与优化器；正式 RL 训练与冻结评测集上的候选比较。这份交付不将这些项目标为完成。

大权重、输入图像和中间激活留在远端独立目录。小型报告、代码、HLO 诊断和 manifest 保存到本地；artifact_manifest.json 记录文件 sha256。
