# 第二轮最新验收状态

预定实验、全部回归与扰动评估、模型/数值验收均已完成，计算结束2026-10-12 05:08 UTC，实际权重与数值审计于05:13 UTC通过。最终报告OVERNIGHT_RESULTS.md，复现步骤OVERNIGHT_REPRODUCE.md。

推荐默认冻结视觉ACT seed43；π0.5 seed43保留为视觉扰动更稳定的备选。视觉微调ACT干净误差略低但外部视角全黑时非常敏感，不作为默认。默认文件overnight_results/act_frozen_candidate.pt，对照视觉微调文件overnight_results/act_candidate.pt；不要混淆。deployment_recommendation.json明确记录区别与SHA256。

四个tower-overnight服务均success/exit0且已退出，GPU无计算进程。原hold、隧道、TensorBoard与VNC :1/:2保留。heartbeat task3-2已通过工具停用，状态PAUSED；不是暂停Goal，也没有停止原服务。

本机目录overnight_results包含模型、结果、图表和审计；服务器仍为/nvme4/tower-challenge-training/comparison/overnight/report。模型实际权重/数值证据见completion_audit.json；压缩包内部文件哈希见bundle_manifest.json；最终双端文件与归档核验以delivery_verification.json为准。仅离线，没有公网新部署、官网提交或闭环成功率。不要再次启动已完成矩阵。

以下为历史执行记录，不能据此判断仍在训练。

---
# 第二轮恢复点

2026-10-12 04:26 UTC开始。第一轮完成；本轮计划见OVERNIGHT_PLAN.md。04:30 UTC单卡32步预检通过：视觉参数有非零梯度与实际更新、BN统计不变、初始原图/缓存预测差异最大0.001052（归一化值）。预检模型丢弃。

正式训练已启动，均为systemd服务器后台任务：tower-overnight-torch（GPU0：ACT44/45、DP43、ACT视觉微调42/43及各自稠密验证）、tower-overnight-pi（GPU1：π0.5 seed43的1000步+续训至2000步及验证）。最多两GPU，其余卡空闲。任务由run_overnight.py有限调度，截止时间守卫生效。不要重复启动。

进度与日志：comparison/overnight/torch_status.json、pi_status.json，逐命令torch_N.log/pi_N.log；两条链完成分别生成torch_complete.json、pi_complete.json。每个run正常结束有complete.json；失败不会覆盖旧run，先检查具体日志。

后续评估与归档也已启动为等待状态的后台服务：tower-overnight-evaluation等待训练两链完成，执行freeze_overnight.py，随后GPU0/1各一条评估链；tower-overnight-finish等待评估完成，执行report_overnight.py、export_overnight_candidate.py、check_comparison_interface.py、package_overnight.py。等待时不占GPU。所有进程有本轮截止时间与systemd最长运行时间，失败会终止所在链并留下日志，禁止盲目覆盖结果重跑。

全部计算成功后comparison/overnight/compute_complete.json出现。下一次跟进先检查该文件及四个tower-overnight服务；若失败，检查对应日志并修复具体问题；若仍训练，不重复启动。若计算成功，读取comparison/overnight/report/results.json、verification.json、act_candidate_manifest.json、interface_check.json，检查图表，撰写OVERNIGHT_RESULTS.md和复现补充，更新本文件及PROJECT_LOG.md/RESUME_STATUS.md；同步到服务器后重新执行package_overnight.py，使归档包含最终文档。下载report目录与关键冻结协议至本机overnight_results，核验权重和归档SHA256，确认训练/评估均退出及GPU释放，最后停用自动跟进task3-2并向用户报告。compute_complete不代表文档/人工分析已完成。

新增候选的旧测试集只称回归检查；所有选择依据稠密验证normalized_active_mse。稳健性固定5条件、7×16验证窗口、相同噪声与观测，π状态噪声同时重新生成tokens。置信区间按episode重采样。不要因某个模型表现差而继续扩展矩阵。

当前聊天自动跟进id=task3-2，每30分钟，完成后停用；依赖本机Codex可执行环境。服务器训练本身不依赖本机SSH会话。

远程项目：/nvme4/tower-challenge-training。仅使用GPU0/1。SSH密钥路径C:\Users\arche\.ssh\aliyun_tower_deploy（不得读取/记录私钥内容）。本轮结束时间上限2026-10-12 12:26 UTC。

2026-10-12 04:40 UTC检查：ACT seed44/45和DP seed43已完成训练及稠密验证；ACT视觉微调seed42在GPU0运行，π0.5 seed43已到step500，GPU1正常。GPU2-7空闲。四条后台服务（训练两链、等待评估、等待归档）均active。TensorBoard本机隧道已恢复，http://127.0.0.1:16006/data/runs返回200并列出新增run；隧道进程本次PID9472。无需等待本机SSH会话即可完成服务器有限矩阵；最终结果分析、文档同步和停用heartbeat仍由后续自动跟进完成。

2026-10-12 04:41 UTC，用户明确要求设置Goal，已创建持续目标：完成本轮离线稳健性验证、复现比较、候选本地接口验收及双端文档归档，释放GPU并停用heartbeat后才标记完成。不新增token预算，不改变现有资源/离线边界和12:26 UTC截止时间。继续已有后台任务，不重复启动。

2026-10-12 04:45 UTC持续Goal推进：确认四个后台服务均有真实运行PID（torch1955693、pi1955694、evaluation1966011、finish1974093），未重复启动。补充并通过CPU输入验收robust_inputs_check.json：π0.5原生与新评估Observation的图像/状态/tokens/mask完全一致，归一化一致，112/112个状态噪声窗口tokens变化；仅图像变化不会改状态tokens。报告增加跨路线相同观测索引、目标、噪声与评估源码SHA验证。新增OVERNIGHT_REPRODUCE.md，仍等待训练及评估完成；Goal保持active。

2026-10-12 04:50 UTC：全部PyTorch实验及稠密验证完成，tower-overnight-torch退出且torch_complete.json存在。冻结ACT四seed验证RMSE范围0.024411–0.028159rad；DP两个seed0.034545/0.034724rad；视觉微调ACT42/43为0.027660/0.023983rad，夹爪效果随seed不同，不作全面胜出结论。π0.5第二seed第一阶段1000步完成，最佳即1000；续训恢复后的验证RMSE0.0321734436与原checkpoint完全相同，正在继续至2000步，driver PID1955694仍active。后续回归与扰动链等待它完成。

利用空闲GPU0完成原冻结ACT导出与新推理适配器的localhost接口复验，frozen_act_interface_check.json通过，权重SHA仍为9573ab6d506d21ef81e48bf8e5d27245d95b5c57f194dee427d87a965fce51d5。没有新训练、没有公网请求。Goal仍未完成：等待π续训、最终评估、结果分析和归档验收。

