
## 2026-10-14 22:43 UTC — Task 2 开始，计时与图像时效诊断
- 已读根 PROJECT_LOG、Task 1 报告、PROGRESS、CODEX_BRIEF；仍只连接获准租用服务器。GPU0 原运行 PID35084/tag replica_A_final_s0_000046 保持运行，所有新渲染实验指定 GPU1；不读取隧道背后主机。
- 原 replica_env.py、closed_loop.py、boot.py 与 v005 配置未修改。v005 SHA256 仍为 33a2c332c3e1c83a444459747e407db2fc13781a2db04c16d01bd63bb6adc6fa。新增独立 fast 入口及环境副本；步进/控制器/120Hz 无修改。
- 原渲染配置 scene46 短测：3.2s 物理推进 1.19s；四相机请求渲染 2.43/2.94s。RTX 实时渲染出现严重噪声，首帧 SSIM 0.037–0.123，暂拒绝采用。
- 发现仅调用 2/4 次 sim.render 可返回上次图像，表面 0.03s 的结果无效，不作为加速成绩。新增同一物理姿态与充分渲染逐像素对照；8次手动渲染已得到当前姿态。
- 新同步 capture 使用 Replicator wait_for_render=True、delta_time=0、禁用物理推进并断言关节/木块/physics_dt 不变；初步 PT16 双子帧每请求约0.95s，当前图像与充分渲染逐像素一致。正式七场景回放验收尚待完成。
- 真实策略短探针仅一个额外 episode，2请求往返0.39/0.23s；端点未协商WebSocket压缩。该探针使用尚未通过时效检查的2帧手动图像，不能作为策略成绩或最终速度验收。
- M4和批量runner代码已编写，尚待实际验证。无训练、无正式比赛成绩。
