# Task 3：示范控制器拟合与闭环保真

只在指定租用服务器运行。Task 1/2 入口与 v005 保留；Task 3 使用独立子类与入口。所有 policy rollout 禁止读取 HDF5/示范目录；初始化只用冻结场景。

`replica_v006_env.py` 在现有 PD 驱动的参考端添加静差、线性积分偏置和指数松弛；不覆写 state，不在复位后写关节位置。参数仅拟合40条训练示范，后臂全部偏置为0。J1线性趋势稳定；J7分段变化只能近似，210秒是超出约60秒示范长度的外推。

```bash
cd /root/autodl-tmp/tower_sim/replica
# 完整专家回放；请使用新的tag，历史结果不覆盖。
bash run.sh replay_task3.py --config configs/v006_controller_creep.json \
  --episodes validation --tag new_v006_expert --gpu 0
# 210秒恒定命令探针（只用训练示范000001的首个命令）
bash run.sh task3_hold.py --config configs/v006_controller_creep.json \
  --seconds 210 --tag new_v006_hold --gpu 0
# 七场景seed0：PT16同步捕获，210秒终态判定，最多两条并发。
bash run.sh batch_task3.py --config configs/v006_controller_creep.json \
  --episodes task3_s0.json --tag new_A_v006_s0 --port 18787 \
  --workers 2 --gpus 0,1 --expected-policy-id pi05v2_A_long_s42_20261013.final
bash run.sh task3_analyze.py --tag new_A_v006_s0
# 三模型完整矩阵；复用同配置A seed0七条，另外119条新跑。
bash run.sh task3_matrix.py --config configs/v006_controller_creep.json \
  --tag new_matrix --reuse-a new_A_v006_s0
bash run.sh task3_analyze.py --tag new_matrix
```

三个端口只连接127.0.0.1，不修改端点进程或模型。矩阵调度支持总并发≤4，每端口≤2；本次因第三个渲染进程出现停滞，默认使用2个worker（每GPU1个），可用`--workers`显式指定1–4。每episode独立进程，默认1200秒墙钟超时。相同tag续跑仅跳过完整210秒结果，保留未完成attempt；代码、配置、场景指纹不一致时拒绝续跑。

指标：释放为后爪命令向上穿越60mm，闭爪为向下穿越60mm，时间取命令区间起点。每次后续闭爪保存0.5–2秒内观测宽度中位数/极值；中位数<47mm且前2秒没有双指接触才判“空夹”，49–56mm且有双指接触判holding-like，否则ambiguous。新60mm事件分析与旧50/70mm滞回指标分开保留。

终态成功沿用冻结的5/10/15mm水平容差、z误差<10mm、upright>0.94、速度<0.03m/s。中途堆叠/后续扰坏是被动离线诊断，要求成功及随后失败各持续1秒；速度由10Hz块位姿差分估计，与终态真实PhysX速度判定区分。无成功早停。

完整逐episode数据见 `task3_analysis.json`，包括两块最终世界坐标xy和目标误差、每次闭爪宽度、释放时间、抓取与扰坏。官方场景未知，时间分布只能作非配对行为比较；本地结果不是官方成绩。
