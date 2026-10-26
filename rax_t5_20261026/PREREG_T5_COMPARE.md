# 预登记：T5 程序化 policy（RAX-lite）与 T5 BC 并行对比（rax-t5-20261026）

本地复刻，非官方成绩。写于 2026-10-26 01:1x UTC，在程序第一次跑任何以 validation 示范为底的场景（E1、E2）之前写定。写定时程序只在 explore 集（train 底座）上跑过。之后不改；如需改动，另写补充并注明时间与原因。

## 1. 对比的两方

- **BC**：run `pi05t45n30pt_t5_events3_mt2ptinit_s42_20261024`，best（step 12000），mean8，identity 朝向，官方 30 Hz track，与 GPU7 官网服务同配置。
  - E1 直接复用 eval-latest 已有结果 `eval_latest_20261025/t5/results/cl_v1|cl_direct`（同一 harness、同一场景、同一 seed 42、210 s），不重跑。
  - 可选的 BC-c：续训 run `pi05t45n30pt_t5c_events3_t5init_s42_20261025` 的 final。它不参与第 4 节的判定；如果有空余资源，按同一 harness 跑 E1，结果单独列出。
- **RAX**：程序 bundle `rax-t5-program-vN`（`rax_t5_20261026/program/`）。在它第一次跑 E1 或 E2 之前，用补充文件记录 bundle sha。
  - 程序的常数只来自 SimData train 划分、官方站台与文档，以及 explore 集。
  - 感知标定只用 train 示范画面。
  - 程序交付时只读官方观测。

## 2. 评测

- **E1（主）**：冻结的 `eval_latest_20261025/t5/closed_loop_t5.py`（sha a461b93f…，不改）。
  - 每变体 6 条 validation 示范第 0 帧，标称，seed 42，210 s。
  - 夹爪层：主结果用 v1，`direct` 做敏感性对照（gripper_layer.py 64b49511…，contact_table.json 371b12fb…）。
  - RAX 经 AutoDL 本机（127.0.0.1）的 CPU tower-infer-v1 shim 接入，track 用官方 T5 30 Hz（5-2 3fb1d885…，5-3 c4ccc3dd…）。
- **E2（鲁棒性开发集）**：`scenes/dev_t5_v1.json`（sha a3a20690…，2026-10-26 00:57:35Z 冻结，早于程序任何仿真运行）。
  - 每变体 18 个场景：标称 ×2，加 8 种扰动 ×2（轻、重、不均、滑、高摩擦、平移、逐层错位、组合）。tower_lab 没有光照扰动，所以缺这一类。
  - 底座为 validation 示范，每个场景按 seed 重置 `env._rng`，两方看到相同的扰动参数。
  - harness 为 `eval/closed_loop_t5_scenes.py`（sha bc51a9ec…；之后若改动，以补充文件写明新 sha），夹爪层 v1。
  - RAX 进程内运行（`inproc`，只在程序观察时渲染；渲染不推进物理）。
  - BC 经 websocket 跑：需要一张空闲 GPU 起评测服务（不碰 GPU7 的官网服务）。资源不够时 E2 只报 RAX，判定只用 E1。
- **计分**：tower_lab 计分代理（官方阈值：目标 5 mm/5°，墙/顶不倒，静置 2.0 s），记为 `success_final`。
  - 每变体报成功数和 Wilson 95% 区间。
  - 逐场景配对，不一致的场景做精确 McNemar，只报告，不作门槛。
  - 次要指标：插入完成数（ops）、墙块最大位移、目标误差。

## 3. 版本规则

- explore 集只用 train 底座，可以随意迭代程序；E1、E2 从不用于开发。
- bundle 冻结后才能跑 E1/E2。如果之后出了新版本，要在新冻结的留出集 `dev_t5_v2` 上评（跑之前冻结），不能在 dev_t5_v1 上调参，也不能按 dev_t5_v1 的结果挑版本（做法同 T4 的 AMEND1/AMEND2）。
- 在 E1/E2 上跑过的每个版本都要报告。

## 4. 判定（对比结果决定什么）

- 每个变体按“E1 + E2 中两方都跑过的场景”合计成功数比较。成功更多的一方，作为该变体官网提交的**首选**；打平时以 E1 成功数定先后，仍平则两方都建议。
- 是否提交、提交顺序、加路由，都由用户决定。官网同一时间只评一个，最多排 6 个。
- RAX 在任何场景出现程序异常（runner error）时，判定前要写明异常原因。

## 5. 已知限制

- 复刻的夹爪层是非官方重建，4 条验收里有 1 条没过（eval-latest PREREG_T5_AMEND1）。
- T5-2 的复刻偏悲观：示范自身回放只有 4–6/12 成功（2 mm 间隙加凸包碰撞体，墙会被挤出）。
- T4/T5 都没有官网成绩可以校准复刻。
- 程序是“模板加感知重定向”：一律按示范的抓取与插入路径执行，不针对任何具体场景写逻辑。
