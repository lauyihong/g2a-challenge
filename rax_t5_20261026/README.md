# rax_t5_20261026：Task5 RAX-lite 程序化 policy（与 T5 BC 并行对比）

任务记录：`docs/collaboration/tasks/rax-t5-20261026.md`。预登记：`PREREG_T5_COMPARE.md`（sha cb9ce735…）。
所有仿真数字都是**本地复刻代理（Isaac Lab tower_lab + 非官方重建夹爪层），不是官方成绩**。

## 方法

RAX 流程：用工具探索，把探索结果编译成程序，无人值守预演，最后做冻结评测。

- **learn-from-experts**（`export/prior_plan_t5.py`，只用 SimData train，每变体 44 条）：
  - 生成器的抓取固定在源块坐标系里：合拢时工具点在 44 条示范间的离散 ≤0.09 mm。
  - 块在手中的位姿固定：离散 ≤0.04 mm、≤0.07°。
  - 抓取之后的路径都固定在目的地塔坐标系里。每条示范的目的地塔和源塔各自整体平移 ±3 mm（`tower_jitter_m`，无偏航），目标点 = 两墙中点。
  - 模板 = 每变体长度取中位的 train 示范：5-2 用 ep71，5-3 用 ep3。按生成器自己的阶段事件切段（approach / close / lift / transport / place / release / push / settle / park）。
- **感知**（只用 RGB，两路静态相机）：
  - `program/perception_t5.py`：rax-t4 的边缘对齐打分改为亚像素采样。
  - 目的地塔：墙加顶作为刚体模型，只拟合平移。
  - 源块：拟合 (dx, dy, dyaw)。
  - 两路相机的主点用 train 画面做了标定（各约 0.5 px，`export/calib_static_t5.py`）。
  - train 画面上的精度：目的地 ≤0.75 mm，源块 ≤0.65 mm / 0.25°（`out/perception_check_train_t5b.json`）。
- **程序**（`program/controller_t5.py`，常数及来源见 `program/constants_t5.py`）：
  1. 开局感知一次目的地平移；每块开始时感知一次源块位姿。
  2. 工作臂的模板工具路径在抓取前随源块移动，搬运中混合过渡到目的地坐标系；放置、松手、推入、后退都在目的地坐标系里；停靠时撤掉修正。
  3. 每行都用 IK 重解，以模板行为种子。
  4. 抬起后用观测到的夹爪宽度验证抓取，失败就重抓一次（张开、重新感知、重走下降段）。
- **交付**：`shim/serve_program_t5.py` 是 tower-infer-v1 端点，只用 CPU，复用冻结的 adapter；`shim/start_endpoint_t5.sh` 启动它。程序只读官方观测（输入审计：`tests/audit_inputs_t5.py`）。

## 文件

| 路径 | 内容 |
|---|---|
| `export/` | 模板与先验、训练关键帧导出、感知检查、相机标定、目的地模型探索 |
| `program/` | 交付的程序（冻结副本在 `bundles/<name>/`） |
| `eval/closed_loop_t5_scenes.py` | 场景清单（含扰动）上的闭环 harness，可接 ws 端点或进程内程序 |
| `eval/e1/` | E1 用的冻结 `closed_loop_t5.py` 及其依赖，与 eval-latest 逐字节相同 |
| `eval/analyze_t5.py` | 开发分析（特权真值，程序看不到） |
| `scenes/` | `explore_t5_v1`（train 底座）、`dev_t5_v1`（validation 底座，冻结） |
| `tests/` | CPU 端到端测试、shim 协议测试、输入审计 |
| `tools/` | 槽位锁启动器、队列、bundle 冻结 |
