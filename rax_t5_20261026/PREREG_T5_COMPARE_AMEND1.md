# 预登记补充 1：评测框架的中途自动重置缺陷（rax-t5-20261026）

写于 2026-10-26 01:2x UTC，在程序第一次跑 E1 或 E2 之前。到这一刻为止，程序只在 explore 集（train 底座）上跑过。原预登记 `PREREG_T5_COMPARE.md`（sha cb9ce735…）不改，本文件补充以下改动。

## 发现

- 现象：explore 批次（一个进程连跑多个场景）里，第 2 个场景在 19.9 s、第 3 个在 39.9 s，关节和方块同时跳变：方块回到 z = 75.0 mm，工具速度瞬时 1.4 m/s。
- 原因：tower_lab 的 `TowerEnv.reset_to()` 不清零 DirectRLEnv 的 `episode_length_buf`，而 `episode_length_s` 设为 210 + 20 s。一个进程里的第 k 局（k ≥ 2）在 (k−1)×20 s 处判为超时，DirectRLEnv 自动执行 `_reset_idx`，把环境瞬移到随机一条 train 示范的初始态，策略还在继续发指令。
- 影响范围：冻结的 `eval_latest_20261025/t5/closed_loop_t5.py`（sha a461b93f…）一个进程连跑 6 条 validation。eval-latest 的 BC 结果 `results/cl_v1|cl_direct` 中，每批第 2–6 局都在 19.9 / 39.9 / 59.9 / 79.8 / 99.8 s 出现跳变（已逐局核实），24 局里只有 4 局（每批第 1 局）干净。因此 BC 的 E1 已有结果不能直接复用。

## 改动

1. **E1 的调用方式**：冻结的 `closed_loop_t5.py` 文件不改，但每局单独起一个进程（`--episodes` 只给一条）。两方（BC、RAX）都这样跑。
2. **BC 的 E1 重跑**：按第 1 条的方式重跑每变体 6 局，夹爪层用 v1（`direct` 视资源而定）。eval-latest 每批第 1 局的旧结果只作复现性对照，不计入。BC 的评测服务按原预登记，用一张不碰 GPU7 的空闲 GPU 起。
3. **E2 的 harness**：`eval/closed_loop_t5_scenes.py` 新 sha 为 cace1422…（原 bc51a9ec…）。只改了两处：每个场景 `reset_to` 之后执行 `env.episode_length_buf[:] = 0`；每步之后断言 `not env.reset_buf.any()`，一旦发生自动重置立即报错，不会产出被污染的结果。场景、扰动采样、夹爪层、渲染、计分都不变。
4. 之前用旧 harness 跑的 explore 批次 ex2，从第 2 个场景起作废，用新 harness 重跑为 ex3。explore 本来就不计入判定。

其余条款（两方、场景、计分、版本规则、判定）不变。
