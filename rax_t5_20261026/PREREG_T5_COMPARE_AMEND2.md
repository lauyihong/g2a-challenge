# 预登记补充 2：E2 harness 只为提速的改动（rax-t5-20261026）

写于 2026-10-26 02:2x UTC，仍在程序第一次跑 E1 或 E2 之前。`PREREG_T5_COMPARE.md`（cb9ce735…）与 AMEND1（834bb9db…）不改。

- `eval/closed_loop_t5_scenes.py` 新 sha 为 5c9876f3…（AMEND1 写的是 cace1422…）。唯一改动：进程内运行时，程序可以请求不带图像的观测（`ctx.observe(images=False)`，用于 v2 起的关节闭环），harness 这时跳过渲染，只返回关节、夹爪宽度等字段。
- 只要程序要图像，渲染内容与之前完全相同；物理、扰动、夹爪层、计分都不变。
- websocket 模式（BC、shim）不受影响：每次请求仍带完整的四路图像。
- `program/runtime.py` 也相应加了 `observe(images=True)` 参数。shim 路径收到的是评测方发来的完整观测，这个参数对它没有作用。
