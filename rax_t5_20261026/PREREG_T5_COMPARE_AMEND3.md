# 预登记补充 3：RAX 参评版本冻结（rax-t5-20261026）

写于 2026-10-26 02:5x UTC，在程序第一次跑 E1 或 E2 之前。

- **RAX 方 = bundle `rax-t5-v3`**（`bundles/rax-t5-v3/`，文件清单 sha `bundles/rax-t5-v3.sha256`，清单本身的 sha a9047b4f…），程序版本 `rax-t5-program-v3`。
- v1→v3 的改动全部来自 explore 集（train 底座），E1/E2 没有用过：
  - v2：放置到推入阶段加关节闭环，修正负载下垂（heavy_00）；
  - v3：第二块前用侧墙重测目的地，只取横向分量（high_friction_00）；闭环只读关节；闭环限幅 6 mm。
- 冻结后的门：两个变体的输入审计 PASS（`out/audit_inputs_rax-t5-v3_task5-{2,3}.json`，Aliyun）；shim 协议测试 PASS（`out/test_shim_rax-t5-v3.json`，websocket 返回行与进程内逐位相同）。
- explore 上的表现（只作参考，不进判定）：
  - 5-3：v1 共 10 局成功 7 局；v3 在 heavy 上 2/2，high_friction 0/2，combined 0/1。
  - 5-2：v3 的 nominal_00 块已插到位，但墙被挤出（复刻的已知缺陷，示范回放也有 8/12 次挤墙）；lightweight_00 成功。
