# 预登记补充 4：BC 方 5-3 的 E1 采用 grip-state-cls 的对照组（rax-t5-20261026）

写于 2026-10-26 03:0x UTC。写的时候本会话**没有看过** grip-state-cls A/B 的任何结果，本任务自己的 E1/E2 也还没有一局出结果。

- grip-state-cls 的 T5-3 A/B（`grip_state_20261025/t5ab/PREREG_T5AB.md` dc5bd05f… 及其 AMEND1/2）里，对照组（无 guard）的设置是：
  - 服务：冻结 `serve_t45n30pt.py` 的 main 原样运行，identity sha256:12612fce…，与本预登记的 BC 方（GPU7 官网配置：best、mean8、identity 朝向、events3）相同；
  - harness：冻结 `closed_loop_t5.py` 的原样副本，每局单独一个进程；
  - 场景：同样的 6 条 T5-3 validation。
- 因此：**BC 方 5-3 的 E1（夹爪层 v1）采用该对照组的 6 局结果**，条件有两个：
  1. 它的 seed、时长、夹爪层与本预登记一致（seed 42、210 s、v1），我会核对它的 run.json；
  2. 它通过自己预登记的有效性检查。

  任一条不满足，本任务自己重跑。
- BC 方 5-2 的 E1 由本任务自己跑：每局一个进程，服务用冻结的 run_serve_t45n30pt.sh。等有空闲 GPU（GPU2/3 在 tower-train-t5cpt 结束后）再起，不碰 GPU5/GPU7 上的官网端点。
- BC 方 `direct` 层的 E1、BC 方的 E2，视资源而定；没跑的话，判定只用已有的部分（原预登记第 2 节已写）。
