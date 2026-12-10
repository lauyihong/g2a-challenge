# Contributing / 参与说明

Start with the [branch guide](docs/BRANCHES.md). The evaluated RAX-AM implementation is on `sakai-verification`; the default branch also contains earlier experiments.

We welcome reproducibility reports and focused improvements. Open an [issue](https://github.com/lauyihong/g2a-challenge/issues/new) to describe a result, failure or proposal, or submit a focused PR against the relevant implementation branch.

## Useful starting points

| Topic | What to compare | What to report |
|---|---|---|
| Teacher augmentation | Direct demonstration learning vs. RAX-retargeted training | Same split and training budget; held-out results; generated-data provenance |
| Smaller action models | A smaller executor/selector vs. a fixed baseline | Parameter count, weights size, whole-system latency and paired task results |
| Failure recovery | A documented teacher failure and a candidate repair | Reproduction conditions, successes and failures, and effects on previously successful cases |

教师增广、动作模型压缩、可复现失败修复都适合作为参与入口。这些是开放研究问题，现有代码尚未证明自主迭代可以稳定超越教师。

## Include with a report

- Branch and commit; checkpoint revision / hashes; exact task and variant.
- Installation and launch commands, dependency versions and hardware.
- Data split and scene manifest / seeds, with train and evaluation data kept separate.
- Whether the result is an offline metric, protocol probe, local simulation rollout or official evaluation.
- Evaluation count, all completed outcomes and any crashes or timeouts.
- For a comparison: the same environment, observation contract, scenes and scoring rules for both methods.
- Any training-only privileged labels, teacher modifications or synthetic data used.

说明分支与模型身份、运行环境、数据划分和评测口径。协议通过与动作拟合误差不能代替真实任务成功率；改进应报告全部配对结果及失败情况。

## Pull requests

Keep changes focused and explain the problem, resulting behavior and checks performed. Reference the baseline being changed. Preserve historical evaluated bundles; give changed policy code or weights a new identity. For performance claims, provide evidence beyond software tests.

The portable raw-data-to-training workflow and autonomous improvement loop are still being organized. Existing scripts may require historical preprocessing and path configuration; report these gaps rather than assuming a fresh-machine reproduction has passed.

## Data and attribution

Reference the official dataset and asset sources and preserve their terms and attribution. Do not include credentials, private endpoint URLs or data you are not permitted to redistribute. This guide does not assign a new license to the historical code, weights or third-party assets; licensing for a consolidated release remains to be documented.
