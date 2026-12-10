# Branch guide / 分支导航

Snapshot: 2026-12-10, before the navigation-only update.

| Branch | Snapshot commit | Purpose / 用途 | Relation to main at snapshot |
|---|---|---|---|
| [main](https://github.com/lauyihong/g2a-challenge/tree/main) | `6ee491a` | Early experiment tree and challenge documentation / 早期实验与比赛文档 | Default branch |
| [sakai-verification](https://github.com/lauyihong/g2a-challenge/tree/sakai-verification) | `a5f5ffb` | Evaluated submissions, manifests, training entry points and verification / 最终送审与复现入口 | Separate history; no common ancestor |
| [t4-push-strokes-20261026](https://github.com/lauyihong/g2a-challenge/tree/t4-push-strokes-20261026) | `6d6b239` | Task4 BC push-stroke phase input and comparison tools / T4 BC 阶段输入与比较 | 2 commits ahead; [PR #1](https://github.com/lauyihong/g2a-challenge/pull/1) |
| [rax-t5-20261026](https://github.com/lauyihong/g2a-challenge/tree/rax-t5-20261026) | `0937ca3` | Task5 RAX program and BC comparison / T5 RAX 程序与 BC 比较 | 1 commit ahead; [PR #2](https://github.com/lauyihong/g2a-challenge/pull/2) |

For RAX-AM, start from **sakai-verification**. The T4 and T5 branches preserve specific earlier experiments; their names do not identify the final RAX-AM models. The existing pull requests are historical proposals, not evidence that those experiments were merged or adopted.

查阅 RAX-AM 请优先进入 **sakai-verification**。两个任务分支保存早期实验，不能仅凭分支名把它们当作最终模型；已有 PR 的存在也不代表实验已合并或被最终策略采用。

## Evaluated implementation

Use [MAPPING.md](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/MAPPING.md) to resolve each submission and task variant to its exact code and checkpoint. [CHECKPOINTS.md](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/CHECKPOINTS.md) records the external weight revision. [VERIFICATION_20261111.md](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/VERIFICATION_20261111.md) records the historical CPU/protocol checks and their limits.

The verification branch has its own repository layout (`tree/`, `env/`, `scripts/`, `tools/`, `report/`). Preserve that layout and the recorded bytes when checking historical submission identities. Windows line-ending conversion can change hashes.

送审分支具有独立目录布局与历史。核对比赛身份时保留原布局和字节；Windows 换行转换可能导致 SHA 不一致。

## Working on improvements

Create a feature branch from the implementation you intend to change, and name that base in the PR. A documentation PR can target `main`; a change to the evaluated implementation should start from `sakai-verification` and explicitly distinguish the new model/code identity from the historical one.

The separate histories should be reviewed as separate sources. A future release can extract the required components with provenance. This navigation change does not merge the histories, alter the default branch, close existing PRs or remove experiments.

改进时从目标实现建立功能分支，并在 PR 说明基线；新的代码或权重必须有新的身份。后续整理发布版可按来源提取组件，本次仅补导航，保留原分支与实验记录。

See [Contributing](../CONTRIBUTING.md) for reproducibility information to include.
