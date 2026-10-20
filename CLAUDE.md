# Claude Code 项目说明

## 已确认的场景预览渲染方法

2026-10-19 用户确认：后续独立场景预览默认采用 `rebuilt_wood_ao_off_preview_v1`（重建木块材质网络 + AO关闭）。规范与权威实现见 [docs/ISAAC_RENDERING_STANDARD.md](docs/ISAAC_RENDERING_STANDARD.md)。执行渲染任务前读取并复用，不修改冻结评测、策略观测或训练数据生成管线。

## 接手顺序

开始工作前依次阅读：
1. `AGENTS.md` —— 协作硬性约束（中文回复、凭证不落盘、环境固定只改 policy、不覆盖服务器其他项目等），对 Claude Code 同样有效。
2. `HANDOVER_CLAUDE_20261013.md` —— 从 Codex 研究线程交接过来的背景、当前进度与下一步。
3. `PROJECT_LOG.md` —— 执行记录（权威）。完成阶段后在此更新状态与证据。

服务器：`ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" root@101.132.253.253`，训练目录 `/nvme4/tower-challenge-training`。
在用户明确排任务之前，只做只读检查与汇报。

## Codex / Claude 共享交接入口（2026-10-19）

每次接手先读 `docs/COLLABORATION.md`、`docs/collaboration/tasks/` 中的相关任务及 `PROJECT_LOG.md` 最新条目，并遵守 AGENTS.md 的跨端同步规则。上述 2026-10-13 交接文件仅是历史背景，不代表最新状态。运行中的会话也应在新操作和资源变更前重读共享记录；记录已有任务归属、用户新决定、阶段结果和下一步，避免与 Codex 重复工作。首次读取后在自己任务记录中注明已接入共享协作机制。
