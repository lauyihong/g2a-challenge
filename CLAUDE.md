# Claude Code 项目说明

开始工作前依次阅读：
1. `AGENTS.md` —— 协作硬性约束（中文回复、凭证不落盘、环境固定只改 policy、不覆盖服务器其他项目等），对 Claude Code 同样有效。
2. `HANDOVER_CLAUDE_20261013.md` —— 从 Codex 研究线程交接过来的背景、当前进度与下一步。
3. `PROJECT_LOG.md` —— 执行记录（权威）。完成阶段后在此更新状态与证据。

服务器：`ssh -i "$env:USERPROFILE\.ssh\aliyun_tower_deploy" root@101.132.253.253`，训练目录 `/nvme4/tower-challenge-training`。
在用户明确排任务之前，只做只读检查与汇报。
