---
name: tower-submit-cli
description: 官网提交/拉结果的命令行工具 tools/tower_submit（账号文件登录、写操作默认 dry-run），谁来运行、哪些接口已实测
metadata:
  node_type: memory
  type: reference
  originSessionId: 907b7d44-015f-4bea-99f2-cd23ff723fa2
  modified: 2026-10-15T05:27:45.216Z
---

- 位置：`tools/tower_submit/`（2026-10-15 提交 4553c68）。启动：`function tower { powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\tower_submit\tower.ps1 @args }`，`tower selftest` 跑离线测试。
- 子命令：whoami / endpoints / runs / save-endpoint / check / queue / retry / result / watch，以及一键 `submit`、`videos`（默认只下四路拼接视频）（Check→排队→等评测→导出到 official_results/，`--resume <id>` 只等待和导出；10-15 由 Codex 加，57 项离线测试，未提交 git）。save-endpoint、check、queue、retry 不加 `--execute` 只打印请求。
- 登录：用户自己在 `submission/TOWER_ACCOUNT_PRIVATE.txt` 写了 email/password（gitignore）。登录不需要验证码；会话只在进程内存。`TOWER_SESSION_COOKIE` 优先。
- 已实测（用户本人跑）：login、/me、/endpoints、/submissions、/results（逐条明细在 `episode_metrics`，以 attempt_id 为键，需视频列表的 trial_index 才能对应 repeat）。未实测：/tracks、preflight、所有写接口、视频。逆向证据在 `submission_automation_20261015/API_NOTES.md`。
- 网页上的「unfinished」不是接口状态：A15000 那条接口里是 `failed` + `retry_allowed=true`，4/10。

**Why:** 用户要自动化官网提交和拉数据；账号密码是用户本人放的。

**How to apply:** 需要登录的命令（含只读的）请用户自己跑并贴输出；我不读账号文件。带 `--execute` 的命令每次都要用户本人决定。相关：[[official-eval-unavailable-use-local-sim]]、[[task32-official-endpoint-urls]]。
