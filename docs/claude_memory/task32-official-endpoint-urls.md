---
name: task32-official-endpoint-urls
description: 官网提交用的 Task3-2 模型 wss URL 存在哪、哪些路由在线、怎么核对（URL 本身就是凭证，回复和日志里不能写全）
metadata:
  node_type: memory
  type: reference
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-19T18:35:30.031Z
---

**本地连接单** `submission/TASK32_MODELS_PRIVATE.txt`（已 gitignore）。URL 路径形如 `/policy/<路由名>/<密钥>`，完整路径就是访问凭证，官网不需要单独的 API key。

**2026-10-15 在线的路由**（网关 routes.json）：
- `pi05` → `task32-pi05-s42-v1`：最早的全量微调 π0.5，第 1750 步。
- `act` → `task32-act-s43-v1`：冻结的 ACT。
- `pi05-a15k` → `task32-pi05-A15000-v1`：模型 A。补跑没结束之前不能动它。
- `pi05-g42h` → `task32-pi05-G15000events-hold100-v1`：G42 加完成后保持。10-15 02:47 UTC 由用户执行 `enable_public_route_v3.py` 上线，后端是 9209。这个进程同时给 Isaac 复刻环境用。

- `pi05-e2hc` → `task32-pi05-E2place3-hold100-camfix-v1`（GPU7:9211）和 `pi05-e1hc` → `task32-pi05-E1cont7500-hold100-camfix-v1`（GPU6:9213）：2026-10-17 约 17:00 UTC 由用户运行 `deployment/task32_v4_20261016/enable_public_route_v4.py` 上线（一次一条，间隔 2 分钟以上）。服务器端公网自检与本机握手均通过。本机连接单里已追加这两条 URL（核对方式：比对哈希，不打印）。
- 上线脚本带 `--rollback <key>`，只删除该 key 对应的那一条路由。不要直接拷回 routes.before_v4 备份，那样会把所有 v4 路由一起删掉。

**2026-10-17 已关停后端**（用户确认这些模型都已评测完）：tower-task32-pi05（9105）、tower-task32-act（9106）、tower-task32-v2-a15k（9205）、tower-task32-v3-g42（9208）、tower-task32-v3-g42h（9209），以及 tower-replica-tunnel 和 tower-v007-act-tunnel。
- 网关里对应的 4 条路由（pi05、act、pi05-a15k、pi05-g42h）仍在，但后端已断。等 E1/E2 评测结束、可以重启网关时再清理。
- 启动命令存档在服务器 `evaluation/pi05_v4_20261015/tmp/stopped_units_20261017.txt`。
- 仍在运行：e1hc、e2hc、e2h（GPU7，等 E2 评完再关）、网关、隧道、tower-minimal-policy/tunnel（最早的 hold 端点，按用户早先的要求保留）。

**2026-10-19 18:31 UTC 新增多任务路由**：`pi05-mt` → `task123-pi05-MT30000-camfix-v1`（GPU5:9260，单元 `tower-task123-mt-camfix`，官方 Task1–3 10 Hz track）。
- 由用户运行 `deployment/task_mt_20261017/enable_public_route_mt.py` 上线。服务器端公网 6 变体自检通过。
- URL 在本机连接单第 55–58 行。
- 这一条只用于官网的“Task1–3 · six tasks”加 10 Hz 选择，`tools/tower_submit` 不支持，要走网页。
- 评测进行中不要再对它点 Check：路由上限 12，8 个 worker 加 6 个探测可能超限。

**已下线**：`pi05-y30k`、`pi05-z30k-ema`。路由已删，后端已停。连接单里这两行的 URL 已失效。

**服务器位置**：
- 网关、路由、私有文件都在 `/nvme4/tower-challenge-training/deployment/task32_20261012/private/`：`routes.json`、`public_probe_config*.json`、`SUBMISSION_PRIVATE.txt`、`V3_MODELS_PRIVATE_pi05-g42h.txt`。
- 模型服务都是 systemd 临时单元：`tower-task32-v2-a15k`、`tower-task32-v3-g42h` 等。服务器重启后不会自动恢复。

**核对方法**：
- 本机只做握手：`powershell -NoProfile -ExecutionPolicy Bypass -File tools/check_task32_endpoint.ps1 -Model <路由名>`。
- 服务器带推理：`deployment/task32_20261012/public_probe.py --config private/<config>.json --output <新文件>`。

**注意事项**：
- 除 `pi05-mt`（Task1–3 六个变体）外，端点只支持 Task3-2、10 Hz。
- 域名来自免费的 Cloudflare Quick Tunnel（`tower-task32-tunnel.service`）。隧道进程一重启域名就变，所以给 URL 之前先确认 NRestarts=0。
- 改网关路由要重启网关，这件事由用户本人执行；重启前要确认官网上没有排队、运行中或待补跑的条目（见 [[official-eval-unavailable-use-local-sim]]）。
- 回复里 URL 一律打码，只指向连接单文件。

- 2026-10-19: the user approved retiring tower-task32-v4-e2h (legacy non-camfix E2, port 9210); the unit was stopped. The gateway route pi05-e2h is now dangling. Clean it up at the next gateway restart, which needs no pending official evaluations.
- 2026-10-20: three new Task3-2 official-eval endpoints were started (serve_v6, mean8, hold100, camfix), all localhost:
  - pi05-e1m8 on GPU6, port 9214;
  - pi05-e6m8 on GPU7, port 9215;
  - pi05-auxm8 on GPU6, port 9216.
  The user adds each public route with deployment/task32_v6_20261020/enable_public_route_v6.py --confirm-no-pending-evaluations <key>. Run one route per invocation, at least 2 minutes apart. Each run restarts the gateway. The script writes the URL to private/V6_MODELS_PRIVATE_<key>.txt.
