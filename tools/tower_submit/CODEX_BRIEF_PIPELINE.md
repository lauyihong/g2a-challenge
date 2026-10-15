# Codex 任务：给 tower_submit 加一键「提交 → 等资格检查 → 排队 → 等评测 → 拉结果」

工作目录：`C:\Users\arche\Documents\tower-challenge`。先读 `AGENTS.md`、`tools/tower_submit/README.md`、`tools/tower_submit/tower_submit.py`、`tools/tower_submit/test_tower_submit.py`、`submission_automation_20261015/API_NOTES.md`（开头一节是用户登录后的实测结论）。

## 现状

`tools/tower_submit/tower_submit.py` 已有 whoami / endpoints / runs / save-endpoint / check / queue / retry / result / watch，写操作默认 dry-run，加 `--execute` 才发送。用户已用账号文件登录实测过 `/auth/login`、`/me`、`/endpoints`、`/submissions`，结构与 API_NOTES 一致。`/tracks`、preflight、所有写接口、`/results` 的逐 episode 字段尚未实测。

现在每一步都要用户手动接着跑。目标是一条命令跑完整个流程，用户只需在开始时决定是否加 `--execute`。

## 要做的

在 `tower_submit.py` 新增子命令 `submit`：

```
tower submit --endpoint <ID|显示名> [--model <路由名>] [--precheck] [--execute]
             [--check-interval 15] [--watch-interval 60] [--timeout-hours 12] [--out-dir official_results]
tower submit --resume <submission_id> [...]
```

流程：

1. 选 endpoint（复用 `select_endpoint`）和 Task3-2 / 10 Hz track（复用 `select_track`）。
2. 读该 endpoint + 当前 track id/version 的 latest preflight。已 `passed` 就跳过检查；否则发起 Check（复用现有逻辑），轮询到 passed / failed。failed 就打印脱敏失败详情并退出。
3. 排队前检查：qualification passed、队伍 queued+running < 6；`--precheck` 时运行现有本地握手检查。
4. 发 `POST /submissions`（带 Idempotency-Key）。POST 响应结构未实测：记下提交前 `runs` 的 submission_id 集合，提交后在 `runs` 里找到新出现的、`model_name` 等于该 endpoint 显示名的那一条作为本次 run；找不到或不唯一就停止并提示用户用 `runs` 核实，绝不再次 POST。
5. 轮询这条 run，直到 `evaluated` 或 `failed`，每次状态或 episode 进度变化打印一行带时间戳的进度。默认 60 秒，不低于 15 秒；超过 `--timeout-hours` 只停止本地等待，不取消官网任务。
6. `evaluated`：用现有 `export_result` 把结果写到 `<out-dir>/<显示名>_<submission_id前8位>_<UTC时间>.json`（目录不存在就创建，不覆盖已有文件），并在终端打印 TSR/GSR/PSR/LHPR/ODR。
7. `failed`：打印 `retry_allowed`、`retry_reason`、进度，提示用户可用 `tower retry --run <id> --execute`。**不要自动 Retry。**
8. `--resume <submission_id>`：跳过 1–4，直接从第 5 步接着等这条 run。

每一步开始前打印一行说明正在做什么。dry-run（不加 `--execute`）时：走完 1–3 的只读检查，打印将要发的 Check / 排队请求，然后停止，不轮询、不发 POST。

## 长时间等待的会话续期

排队加评测可能要几个小时，会话可能过期。只针对**用账号文件登录**的情况：GET 请求遇到 401 时，重新登录一次再重试这一个 GET；连续两次 401 就停止。POST 遇到 401 一律不重试、不重新发送，提示用户先用 `runs` 核实。使用 `TOWER_SESSION_COOKIE` 时保持现状（401 直接停止）。

## 其他要求

- 进度同时追加写到 `<out-dir>/<submission_id>.log`，内容只含时间、状态、进度、指标，不含 URL、cookie、CSRF、密码。
- 复用并保持现有的脱敏、写请求白名单、1 秒请求间隔、未知状态即停止等保护，不要放宽。
- 在 `test_tower_submit.py` 补离线测试：完整成功流程、已 passed 跳过 Check、Check failed 停止、POST 后找不到新 run 时停止且不重发、评测 failed 不自动 Retry、--resume、GET 401 续期一次成功、连续 401 停止、POST 401 不重发、dry-run 不发 POST 也不轮询、日志文件不含合成密钥。
- 更新 `tools/tower_submit/README.md`：加 `submit` 的用法，以及「第一次真实使用建议」。
- 用 `powershell -NoProfile -ExecutionPolicy Bypass -File tools\tower_submit\tower.ps1 selftest` 跑测试，全部通过。

## 硬性禁止

- 不要读取 `submission/TOWER_ACCOUNT_PRIVATE.txt`，不要登录官网，不要对 `challenge.tower-benchmark.com` 发出任何请求（包括 GET）。所有验证都用离线测试里的模拟响应。
- 不要连接服务器或模型服务，不要运行 `check_task32_endpoint.ps1`。
- 不要改与本任务无关的文件，不要提交 git commit。

## 交付

最后的回复用中文简述：新增了什么、测试结果、还有哪些行为只能等用户实测才能确认。
