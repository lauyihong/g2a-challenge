# Codex 任务：逆向 TOWER 官网提交页面，写自动提交脚本

工作目录：`C:\Users\arche\Documents\tower-challenge`。先读 `AGENTS.md`（凭证不落盘等硬约束对你同样有效）。

## 目标

现在官网上的「保存 endpoint → Check endpoint → 等 Qualification passed → Queue evaluation → 看进度 → Retry failed episodes → 看结果」全是用户在浏览器里手点。
请通过分析官网前端（https://challenge.tower-benchmark.com）弄清它背后调用的 HTTP/WebSocket API，然后写一个命令行脚本，把这些步骤自动化。

## 已知背景

- 官方文档已抓取到 `official_docs_20261015/text/*.md`（重点：`walkthrough.md`、`qualification.md`、`results.md`、`getting-started.md`）。提交流程、状态名（queued / checking / passed / running / evaluated / unfinished / failed）、每队最多 6 个排队或运行中的评测、Retry 只重跑失败条等规则都在里面。
- 我们只提交 Task3-2、10 Hz。模型 URL 在本地连接单 `submission/TASK32_MODELS_PRIVATE.txt`（gitignore；完整 URL 本身就是凭证，**任何输出、日志、报告里都不许出现完整 URL**，只能写路由名如 `act`、`pi05-a15k`，或打码）。
- 现有的端点自检脚本 `tools/check_task32_endpoint.ps1` 展示了怎么从连接单按路由名读 URL 而不打印它；新脚本照这个方式读。
- 注册时有人机验证（security verification）。**登录不要自动化**：脚本应从运行时环境变量（例如 `TOWER_SESSION_COOKIE` 或前端实际使用的 token 形式）读取用户从自己浏览器拷来的会话凭证，不写入任何文件，不打印。

## 工具建议：优先用 REA

你的配置里已接入 REA 逆向工具（MCP 服务器名 `rea`，https://rea.tools/）。建议用它来做下面的逆向：映射 bundle 里的模块、路由和 API 调用，追踪从「Check endpoint / Queue evaluation / Retry」按钮到实际请求的调用链；在未登录状态下用它的浏览器/运行时观察功能记录公开页面加载时发出的请求。
使用 REA 时下面的硬性禁止同样适用：不登录、不操作需要登录的页面、不触发任何改变状态的请求。若 REA 不可用或报错，在报告里说明原因，改用下面的手工方式继续，不要自行安装或升级任何东西。
API_NOTES.md 里请注明每条结论是 REA 得出的还是手工分析得出的。

## 第一步：静态逆向（只读）

1. 用 node 的 `fetch`（或 curl）下载官网首页 HTML 及其引用的 JS/CSS bundle、source map（若公开）、`manifest`、`robots.txt` 等公开静态资源，存到 `submission_automation_20261015/raw_site/`，并写一个 `MANIFEST.json`（URL、状态码、sha256、抓取时间）。下载下来的 JS 只当数据读，**不要执行它**，也不要在那个目录里运行任何解释器。
2. 从 bundle 里找出：API base URL、每个接口的方法/路径/请求体/响应结构、鉴权方式（cookie、Bearer、CSRF 头、Turnstile token 等）、轮询或 WebSocket/SSE 推送机制、错误码和状态枚举、track.json 下载接口、视频/结果接口。
3. 未登录状态下，只允许对明显只读的公开接口发 GET 来确认响应结构（例如健康检查、公开排行榜），总共不超过 20 个请求，间隔 ≥1 秒。

产出 `submission_automation_20261015/API_NOTES.md`：每个接口一节，标明证据（bundle 文件名 + 附近代码片段的简短引用）以及「已用请求确认」还是「仅静态推断」。

## 第二步：写脚本

在 `submission_automation_20261015/tower_submit.py`（Python 3，只用标准库 + `requests`/`websockets` 这类常见库，写清依赖）实现子命令：

- `whoami`：用会话凭证读当前队伍信息，验证凭证有效。
- `endpoints`：列出已登记的 endpoint。
- `save-endpoint --model <路由名> --name <显示名>`：从连接单读 URL 并登记。
- `check --endpoint <id|名> --task Task3-2 --rate 10`：发起 Check endpoint，并可 `--wait` 轮询到 passed/failed，失败时打印失败详情。
- `queue --endpoint ... --task Task3-2 --rate 10`：排队评测。排队前检查：该 endpoint 对这组任务/频率已 qualification passed；当前队伍排队+运行中的评测数 < 6；可选 `--precheck` 先调用 `tools/check_task32_endpoint.ps1 -Model <路由名>` 确认服务在线。
- `runs`：列出评测及状态、episode 进度（表格输出）。
- `retry --run <id>`：对符合条件的评测执行 Retry failed episodes。
- `result --run <id> [--json out.json]`：下载逐条统计（TSR/GSR/PSR/LHPR/ODR 及每条 episode 计数）存成 JSON，便于和本地仿真对照。
- `watch`：轮询 `runs` 直到没有排队/运行中的评测，间隔默认 60 秒，可调，不低于 15 秒。

要求：
- **所有会改变官网状态的子命令（save-endpoint、check、queue、retry）默认是 dry-run**，只打印将要发送的方法、路径和请求体（URL 和凭证打码）；必须显式加 `--execute` 才真正发送。
- 凭证、完整模型 URL 绝不写入日志、文件或标准输出。
- 遇到 401/403、限流或未知状态时直接报错退出，不重试轰炸。

## 硬性禁止

- 不要登录、不要注册账号、不要尝试绕过人机验证。
- 不要对官网发出任何改变状态的请求（POST/PUT/PATCH/DELETE 等），哪怕你认为无害；脚本做好后由用户本人决定何时用 `--execute` 实测。
- 不要连接服务器、不要动 `submission/` 下的已有文件、不要动网关或模型服务、不要改仓库里与本任务无关的文件。
- 不要提交 git commit。

## 交付

`submission_automation_20261015/` 下：`raw_site/`、`API_NOTES.md`、`tower_submit.py`、`README.md`（用法、如何从浏览器开发者工具拷会话凭证、哪些接口仍是推断需要用户登录后验证、建议用户按什么顺序做第一次实测）。
最后的回复用中文简述：找到了哪些接口、哪些仍不确定、脚本自测了什么（例如 dry-run 输出、`--help`、对公开 GET 的调用）。
