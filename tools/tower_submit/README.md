# TOWER 官网自动提交 CLI

只提交 **Task3-2 / 10 Hz**。`tower_submit.py` 只依赖 Python 3.10+ 标准库，不需要 `pip install`。

接口是 2026-10-15 从官网前端逆向得到的，证据见 `submission_automation_20261015/API_NOTES.md`（含 `raw_site/` 抓取的公开页面和 `SELF_TEST.md`）。登录后的接口还没有实测过，第一次使用请按下面的顺序来。

## 文件

- `tower_submit.py`：命令行工具。
- `tower.ps1`：启动器，自动找可用的 Python（跳过微软商店占位的 `python.exe`），参数原样转交。可用 `$env:TOWER_PYTHON` 指定解释器。
- `test_tower_submit.py`：离线测试，只用合成凭证和模拟响应，不联网。

## 准备：在 PowerShell 里定义两个快捷命令

从项目根目录 `C:\Users\arche\Documents\tower-challenge` 打开 PowerShell，执行一次（只对当前窗口有效）：

```powershell
function tower { powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\tower_submit\tower.ps1 @args }
tower selftest
```

`tower selftest` 跑离线测试（应显示 `OK`），之后 `tower <子命令>` 就是运行脚本。

## 登录方式一（推荐）：账号密码文件

新建 `submission\TOWER_ACCOUNT_PRIVATE.txt`，两行：

```text
email: 你的登录邮箱
password: 你的密码
```

- 该路径匹配 `.gitignore` 的 `submission/*PRIVATE*`，不会进 git。脚本只读取它，不修改、不打印密码；输出和导出的 JSON 都会把密码打码。
- 每次运行命令时脚本用它 `POST /api/v1/auth/login` 登录一次，会话 cookie 只留在这个进程的内存里，进程结束即丢弃，不写盘。
- 前端代码显示登录只提交邮箱和密码，人机验证（GeeTest）只出现在注册流程。如果官网以后对登录也要求人机验证，登录会失败并提示改用方式二。
- 登录失败（密码错、被限流等）会直接退出，不重试。

## 登录方式二：浏览器 Cookie（备用）

设置了 `TOWER_SESSION_COOKIE` 时优先用它，不读账号文件。

1. 在浏览器里登录官网，打开开发者工具 → Network，过滤 `api/v1/me`，刷新一次，选中成功的 `GET /api/v1/me`。
2. 复制 Request Headers 里 **Cookie 的值**（不含 `Cookie:` 前缀）。
3. 用隐藏输入放进当前窗口的环境变量：

```powershell
$TowerCookieInput = Read-Host '粘贴 Cookie 值（隐藏输入）' -AsSecureString
$TowerCookiePtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($TowerCookieInput)
try {
    $env:TOWER_SESSION_COOKIE = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($TowerCookiePtr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($TowerCookiePtr)
    Remove-Variable TowerCookieInput, TowerCookiePtr
}
```

用完后清掉：

```powershell
Remove-Item Env:TOWER_SESSION_COOKIE -ErrorAction SilentlyContinue
Remove-Item Env:TOWER_IDEMPOTENCY_KEY -ErrorAction SilentlyContinue
```

## dry-run 与执行边界

`save-endpoint`、`check`、`queue`、`retry` **默认 dry-run**。必须把 `--execute` 放在该子命令后才会发 POST。没有 DELETE/取消/注册功能（登录只用于读取会话），底层传输也只允许这四类写路径。

- **有会话的 dry-run**：发只读 GET 获取当前队伍、endpoint、release、资格和队列状态，打印可核对的真实方法/路径/请求体，不发 POST。
- **没有会话的 dry-run**：不联网，打印带占位符的模板。明确声明 ID、release、资格、容量和 Retry 条件未验证，不能把它当成已经通过提交前检查。
- `check --wait` 在 dry-run 中不等待，也不会自动启动资格检查。
- `queue --precheck` 在 dry-run 中不连接模型、不运行 PowerShell 检查。
- 所有输出及导出 JSON 脱敏 URL/已知凭证；错误不打印原始请求对象、响应头或 traceback。原始 HTTP 响应不落盘。

## 建议第一次实测顺序

下列 `--execute` 命令由用户本人决定是否运行；本次交付没有执行它们。示例只含模型路由名和显示名。

### 1. 验证会话、核对现有 endpoint

```powershell
tower whoami
tower endpoints
tower runs
```

`endpoints` 不显示 URL。若已经登记，直接使用其完整 ID，无需再保存。同名 endpoint 选择会报错，需改用 ID。

### 2. 按需登记新 endpoint

```powershell
tower save-endpoint --model pi05-a15k --name 'Task32 A15k'
# 核对上面的 dry-run 后，用户决定是否执行：
tower save-endpoint --model pi05-a15k --name 'Task32 A15k' --execute
```

URL 从已有 `submission/TASK32_MODELS_PRIVATE.txt` 按 `/policy/<路由名>/...` 读取，不接受 URL 命令行参数，不修改连接单。同一路由若匹配到多个不同 URL 则停止。该接口创建新记录，不更新已有记录；脚本拒绝重复显示名。

### 3. Check endpoint 并等待结果

```powershell
tower check --endpoint 'Task32 A15k' --task Task3-2 --rate 10
tower check --endpoint 'Task32 A15k' --task Task3-2 --rate 10 --execute --wait
```

脚本通过 `/tracks?include_all_control_rates=true` 选择唯一的公开 Task3-2、`action_dt_s=0.1` release，使用返回的实际 `track_id`/`track_version`，不硬编码版本。缺少或存在歧义就退出。资格轮询默认 15 秒，可用 `--interval 30 --timeout 7200`；只接受 queued/checking/passed/failed。失败打印脱敏诊断，非零退出；超时或 Ctrl+C 只停止本地等待，不取消或重新发起官网任务。

**Qualification passed 只证明接口通过自检，不是正式仿真成绩。**

### 4. Queue evaluation

为同一次逻辑提交保留运行时幂等键，可在第一次排队前执行一次下面的赋值（不显示键值）。如果响应丢失，先用 `runs` 核实是否已经受理；确需再次尝试同一请求时保留该变量和同一请求体。开始不同的新评测时重新生成一次。

```powershell
$env:TOWER_IDEMPOTENCY_KEY = [guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')
tower queue --endpoint 'Task32 A15k' --task Task3-2 --rate 10
tower queue --endpoint 'Task32 A15k' --task Task3-2 --rate 10 --execute
```

不提供 `TOWER_IDEMPOTENCY_KEY` 时，脚本生成内存随机键，不打印、不保存，**下次进程不会自动恢复该键**。跨进程防重复应使用上面的运行时变量，服务端实际幂等行为仍待用户验证。脚本本身从不自动重试 POST。

排队前检查 endpoint 支持 Task3-2、该 endpoint 对当前 task/rate/release 的最新 qualification 为 passed，以及当前队伍所有 queued + running 数量少于 6。GET 与 POST 间仍可能发生其他客户端并发提交，最终约束由服务端裁决。

如需本机握手预检，在真正执行时加：

```powershell
tower queue --endpoint 'Task32 A15k' --precheck --model pi05-a15k --execute
```

它调用现有 `tools/check_task32_endpoint.ps1 -Model pi05-a15k`，核对该路由 URL 与登记 endpoint 的 `url` 完全一致；响应不含 URL 时停止，不猜测映射。也可省略 `--model`，让脚本按登记 URL 唯一匹配连接单路由。预检仅适用于 Windows，失败不排队；子进程 stdout/stderr 留在内存并不转发，防止已有 PS1 异常文本泄露 URL。不会向子进程传官网会话环境变量。预检后重新检查队列容量。

### 5. 进度、失败重试、结果

```powershell
tower runs
tower watch
tower watch --interval 120
# 把 run-id 替换为 runs 中的完整 submission_id：
tower retry --run run-id
tower retry --run run-id --execute
tower result --run run-id --json .\official_results\result-run-id.json
```

`watch` 默认每 60 秒刷新，仅允许 ≥15 秒，直到当前队伍没有 queued/running；队列有失败记录不代表评测全部成功。当前已处理的评测状态是 queued/running/evaluated/unfinished/failed；其中 unfinished 来自用户给定状态集合，当前 bundle 未证实其服务端 enum 含义。未知状态立即退出。

Retry 必须是 `failed`，且服务端 `retry_allowed=true`，还有未接受结果的 episode，队列容量也未满；请求携带当时的 `expected_retry_generation`。`unfinished` 不会被擅自当作可重试状态。已评分但任务未成功的 episode 不会被重跑。租约释放、原 release 兼容 worker 等条件由服务端决定。generation 冲突立即退出，重新 `runs` 检查，勿循环轰炸。

`result` 要求 run 已 evaluated。输出顶层 `metrics` 含 TSR/GSR/PSR/LHPR/ODR，保留 API 原始比例而非百分数；ODR 不乘 100，也可能大于 1。`result` 字段保存完整脱敏结果对象，保留服务端提供的逐 episode 计数、版本、checksum 等，便于对照本地结果。**前端没有暴露逐 episode 字段名称，首次实测需确认其实际结构与是否返回明细**；脚本不推算缺失计数、不补零、不把未知 schema 伪装成已确认格式。`--json` 不覆盖既有文件，不写入 `submission/` 或 `raw_site/`；不带 `--json` 时打印完整脱敏 JSON 和字段限制说明。

## 错误处理和仍需验证的部分

- 401/403/429、所有其他 HTTP 错误、重定向、网络超时、无效 JSON、未知状态均停止，无自动 HTTP 重试。会话过期不会自动重新登录（重新运行命令即可）；不处理人机验证。
- GET 间有最低约 1 秒的请求间隔；轮询额外遵循上述 15/60 秒周期。官网前端原本是 2 秒资格轮询、4 秒列表轮询，脚本采用更慢频率。
- `/submissions` 的前端只消费 `items`，未见分页协议；若登录后出现分页标记/总数不符，脚本保守退出，避免低估六条上限。
- Cookie 名、附加头要求、登录后接口响应完整 schema、实际 release id/version、逐 episode 结果结构、写操作响应及服务端错误细节，均未登录验证。见 `API_NOTES.md` 的逐接口证据。
- track.json 下载在网页中是把选中 track 对象转成 Blob；没有发现独立下载 API。视频列表和视频 Range 流接口已记录在 `API_NOTES.md`，本 CLI 不下载视频。

## 离线自测

```powershell
tower selftest
```

测试使用合成凭证、`.invalid` 地址和模拟 opener，阻断真实 socket。模拟 `--execute` 用来核对请求构造，**不是向官网写入**。真实公开 API 验证仅一次匿名 `GET /api/v1/auth/captcha`；其余网络请求为公开静态资源 GET。没有运行 PS1 模型预检。
