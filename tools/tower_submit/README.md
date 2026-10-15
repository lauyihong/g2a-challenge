# TOWER 官网自动提交 CLI

只提交 **Task3-2 / 10 Hz**。`tower_submit.py` 只依赖 Python 3.10+ 标准库，不需要 `pip install`。

接口证据见 `submission_automation_20261015/API_NOTES.md`，开头记录了用户 2026-10-15 的登录后实测：`/auth/login`、`/me`、`/endpoints`、`/submissions` 已成功验证。`/tracks`、preflight、业务写接口、`/results` 及视频接口仍待用户实测。`submit` 和 `videos` 改动只经过离线模拟验证。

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
- 每次运行命令时脚本用它 `POST /api/v1/auth/login` 登录，会话 cookie 只留在进程内存里，不写盘。后续 GET 遇到 401 时可重新登录一次并重试该 GET；第二次仍为 401 就停止。续期会清除旧 CSRF 缓存，后续写操作前重新从 `/me` 读取。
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

`save-endpoint`、`check`、`queue`、`retry`、`submit` **默认 dry-run**。必须把 `--execute` 放在该子命令后才会发业务 POST。账号方式的登录 POST 是取得会话所需的例外。没有 DELETE/取消/注册功能，业务写请求白名单仍只有登记、Check、排队、Retry 四类路径。

- **有凭证的 dry-run**：获取会话后，只发 GET 获取当前队伍、endpoint、release、资格和队列状态，打印可核对的真实方法/路径/请求体，不发业务 POST。
- **没有凭证的 dry-run**：原有四个写命令不联网、打印占位模板；`submit` 需要完成只读检查，因此缺少凭证时直接停止。模板不能当成已经通过提交前检查。
- `check --wait` 在 dry-run 中不等待，也不会自动启动资格检查。
- `queue --precheck` 和 `submit --precheck` 在 dry-run 中不连接模型、不运行 PowerShell 检查。
- 所有输出及导出 JSON 脱敏 URL/已知凭证；错误不打印原始请求对象、响应头或 traceback。原始 HTTP 响应不落盘。

## 一键 submit

```powershell
# 只读检查 + 请求预览，不 Check、不排队、不轮询
tower submit --endpoint 'Task32 A15k'

# 一次决定执行：资格检查 → 排队 → 等评测 → 导出结果
tower submit --endpoint 'Task32 A15k' --execute

# 可选握手预检、轮询周期、等待时限和输出位置
tower submit --endpoint 'Task32 A15k' --model pi05-a15k --precheck --execute --check-interval 15 --watch-interval 60 --timeout-hours 12 --out-dir .\official_results

# 中断、超时或自行核实 run 后恢复；不会再次 Check、排队或 Retry
tower submit --resume run-id --execute --out-dir .\official_results
```

`--endpoint` 接受 ID 或精确显示名，与 `--resume` 二选一。`--model` 只用于 `--precheck` 的路由匹配；官网的 `model_name` 始终使用 endpoint 的显示名。`--resume` 忽略预检选项；不加 `--execute` 时只读取一次 run 状态，既不轮询也不导出。

流程行为：

1. 选择唯一 Task3-2 / 10 Hz track，查询该 endpoint 与当前 track id/version 的 latest preflight。已 passed 则跳过 Check；否则发起一次 Check 并等待 passed/failed。失败打印脱敏详情并停止。latest 的 `null`/空对象暂按无记录处理，其他未知结构或 HTTP 错误停止；无记录的真实响应仍待实测。
2. 排队前再次确认最新 qualification passed、全队 queued + running 少于 6；可选本地握手检查后再次检查资格和容量。dry-run 读取资格及容量、预览所需 Check 与排队请求；未 passed 时明确说明排队预览以 Check 通过为前提，不运行握手检查。
3. 带 Idempotency-Key 只 POST 一次 `/submissions`。不依赖 POST 返回对象中的 run ID，而是比较提交前后的 runs，选择新出现且 `model_name` 等于 endpoint 显示名的唯一记录。未找到、多个匹配或读回失败就停止，提示先 `tower runs` 核实，再 `submit --resume`；绝不再次 POST。列表延迟可见或同时提交同名模型也可能触发此保护。
4. 只跟踪该 run。资格轮询默认 15 秒，评测轮询默认 60 秒，两者最小 15 秒。状态或 episode 进度变化时打印一行 UTC 时间戳。`--timeout-hours` 默认 12 小时，从流程开始计时（包括资格检查），每次 resume 重新计时；超时或 Ctrl+C 只停止本地等待，不取消官网任务。
5. evaluated 后导出 `<out-dir>/<显示名>_<submission_id前8位>_<UTC时间>.json`，显示 TSR/GSR/PSR/LHPR/ODR 原始比例。文件名中的 URL/凭证与文件系统不安全字符会被清理，目录自动创建，JSON 使用独占创建，绝不覆盖。进度同时追加到 `<out-dir>/<submission_id>.log`，每行 JSON 只含时间、状态、整数进度及数值指标，不写 URL、cookie、CSRF、密码、失败详情或重试原因。
6. failed 时打印 `retry_allowed`、脱敏的 `retry_reason` 与进度，提示 `tower retry --run run-id --execute`，非零退出，**不自动 Retry**。`unfinished` 尚非已证实的接口状态，`submit` 遇到它或其他未知状态均停止。

## 第一次真实使用建议

先运行 `tower selftest`、`tower whoami`、`tower endpoints`、`tower runs` 核对账号、endpoint ID 与已有任务，再用 `tower submit --endpoint <ID>` 预览。首次建议暂不加 `--precheck`，因为 endpoint 响应的 URL 是否足以匹配本地路由尚未确认；这不影响官网 qualification 检查。

确认预览中的 track/version、显示名及队列容量后，使用相同命令加 `--execute` 即可跑完整流程。第一次真实提交期间避免另一窗口同时提交同名 endpoint。若排队 POST 后报错或无法唯一识别新 run，先 `tower runs` 核实；已受理就用 `submit --resume <完整ID> --execute`，不要重新运行 endpoint 提交命令。首次拿到结果后检查脱敏 JSON 是否实际包含逐 episode 计数、release 和 checksum，不能把字段缺失当作零分。

## 分步命令（需要单独操作时）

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

### 6. 官网评测视频

```powershell
# 只列出 repeat 编号、attempt_id 前 8 位、variant 及可用相机：
tower videos --run run-id --list
# 默认下载所有 episode 的四路拼接视频：
tower videos --run run-id
# 下载 repeat 1 和 3 的全部相机：
tower videos --run run-id --camera all --episode 1 --episode 3
# 单独下载一个相机，可自选输出目录：
tower videos --run run-id --camera back_wrist --out-dir .\official_results\videos
# 一键提交在结果导出之后顺带下载；默认不下载视频：
tower submit --endpoint 'Task32 A15k' --execute --videos four
tower submit --resume run-id --execute --videos all
```

`videos` 是只读命令，不需要也不接受 `--execute`。只允许 `evaluated` 或 `failed` 的 run，失败评测也可能有部分视频；其他状态停止。repeat 编号与网页一致，等于 `trial_index + 1`，从 1 开始；`--episode` 可重复指定，不给则选择全部。`--list` 展示所选 episode 的全部可用相机，不写文件。列表为空是正常情况；指定不存在的 repeat 则停止并提示核对。

`--camera` 可选 `four`（默认，四路拼接）、`back_wrist`、`left_wrist`、`left_back`、`right_front`、`all`（列表中的全部已知相机）。下载路径为 `<out-dir>/<submission_id>/repeat<NN>_<相机>.mp4`，默认目录为 `official_results/videos`。`submit --videos four|all` 使用 `<submit 的 out-dir>/videos/<submission_id>/`；dry-run 不下载，`submit` 遇到 failed 仍按原流程退出，需要时用独立 `videos` 命令下载已有视频。

每个 run 的 `index.json` 记录已完成文件的 `repeat`、完整 `attempt_id`、`variant`、`camera`、`filename`、`bytes`、`sha256` 和 `display_rotation_degrees`。旋转角度仅作播放提示，原视频字节不旋转、不转码。索引字段采用白名单并脱敏，不保存 URL、请求头、Cookie 或凭证；每完成一个文件原子更新索引，保留此前下载的其他相机/episode。`.gitignore` 已忽略 `*.mp4`；索引自身不含凭证。

下载以有界数据块流式写入 `.mp4.part`，成功校验长度后才改名为 `.mp4`。已有 `.mp4` 在 GET 响应确认大小一致时跳过，不读取视频响应体；大小不同或服务器未提供可核实的总长度时停止，保留原文件。`.part` 通过 `Range` 尝试续传：仅接受匹配偏移、总长度和结束位置的 206；返回 200 说明未采用 Range，从头写入该 `.part`。其他 HTTP 状态（包括 416）直接停止。中断或失败保留部分文件，重新执行同一命令可继续尝试。服务器未提供 Content-Length 的完整 200 响应按流结束保存，仍执行字节上限检查。

单文件最大 2 GiB；不是 `video/*` 的 Content-Type 会立即停止，不把 HTML/JSON 响应存成 mp4。文件名和字节进度会显示在终端，结束或出错时打印已完成/未完成数（跳过的文件计入已完成；列表未取得时未完成数未知）。若列表中的多个 attempt/variant 会生成同名文件，或已有索引对应另一条 episode，则停止，避免误覆盖。未知相机名称、无效 Range 和不属于本命令的既有 `index.json` 也会停止。

视频 GET 复用现有约 1 秒请求间隔和账号续期：账号模式的 401 只续期并重试本次 GET 一次；Cookie 模式不续期；403/429/其他错误不重试。下载失败不删除已导出的结果或已下载的视频。两个视频接口均只经过静态分析和离线模拟，实际列表、响应头、Range 行为及会话续期仍需用户实测确认。

## 错误处理和仍需验证的部分

- 仅账号文件登录的 GET 遇到 401 时重新登录一次、重试这一个 GET；若再次 401 或登录失败则停止。环境 Cookie 模式遇到 401 直接停止。业务 POST 遇到 401 一律不续期、不重发，提示先用 `runs` 核实。403/429、其他 HTTP 错误、重定向、网络超时、无效 JSON、未知状态均停止；不处理人机验证。
- 所有请求（包括登录和续期重试）之间保持最低约 1 秒间隔；轮询额外遵循上述 15/60 秒周期。官网前端原本是 2 秒资格轮询、4 秒列表轮询，脚本采用更慢频率。
- `/submissions` 的前端只消费 `items`，未见分页协议；若登录后出现分页标记/总数不符，脚本保守退出，避免低估六条上限。
- 基本登录、队伍、endpoint 列表和 runs 结构已经用户验证。实际 release id/version、preflight 空值及失败结构、业务写操作响应和幂等语义、session 续期及 CSRF 更新、逐 episode 结果结构仍待实测。见 `API_NOTES.md` 开头实测记录与后文静态证据。
- track.json 下载在网页中是把选中 track 对象转成 Blob；没有发现独立下载 API。视频命令使用 `API_NOTES.md` 记录的参与者路径 `/submissions/{submission_id}/videos` 和 `/videos/{attempt_id}/{name}`，不调用 `/admin`。

## 离线自测

```powershell
tower selftest
```

测试使用合成凭证、临时账号文件和模拟 opener，阻断真实 socket 与未模拟的子进程。覆盖完整提交成功、跳过 Check、资格失败、提交后 run 不明、评测失败不自动 Retry、resume、dry-run、超时、队列容量、GET 续期与 POST 不重发、日志脱敏等分支；视频测试覆盖列表/repeat、相机及 episode 筛选、空列表、跳过同大小文件、流式写入、续传/回退、文件冲突、类型/长度/大小限制、401/403/429、索引脱敏及 submit 串联。模拟 `--execute` **不是向官网写入**。本次验证未读取真实账号文件、未访问官网或服务器、未运行 PS1 模型预检。
