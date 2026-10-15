# TOWER 提交 API 逆向记录

调查日期：2026-10-15。目标：`https://challenge.tower-benchmark.com`。本记录只描述本次抓取版本；服务端实现、未来版本和登录后实际响应均不能由静态代码保证。

## 2026-10-15 用户登录后实测（只读）

用户本人用 `tools/tower_submit/` 的账号文件登录，跑了 `whoami`、`endpoints`、`runs`，均成功：

- `POST /auth/login`：只提交 email + password 即登录成功，没有要求人机验证；cookie 由响应设置，脚本放在内存 cookie jar。
- `GET /me`：返回 `team_id`、`team_name`、`email`、`csrf_token`，与静态推断一致。
- `GET /endpoints`：数组，元素含 `endpoint_id`、`display_name`、`supported_variants`；列表输出未出现 URL。队伍共 6 个 endpoint，其中 2 个是早期登记的六任务 endpoint。
- `GET /submissions`：外层 `items` 数组，没有分页标记；实测状态出现 `queued`、`failed`、`evaluated`，`episodes.resolved/planned`、`retry_allowed` 均存在。A15000 那条在网页上显示为 4/10 加 6 条 unfinished，接口状态是 `failed` 且 `retry_allowed=true`，所以「unfinished」是网页按 planned−resolved 算出来的，不是独立状态。

- `GET /submissions/{id}/results`（ACT 那条，用户本人导出到 `official_results/act-s43.json`）：除 `metrics`、`coverage` 外还有 `variants[]`、`model_revision`、`track_id`=`tower-sim-task3-2`、`track_version`=`20261010-v2-ood`、`status`=`official`、`metric_protocol`=`tower-paper-v1`、`result_sha256`、`release_manifest_hash`、`scorer_identity`、`tower_git_sha`、`metric_evidence`（空对象）。**逐条明细在 `episode_metrics`**：以 attempt_id 为键，每条含 `success`、`progress_numerator/denominator`、`collapsed`、`completion_sim_time_s`、`operations.{grasp_successes, grasp_planned, place_successes, place_planned, disturbed_block_occurrences}`。没有 repeat 编号或种子。
- `GET /submissions/{id}/videos`（ACT 那条，Claude 应用户要求用账号文件运行）：数组，50 条 = 10 个 trial × 5 路相机；字段 `attempt_id`、`variant`、`trial_index`（0–9）、`name`、**`bytes`**（静态分析没发现）、`display_rotation_degrees` **是数组**（四路拼接为 `[180, 180, 0, 0]`，单路为 `[0]` 或 `[180]`），与静态推断的单个数字不同，脚本已按实测修正。
- **视频的 `attempt_id` 与结果 `episode_metrics` 的键是两套不同的 ID，一个都对不上**，所以接口本身无法把逐条指标对应到 trial/视频；`episode_metrics` 的键还按字母排序，顺序也不能用。只能靠看视频里的抓取/放置次数去匹配。

仍未实测：`/tracks`、preflight 系列、所有写接口（save-endpoint / check / queue / retry）。

## 证据与边界

- **REA：不可用，没有 REA 得出的接口结论。** 当前会话的工具清单没有 `rea` 工具，`Get-Command rea` 没有找到现有 CLI。遵照用户要求，没有安装、升级或修复工具，改用手工静态分析。
- **手工静态分析：** 下载的 JS 只当 UTF-8 数据读取，未执行、导入或加载到浏览器，未在 `raw_site/` 内运行解释器。本文的代码引用来自下列本地文件；别名只用于缩短引用。
- **手工公开 GET 确认：** 本次唯一公开业务 API 请求为 `GET /api/v1/auth/captcha`，共 1 次；响应保存在 `raw_site/api__v1__auth__captcha.json`。其余接口均未请求确认。静态资源 GET 另见清单。
- 未登录、未注册、未操作登录后页面、未请求任何 POST/PUT/PATCH/DELETE；未访问模型服务或私有 URL。脚本带 `--execute` 的执行结果不在此次证据范围内。
- `raw_site/MANIFEST.json` 记录每次抓取的完整公开资源 URL、HTTP 状态、SHA-256、时间、落地文件及 Content-Type。公开资源 URL 不含用户模型地址或会话凭证。

| 别名 | 本地证据文件 | SHA-256 |
| --- | --- | --- |
| MAIN | `raw_site/assets__main-DhwPaplX.js` | `eaf124efa40ce42fa757caeedacc9463f3abc6fe7ccc5af00579685695b1a07f` |
| CLIENT | `raw_site/assets__client-DZgV3v5N.js` | `ebe703f7d57e87e641a8c2618197e6b152918dfb71cb8e37d835a8756defffdf` |
| METRICS | `raw_site/assets__BenchmarkMetrics-CpOiktjd.js` | `949662725a02b3d8113e87befd59e0ae68b84ac8937220deb43290b940be91bf` |

下面的 offset 是 JS 字符索引，便于定位，不是 UTF-8 字节偏移。文件压缩为少量长行，因此短片段比行号更准确。官方文档辅助证据为仓库已有 `official_docs_20261015/text/{walkthrough,qualification,results,getting-started}.md`；它们是文档声明，不算本次接口实测。

### 静态资源及 source map 的误判风险

首页引用 MAIN、CLIENT、METRICS、CSS，并通过动态 import 引用 HeroScene/with-selector。清单中候选 `manifest.json`、`manifest.webmanifest`、source map，以及错误解析产生的 `/assets/assets/...` 路径虽返回 HTTP 200，实际为首页 HTML（相同首页 SHA-256）。不能据此宣称找到了 source map 或原始源码。`robots.txt`、`sitemap.xml` 等的实际 Content-Type 和哈希以清单为准。未公开有效 source map，本文从压缩代码追踪调用关系。

## 通用传输、鉴权与错误

**方法：手工静态分析；状态：仅静态推断。**

CLIENT 的 `rh` 是通用请求函数；MAIN 将其导入为 `L`，METRICS 将其导入为 `k`。所有下述相对接口均加 `/api/v1`，同源 API 基址为 `https://challenge.tower-benchmark.com/api/v1`。

CLIENT，offset 224673 附近：

```js
fetch("/api/v1"+_,{...P,signal:h.signal,headers:{
  "Content-Type":"application/json","X-CSRF-Token":N0,...P.headers}})
```

- 请求与响应为 JSON，视频流除外。前端没有显式设置 `credentials`；同源 fetch 默认带同源 cookie。因此**会话 cookie 鉴权是强静态推断**。cookie 名称、有效期、SameSite/HttpOnly 属性、是否需多枚 cookie，须由用户在自己已登录浏览器核实。
- `/me` 返回 `csrf_token`，通过 CLIENT 的 `zh` 写入内存变量 `N0`，后续请求带 `X-CSRF-Token`。不能把该字段打印或存入结果文件。
- 在这三个业务 bundle 的请求包装中没有发现 `Authorization: Bearer` 机制，不能因此证明服务端绝不支持 Bearer；脚本按已观察到的 cookie + CSRF 路径实现。
- 客户端超时 30 秒（`setTimeout(...,3e4)`）；401 触发 `tower-session-expired` 事件。
- 错误体读取 `error.code`、`error.message`，默认 code 为 `request_failed`；无效 JSON 为 `invalid_response`，超时为 `request_timeout`。`unsupported_variants` 在 Check endpoint 回调专门处理。
- 未观察到服务端完整错误码表、403 的细分语义、429 响应体或 Retry-After 策略。自动化脚本对 401、403、429、未知状态立即失败，属于用户要求的保守客户端策略，不是声称官网也如此处理。
- 返回正文可能含模型 URL、cookie 或服务端诊断中回显的凭证，不能直接整体打印或无脱敏保存。

## GET /auth/captcha

**方法：手工静态分析 + 手工公开 GET；状态：已用请求确认。** 完整路径 `/api/v1/auth/captcha`；无请求体、无需登录。

MAIN，offset 6902：`L("/auth/captcha").then(async w=>{...})`。检查 `required`、`available` 为 boolean，要求 `provider==="geetest"` 且存在 `captcha_id`。实际 HTTP 200 JSON 包含：

```json
{"required":true,"available":true,"provider":"geetest","captcha_id":"<公开站点 captcha id，见原始响应>"}
```

本次发现为 GeeTest，不是 Turnstile。仅拉取公开配置，未加载验证码脚本、提交 challenge 或试图绕过验证。

## GET /me

**方法：手工静态分析；状态：仅静态推断。** 完整路径 `/api/v1/me`；无请求体；使用已有会话 cookie。

MAIN，offset 21269：`L("/me").then(t=>{_e(t.csrf_token),x(t)})`。offset 25302 附近读取 `r.team_name`、`r.email`，保存 endpoint 读取 `r.team_id`。

可确认前端消费响应对象的字段：`team_id`、`team_name`、`email`、`csrf_token`。其余字段未知。`whoami` 应只显示队伍信息，不显示 `csrf_token`。未验证实际 cookie 名、过期会话响应、所需附加头或响应字段类型。

## GET /tracks?include_all_control_rates=true

**方法：手工静态分析；状态：仅静态推断。** 无请求体；在登录后的刷新函数中调用，不能当作已证实公开接口。

MAIN，offset 19780：`L("/tracks?include_all_control_rates=true")`；返回值直接传入 track 数组状态。METRICS 的 `q` 负责选择 track，关键片段：

```js
r.action_dt_s===1/i && d.length>0 && r.variants.length===d.length
  && d.every(p=>r.variants.some(f=>f.id===p))
```

已知数组元素字段：`id`、`version`、`title`、`access`、`action_dt_s`、`variants`；variant 消费 `id`、`episodes`。官方文档说明完整 track 还有 observation/action specs、bounds、timeouts 等配置；具体响应 schema 未实测。

Task3-2 在 METRICS 中由模板 `task${e.number}-${s}_${e.folder}_${s}` 生成，folder 为 `vertical_stacking`，所以 variant 为 **`task3-2_vertical_stacking_2`**。10 Hz 对应 **`action_dt_s=0.1`**。应动态选择 variants 恰好只含该项且周期匹配的唯一 track，优先非 `internal`；多项或缺失时停止。**不能猜测或硬编码 track id/version，也不能取列表第一项替代 Task3-2。**

### Download track.json：没有独立下载 HTTP 接口

**方法：手工静态分析；状态：仅静态推断。** MAIN 的 `Oe`，offset 19265：

```js
new Blob([JSON.stringify(l,null,2)],{type:"application/json"})
a.download="track.json"
```

按钮把当前所选 track 对象在浏览器内转成 Blob。数据来源仍是 `/tracks`，未发现 `/track.json` 下载 API。不要另外猜路径请求。

## GET /endpoints

**方法：手工静态分析；状态：仅静态推断。** 无请求体；登录后刷新调用。MAIN，offset 19827：`L("/endpoints")`，结果作为数组直接 `j(v)`。

已知 endpoint 字段：`endpoint_id`、`display_name`、`supported_variants`。前端用 ID 选中 endpoint，并以 `supported_variants.includes(...)` 判断当前任务是否可用。返回是否含 `url` 及其他字段未核实；列表脚本应只显示安全字段，完整模型 URL 不输出。

## POST /teams/{team_id}/endpoints — Save model

**方法：手工静态分析；状态：仅静态推断；从未发起请求。**

MAIN 的 `Ae` 表单回调，offset 23575：

```js
L(`/teams/${r.team_id}/endpoints`,{method:"POST",body:JSON.stringify({
  display_name:c.get("name"),url:c.get("url"),
  supported_variants:l.variants.map(T=>T.id)})})
```

本任务请求体形状：

```json
{"display_name":"用户显示名","url":"<运行时从连接单读取，绝不输出>","supported_variants":["task3-2_vertical_stacking_2"]}
```

team_id 来自 `/me`。响应是 endpoint 对象，至少消费 `endpoint_id`；保存成功后前端将该对象加入列表、选中、清空旧 qualification。其余返回字段、重复名字/URL 去重语义和错误码未知。页面语义是新登记；没有证据支持用该接口更新旧 endpoint。

## GET /endpoints/{endpoint_id}/preflights/latest

**方法：手工静态分析；状态：仅静态推断。** 查询参数 `track_id`、`track_version`；无请求体。

MAIN，offset 20648：

```js
new URLSearchParams({track_id:l.id,track_version:l.version})
L(`/endpoints/${g}/preflights/latest?${c}`)
```

存在记录时消费 `preflight_id`、`status`，以及后文的 `variants[].failure`。代码允许结果为空或缺少 `preflight_id`；无历史记录到底返回 null、空对象还是其他形状尚未实测。qualification 缓存绑定 endpoint + track id + version；不能只看任意历史记录曾 passed。

## POST /endpoints/{endpoint_id}/preflights — Check endpoint

**方法：手工静态分析；状态：仅静态推断；从未发起请求。**

MAIN 的 `qe` 回调，offset 22450：

```js
L(`/endpoints/${g}/preflights`,{method:"POST",
  body:JSON.stringify({track_id:l.id,track_version:l.version})})
```

请求体 `{"track_id":"<动态选择>","track_version":"<动态选择>"}`。响应至少包含 `preflight_id`；前端收到后**自己合成** `status:"queued"`，所以不能把 queued 当成此 POST 实际响应里已证实存在的字段。无 `Idempotency-Key` 使用证据。

可识别的业务错误 `unsupported_variants`：注册任务范围不覆盖选择的 track。官方文档明确 qualification 只是接口自检，会用合成输入检查 reset/inference，不是正式仿真分数。

## GET /preflights/{preflight_id}

**方法：手工静态分析；状态：仅静态推断。** 无请求体。MAIN，offset 21666：`L("/preflights/"+c)`，并验证返回 `preflight_id` 与请求一致。

已知响应字段：`preflight_id`、`status`、`variants`；失败信息从 `variants.find(t=>t.failure).failure` 读取。官方文档及前端终止条件共同支持 `queued → checking → passed/failed`。前端只以 `passed`、`failed` 停止轮询；新的未知状态不应让命令行无限等待。

失败对象在 MAIN `Te`（offset 12900 附近）消费：`support_id`、`code`、`title`、`message`、`category`、`resolved`、`stage`、`variant`、`repeat`、`failed_at`、`next_step`、`log`；`log[]` 消费 `at`、`message`。`category` 已见 `infrastructure`、`participant`。这些是可选消费字段，不表示每个失败必定全部返回。错误日志里的 URL/凭证仍需脱敏。

## POST /submissions — Queue evaluation

**方法：手工静态分析；状态：仅静态推断；从未发起请求。**

MAIN，offset 31900 附近按钮回调调用 `$e`：

```js
$e(r.team_id,{team_id:r.team_id,endpoint_id:g,track_id:l.id,
  track_version:l.version,model_name:M.find(a=>a.endpoint_id===g)?.display_name})
```

CLIENT 的 `Oh` 实际请求：

```js
rh("/submissions",{method:"POST",headers:{"Idempotency-Key":p},body:h})
```

请求体字段为 `team_id`、`endpoint_id`、`track_id`、`track_version`、`model_name`；model_name 使用登记 endpoint 的 display_name。响应在按钮回调被忽略，随后刷新 runs，故 POST 响应 schema **未知**。

Idempotency-Key 是 `crypto.getRandomValues(new Uint8Array(32))` 转 64 位十六进制字符串。浏览器使用 `sessionStorage` 按 team + 请求体存储 pending key，请求成功后删除；这是前端实现观察。CLI 应发送同形随机 key，且不能盲目重复 POST。跨进程重用 key、重复请求期限和服务端去重规则均未实测；CLI 不为模仿浏览器而将凭证或完整请求体落盘。

排队前应按当前 endpoint + track id/version 查询 latest qualification，要求 passed；并检查全队 `/submissions` 的 `queued` + `running` 数量小于 6。六个上限来自官方文档和 MAIN 文案 `up to six evaluations queued or running`。客户端预检查存在竞态，服务端仍是最终判定。不得把本地 endpoint precheck 替代官网 qualification。

## GET /submissions — runs / watch

**方法：手工静态分析；状态：仅静态推断。** 无请求体或已见查询参数。MAIN 刷新函数：`L("/submissions")`，随后 `I(Y.items)`。

响应外层对象至少含 `items` 数组；每项消费：

- `submission_id`、`model_name`、`action_dt_s`、`evaluation_status`；
- `episodes.resolved`、`episodes.planned`，用于进度条；
- `publication.status`、可选 `publication.receipt.url`，用于独立的发布状态/排行榜链接；
- `retry_allowed`、`retry_reason`、`retry_generation`、可选 `failure`。

前端识别 `evaluation_status` 的 `queued`、`running`、`evaluated`、`failed`；未知值页面仍可显示，但自动化按用户要求停止。文档提到 unfinished episodes，前端计算为 `planned-resolved`；**这里不是已经观察到的额外 run 状态枚举**。若服务端实际返回 `unfinished`，需确认其语义后处理，不能自动当可重试。

目前没有分页参数或分页消费证据。若登录后响应有 next/cursor/has_more 等字段，需确认完整枚举后才能可靠判断全队容量；不能只凭第一页判断 `<6`。

## POST /submissions/{submission_id}/retry — Retry failed episodes

**方法：手工静态分析；状态：仅静态推断；从未发起请求。**

MAIN，offset 34696：

```js
L(`/submissions/${t.submission_id}/retry`,{method:"POST",
  body:JSON.stringify({expected_retry_generation:t.retry_generation||0})})
```

UI 仅在 run 状态 `failed` 时展示按钮；点击条件为 `retry_allowed===true` 且 `episodes.planned-episodes.resolved>0`。条件不满足时展示 `retry_reason`。请求带当前读取的 `expected_retry_generation`，缺省 0；这暗示并发/过期操作防护，但服务端冲突码与 generation 递增行为未知。

响应被忽略，成功后刷新 runs；响应字段未知。官方文档规定只补未取得 accepted result 的条目，保留已完成的分数（包括已评分但任务失败的 episode），保留原模型身份、release、频率与 case seeds；需等待 worker 释放 lease 且兼容 release 的 worker 可用。不能用 Retry 重刷一个已正式评分的失败任务结果。

## GET /submissions/{submission_id}/results

**方法：手工静态分析；状态：仅静态推断。** MAIN，offset 34209：`L("/submissions/"+t.submission_id+"/results")`，仅 evaluated 行展示 View result。

MAIN 的 `Qe`（offset 566）消费响应对象：`submission_id`、`model_name`、`track_id`、`track_version`、`action_dt_s`、`coverage.resolved_episodes`、`coverage.planned_episodes`、`metrics`。

METRICS 的 `z` 映射如下：

| 展示 | JSON 字段 | 已知兼容回退 |
| --- | --- | --- |
| TSR | `metrics.task_success_rate` | `metrics.success_rate` |
| GSR | `metrics.grasp_success_rate` | 无 |
| PSR | `metrics.place_success_rate` | 无 |
| LHPR | `metrics.long_horizon_progress_rate` | `metrics.progress_rate` |
| ODR | `metrics.operation_disturbance_rate` | 无 |

证据短引：`e.task_success_rate??e.success_rate`、`e.long_horizon_progress_rate??e.progress_rate`。前四项 UI 乘 100 显示百分比，ODR 显示未缩放比率，可能大于 1；null/undefined 显示 `—`，不得填零。

**逐 episode 计数 schema 尚未确定。** 已有官方 `results.md` 明确说结果含 each episode's counts、scoring protocol、release identity、checksum，但已抓取前端只消费聚合 metrics/coverage，未引用逐 episode 字段名。不能把猜测的 `episodes[]`、某个抓取/放置计数字段或 checksum 字段写成已证实事实。`result --json` 应保留脱敏后的完整响应，让首次用户实测确认它的实际结构；如果该响应不含逐条明细，须明确报告缺失，不能声称已下载逐条计数或计算出不存在的分数。

## GET /submissions/{submission_id}/videos

**方法：手工静态分析；状态：仅静态推断。** METRICS 的 `W`：

```js
k(`${s?"/admin":""}/submissions/${e}/videos`).then(g=>{t&&c(g)})
```

普通参与者路径无 `/admin`。响应作为数组使用，条目字段：`attempt_id`、`name`、`variant`、`trial_index`、`display_rotation_degrees`。按 attempt_id 去重形成 episode 选项；界面 repeat 显示 `trial_index+1`。不是已证明的逐条统计接口。

已见文件名：`video-four_camera_rollout.mp4`、`video-back_wrist_camera.mp4`、`video-left_wrist_camera.mp4`、`video-left_back_camera.mp4`、`video-right_front_camera.mp4`。视频列表可能为空，前端明确显示 No videos are available。未调用 admin 路径，不用其推断参与者权限。

## GET /videos/{attempt_id}/{name}

**方法：手工静态分析 + 官方文档声明；状态：仅静态推断。** METRICS 构造：

```js
`/api/v1${s?"/admin":""}/videos/${encodeURIComponent(l.attempt_id)}/${encodeURIComponent(l.name)}`
```

URL 交给 `<video src=... preload="metadata">`；没有应用层 Bearer 头，使用拥有队伍的登录会话。HTTP 二进制响应，不是 JSON。官方文档说明支持 HTTP byte range、流式 accepted recording parts。Range、206、Content-Type、具体缓存/权限响应未实测。display_rotation_degrees 仅用于浏览器播放显示，原视频字节保持原样。

## POST /submissions/{submission_id}/cancel（识别但不实现）

**方法：手工静态分析；状态：仅静态推断；从未发起请求。** MAIN，offset 34401：`L("/submissions/"+t.submission_id+"/cancel",{method:"POST"})`。UI 对 queued/running 展示；没有请求体，响应忽略后刷新。取消不是本次要求的脚本子命令。

## DELETE /endpoints/{endpoint_id}（识别但不实现）

**方法：手工静态分析；状态：仅静态推断；从未发起请求。** MAIN，offset 30976：``L(`/endpoints/${R.endpoint_id}`,{method:"DELETE"})``。无请求体，响应忽略后移出本地列表。历史结果保留、需先结束相关检查/评测是官方文档及 UI 声明；未测试删除行为。

## POST /auth/login（识别但禁止自动化）

**方法：手工静态分析；状态：仅静态推断；从未发起请求。** MAIN 的 `je`，offset 23204：`L(p?"/auth/register":"/auth/login",{method:"POST",body:JSON.stringify(t)})`。登录表单传入 `email`、`password`；响应被忽略后请求 `/me`。cookie 如何设置只能通过用户浏览器核实，脚本不包含登录功能。

## POST /auth/register（识别但禁止自动化）

**方法：手工静态分析；状态：仅静态推断；从未发起请求。** 同一 `je` 请求路径。注册字段 `team_name`、`email`、`password`，GeeTest 验证成功后追加 `captcha:{lot_number,captcha_output,pass_token,gen_time}`（MAIN，offset 7596）。仅记录静态字段，不生成、收集、重放或绕过验证码；脚本不包含注册功能。

## POST /auth/logout（识别但不实现）

**方法：手工静态分析；状态：仅静态推断；从未发起请求。** MAIN，offset 25540：`L("/auth/logout",{method:"POST"})`。无请求体，响应未消费。

## 轮询、WebSocket / SSE 与排行榜

**方法：手工静态分析；状态：仅静态推断，负面结论仅限已抓取业务 bundle。**

- MAIN `G()` 每 4 秒获取 tracks、endpoints、submissions：`setInterval(()=>{G().catch(()=>{})},4e3)`（offset 21439）。
- qualification 每 2 秒 GET `/preflights/{id}`：`setInterval(v,2e3)`（offset 21982），进入前立即读取，窗口 focus/visibility 可触发刷新；单个轮询回调有 in-flight 防重入。
- 在 MAIN/CLIENT/METRICS 的业务请求链未发现用于网站进度的 `new WebSocket`、`EventSource` 或 `text/event-stream`。页面文案中的 WebSocket 指评测 worker 连接模型端点；不能混同网页进度传输。
- 自动化脚本按用户要求将 watch 默认改为 60 秒且不得低于 15 秒；无需 websocket 库。
- 未发现当前参与者页面调用公共排行榜 HTTP API；它使用 `publication.receipt.url` 外链。不能从这个字段推导未见的 `/leaderboard` 接口。
- evaluation status 与 publication status 分开；evaluated 不代表已发布。官方文档出现 awaiting review/published 等描述，但本 bundle 没有完整 publication enum 定义，不硬编码成已证实枚举。

## 用户首次登录后需验证的事项

1. `/me` 的实际 cookie 名、CSRF 是否随会话更新，以及是否有额外 Origin/Referer 要求；只在运行时使用凭证，不保存请求头。
2. `/tracks` 能否唯一选择 Task3-2、0.1 秒，并取得实际 id/version；无匹配时停止，不能修改服务器或模型配置补齐。
3. `/endpoints`、`/submissions` 实际形状及是否分页；缺失字段/未知状态应停止。
4. latest preflight 无记录时的形状、POST 响应、failure 细节；qualification 与当前 track 精确绑定。
5. queue 的幂等键、服务端容量限制和错误响应；请求超时后先 runs 查询，不盲目重复提交。
6. retry generation 与 eligibility 的最新条件；仅用户明确 `--execute` 时发送。
7. results 逐 episode 计数字段、release/checksum 字段及是否完整；现阶段不能据静态 UI 承诺其确切 schema。

本次没有正式评测、成绩、登录后 API 验证或状态变更。脚本自测与离线 fixture 只能证明客户端逻辑，不能代替上述待验证事项。
