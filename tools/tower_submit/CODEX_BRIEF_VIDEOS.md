# Codex 任务：给 tower_submit 加下载官网评测视频的命令

工作目录：`C:\Users\arche\Documents\tower-challenge`。先读 `AGENTS.md`、`tools/tower_submit/README.md`、`tools/tower_submit/tower_submit.py`、`tools/tower_submit/test_tower_submit.py`，以及 `submission_automation_20261015/API_NOTES.md` 里「GET /submissions/{submission_id}/videos」和「GET /videos/{attempt_id}/{name}」两节。

## 背景

官网每次评测会录下每条 episode 的视频，网页上能按 episode 和相机看。前端代码（`raw_site/assets__BenchmarkMetrics-CpOiktjd.js` 里的 `W` 组件）显示：

- `GET /api/v1/submissions/{submission_id}/videos` 返回数组，元素字段 `attempt_id`、`name`、`variant`、`trial_index`、`display_rotation_degrees`。同一个 `attempt_id` 对应一条 episode 的多路视频；网页上的 repeat 编号 = `trial_index + 1`。
- 已知 `name`：`video-four_camera_rollout.mp4`（四路拼接）、`video-back_wrist_camera.mp4`、`video-left_wrist_camera.mp4`、`video-left_back_camera.mp4`、`video-right_front_camera.mp4`。
- 文件地址 `GET /api/v1/videos/{encodeURIComponent(attempt_id)}/{encodeURIComponent(name)}`，靠登录会话鉴权，返回 mp4 二进制，官方文档说支持 HTTP Range。
- 列表可能为空（网页会显示 No videos are available）。不要调用任何 `/admin` 路径。

这两个接口都没有实测过。

## 要做的

在 `tower_submit.py` 加子命令 `videos`：

```
tower videos --run <submission_id> [--list] [--camera four|back_wrist|left_wrist|left_back|right_front|all]
             [--episode <repeat编号，可多次>] [--out-dir official_results/videos]
```

- `--list`：只列出 episode（repeat 编号、attempt_id 前 8 位、variant）和每条有哪些相机，不下载。
- 默认只下载四路拼接视频（`--camera four`），`all` 下载全部相机。`--episode` 不给就是全部 episode。
- 保存到 `<out-dir>/<submission_id>/repeat<NN>_<相机>.mp4`。另写一个 `index.json`，记录 repeat、attempt_id、variant、相机、文件名、字节数、sha256、`display_rotation_degrees`（网页播放时会按它旋转画面，原文件不改）。
- 已存在且大小一致的文件跳过；下载先写 `.part`，完成后再改名。如果服务器支持 Range，可以对 `.part` 断点续传；不支持就从头下。不覆盖其他已有文件。
- 只要 run 状态是 `evaluated` 或 `failed` 就可以下载（失败的评测也可能有部分视频）。
- 这是只读命令，不需要 `--execute`。
- 流式写盘，不要把整个文件读进内存；单文件上限 2 GiB；Content-Type 不是视频类就停止并报错（不要把 HTML 错误页存成 mp4）。
- 下载请求之间保持现有的约 1 秒间隔；遇到 401 沿用现有的账号续期逻辑（只对 GET 续期一次），403/429/其他错误直接停止，打印已完成和未完成的文件数。
- 打印每个文件的进度（文件名、大小），不打印 URL、cookie、attempt_id 全文以外的任何敏感信息。
- `.gitignore` 已忽略 `*.mp4`；确认 `index.json` 不含凭证。

另外让 `submit` 在导出结果之后，可选地加 `--videos four|all` 顺带下载视频（默认不下载）。

## 测试与文档

- 在 `test_tower_submit.py` 补离线测试：列表解析和 repeat 编号、只下 four、`all`、`--episode` 过滤、空列表、跳过已存在文件、`.part` 改名、非视频 Content-Type 停止、401 续期一次、403 停止、`index.json` 不含合成凭证、`submit --videos four` 串联。用模拟响应，阻断真实网络。
- 更新 `tools/tower_submit/README.md`，加 `videos` 用法。
- 用 `powershell -NoProfile -ExecutionPolicy Bypass -File tools\tower_submit\tower.ps1 selftest` 跑测试，全部通过。

## 硬性禁止

- 不要读取 `submission/TOWER_ACCOUNT_PRIVATE.txt`，不要登录官网，不要对 `challenge.tower-benchmark.com` 发出任何请求。
- 不要连接服务器或模型服务。
- 不要改与本任务无关的文件，不要提交 git commit。可以在 `PROJECT_LOG.md` 末尾追加一条简短记录。

## 交付

最后的回复用中文简述：新增了什么、测试结果、还有哪些行为只能等用户实测确认。
