# 本次验证记录

日期：2026-10-15。状态：**实现与离线验证完成；登录后 API、写请求和正式评测未验证**。

## 网络边界

- 仅匿名公开 GET：静态资源 27 次、公开业务 API 1 次，总计 28 条 MANIFEST 记录。
- 唯一业务 API：`GET /api/v1/auth/captcha`，HTTP 200，确认 Geetest 的 `required/available/provider/captcha_id` 结构。没有请求登录后接口。
- 顺序抓取，GET 之间至少等待 1.1 秒；未发送 POST/PUT/PATCH/DELETE，未登录或注册，未运行浏览器/下载代码、模型预检或服务器连接。
- REA 工具未在当前会话暴露，PATH 无现成 CLI；使用手工分析，没有安装/升级。

## 静态证据完整性

- `audit_delivery.py` 校验 MANIFEST 全部 28 条记录的 SHA-256，全部一致。
- source map/manifest 候选及部分字符串解析候选返回首页 HTML，已在 API_NOTES 中说明，不视为有效源码或独立资源。
- Windows 对文件名大小写不敏感，抓取 `manifest.json` 最初与证据清单 `MANIFEST.json` 冲突。现改存 `site_manifest.json`，并用 SHA-256 完全相同的已抓取首页字节恢复原响应；该记录保留原 URL/状态/抓取时间/哈希及 `storage_note`。抓取程序已修正命名规则。

## Python 离线测试

使用本机已安装 Python 3.12，标准库，不安装依赖。

```text
python -B -m unittest discover -s submission_automation_20261015 -p test_tower_submit.py -v
Ran 30 tests
OK
```

覆盖内容：

- 四种写命令默认 dry-run；无会话不联网，有会话只 GET；无凭证执行拒绝。
- 模拟执行时 save/check/queue/retry 的路径、JSON、CSRF、Idempotency-Key、expected_retry_generation。
- Task3-2/10 Hz 精确筛选，内部/错误频率/歧义 release 拒绝。
- qualification 不通过、未知状态、错误 preflight ID、endpoint/release 不匹配均停止。
- queued+running 达到六条时拒绝提交；分页/总数不完整时停止。
- 资格等待成功、失败详情、watch 终止条件。
- Retry 只允许 failed + retry_allowed + 未完成条目；不重跑已评分条目。
- 401/403/429、重定向、超时、409 冲突均不重试；错误回显 URL/会话/CSRF 脱敏。
- 不运行 dry-run 模型预检；模拟预检失败输出不泄漏 URL，子进程不继承官网会话环境变量。
- result 保留模拟逐条计数，ODR 不缩放；主指标 null 时按官网回退，合法 0 不被覆盖。
- URL、URL 编码、JSON 转义、凭证字段脱敏；参数解析错误不回显输入；结果文件拒绝覆盖。

所有 HTTP 均为 FakeOpener 模拟，真实 socket 被阻断；测试中的 `--execute` 没有发送任何官网请求。episode fixture 是合成结构，不是已经确认的服务端 schema。

## CLI 与私有连接单审计

`audit_delivery.py` 在禁止网络/子进程的上下文中运行主帮助和九个子命令帮助，并调用四类实际离线 dry-run。保存模板使用连接单中的 `act` 路由，连接单只读入内存，输出经检查不含真实 URL 或其凭证后缀。

对本次交付文件与 raw_site 的本地扫描通过：未发现连接单中的完整 URL 或凭证后缀。扫描不包括本来就存在、由外部运行器维护的 `CODEX_BRIEF.md` / `codex_run.log`，未更改这两个文件。会话凭证从未用于本次实测。

复查命令：

```text
python -B submission_automation_20261015/audit_delivery.py
```

## 验证限度

首次由用户登录运行时仍需验证 Cookie/CSRF、真实 release、所有登录后响应形状、逐 episode 明细字段和服务器写操作语义。当前证据不能声称已保存 endpoint、资格通过、已排队、已重试、已得到正式成绩，亦不能把接口检查当作仿真评测。
