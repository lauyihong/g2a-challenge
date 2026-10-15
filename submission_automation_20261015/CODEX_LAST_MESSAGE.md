已完成，文件在 `submission_automation_20261015/`：

- [使用说明](C:/Users/arche/Documents/tower-challenge/submission_automation_20261015/README.md)：会话复制方法及首次实测顺序。
- [提交脚本](C:/Users/arche/Documents/tower-challenge/submission_automation_20261015/tower_submit.py)：九个子命令，写操作默认 dry-run。
- [API 记录](C:/Users/arche/Documents/tower-challenge/submission_automation_20261015/API_NOTES.md)：已定位鉴权、endpoint、qualification、queue、retry、结果和视频接口。REA 不可用，采用手工分析。

验证通过：30 项离线测试、全部 `--help`、四类离线 dry-run、资源哈希及敏感 URL 扫描。实际公开 API 请求仅一次验证码配置 GET。

登录后响应、逐 episode 计数字段及写接口行为仍待用户实测。**本次没有登录、发送官网写请求、连接模型服务或提交 commit。**