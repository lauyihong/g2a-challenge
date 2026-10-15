已新增 `submit` 一键流程及 `--resume`，支持资格检查、排队、等待评测、结果导出和脱敏进度日志；默认 dry-run，不自动 Retry。账号会话的 GET 401 可续期一次，POST 不重发。README 和项目日志已更新。

指定 `selftest` 命令通过：**57 项离线测试全部成功**。

仍待用户实测：tracks/preflight 结构、写接口与新 run 可见时序、真实会话续期、逐 episode 结果字段。本次未读取真实账号文件，未连接官网、服务器或模型服务，未提交 commit。