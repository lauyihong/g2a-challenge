# Task3-2 实验看板（claude.ai 私有页面）

- **看板页面**：`index.html`。发布到 claude.ai，页面声明 `db` 和 `assets` 两个能力。
- **数据存放**：实验、结果、录像索引都在页面数据库里，不写进页面源码。
- **权威记录**：`PROJECT_LOG.md` 仍是权威记录，看板只是视图。
- **数据格式**：见 `SCHEMA.md`。

## 文件

| 文件 | 作用 |
|---|---|
| `SCHEMA.md` | 数据约定：标识符、各 JSON 文件的字段、隐私规则 |
| `build_data.py` | 在阿里云 `evaluation/dashboard_20261015/` 运行。从每条 episode 的原始文件重算结果，复刻环境的数据从租用服务器只读同步过来，输出 `out/*.json` |
| `make_media.py` | 在阿里云运行。生成每个 run 的终态缩略图拼图，并把选定录像转码成宽 960、每条不超过 2 MB |
| `data/experiments.json` | 实验卡片的初始内容，由 Claude 维护 |
| `prepare_docs.mjs` | 把数据拆成一个文档一个 JSON 文件（`data/docs/`），并生成 ArtifactData 的批量写入清单 |
| `dev_harness.mjs` | 本地预览：`node dashboard_20261015/dev_harness.mjs`，用内存数据库模拟 claude.ai 的 db。只用于开发，不发布 |

## 刷新步骤（Claude 执行）

1. **重算数据**：在阿里云重跑 `build_data.py`，对账全部通过后，把 `out/*.json` 拷回本地 `data/`。
2. **新录像（如果有）**：
   - 在阿里云用 `make_media.py` 转码；
   - 用 Artifact 素材上传到页面；
   - 把返回的 url 记进 `data/assets_map.json`。
3. **生成写入清单**：运行 `node dashboard_20261015/prepare_docs.mjs`。
4. **写入数据库**：
   - 先用 ArtifactData `list` 读出已有文档的 `version`；
   - 已存在的文档，写入时必须带 `if_version`；
   - 实验卡片只用 `update` 改 Claude 负责的字段，不覆盖页面上改过的状态和备注；
   - `meta/status` 最后写；
   - 不再产生的旧文档要删掉。
5. **读回页面写入的内容**：
   - `video_requests`：处理补录请求；
   - `experiment_notes`：读页面上留的备注；
   - `experiments`：查 `status_by: page` 的状态改动。

## 边界

- 只读：
  - 原始结果；
  - 租用服务器上的任务 3。
- 不碰：服务、网关、隧道、官网。
- 隐私：输出不含主机、IP、端口、URL、连接或 trial id、密钥路径、`submission/*PRIVATE*` 的内容。
- 录像范围：只上传我们自己的 rollout，不上传官方示范视频。
