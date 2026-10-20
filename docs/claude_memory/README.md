# Claude Code 工作备忘快照（2026-10-20）

本目录复制自本机 Claude Code 的项目记忆 `~/.claude/projects/C--Users-arche-Documents-tower-challenge/memory/`。只包含笔记，不含任何凭证；凭证文件和 SSH 私钥一律不进仓库。

## 在另一台电脑上恢复
1. clone 本仓库。
2. 打开一次 Claude Code，让它生成项目目录：`~/.claude/projects/<路径转成的目录名>/`。目录名由仓库所在的绝对路径决定，例如 `C:\Users\<你>\Documents\tower-challenge` 对应 `C--Users-<你>-Documents-tower-challenge`。
3. 把本目录下除 README.md 以外的 `*.md` 复制到该项目目录下的 `memory/` 子目录。
4. 下面这些不在 git 里，需要另外安全地拷过去（加密 U 盘或密码管理器）：
   - SSH 私钥 `~/.ssh/aliyun_tower_deploy`、`~/.ssh/mit_media_tower`；
   - `submission/` 下的 4 个 `*_PRIVATE.txt`；
   - 如果需要官网录像，拷 `official_results/videos/`（约 1.2 GB，已被 .gitignore 忽略）。

权威的执行记录仍然是仓库根目录的 `PROJECT_LOG.md`，协作规则在 `AGENTS.md`。
