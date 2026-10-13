# 官方仓库只读参考

本目录保存 TOWER / G2A 挑战**官方仓库**的只读参考，与本工作区自身的 git 历史完全隔离。

- 来源：https://github.com/yqi19/corl_challenge.git
- 固定提交：`711dac86c5a99b215b6bc5459c9b99096a80b6bb`（2026-10-04，"Remove remaining TBDs and draft status from READMEs"）
- 形式：`corl_challenge-upstream.bundle` —— 包含官方仓库的完整历史（所有分支/引用）。

## 如何从 bundle 恢复官方仓库（需要时）

```powershell
git clone "C:\Users\arche\Documents\tower-challenge\reference\corl_challenge-upstream.bundle" corl_challenge_official
```

## 说明

- 本工作区（上一级目录）是**独立的新 git 仓库**，不包含官方 `origin` 远端，不会误推到官方仓库。
- 官方的 README、docs、policy_server、tools、assets 等文件此前已存在于工作区根目录（作为工作时实际使用/参考的副本），保持原样；本 bundle 额外提供一份未改动的官方快照以便随时比对或恢复。
- 本目录内容视为只读，不在此处开发。
