---
name: github-pages-site
description: 用户的 GitHub Pages 个人站 lauyihong.github.io：本地克隆位置、子页面放法、加密的项目总结页怎么更新、推送方式
metadata:
  node_type: memory
  type: reference
  originSessionId: 0d27b14c-25c4-4efc-936a-ebee506c6812
  modified: 2026-10-19T00:27:42.538Z
---

用户个人站 https://lauyihong.github.io/ ，仓库 github.com/lauyihong/lauyihong.github.io，本地克隆在 `C:\Users\arche\Documents\lauyihong.github.io`。
- Vite + React 站，push 到 main 触发 GitHub Actions 部署；静态子页面放 `public/<子目录>/`，原样复制到站点。
- 2026-10-15 已发布 `/g2a-challenge/`（Task3-2 官网评测录像，G15000events-hold100 与 ACT 各 10 条）；源文件在 tower-challenge 的 `site_task32_20261015/`。
- 这台机器没有全局 git 身份：提交时用 `-c user.name="YIFENG LIU" -c user.email="91640327+lauyihong@users.noreply.github.com"`（与仓库历史作者一致）。
- 推送：Bash 里的 git push 无法弹登录；改用终端面板（run_in_terminal）运行 `git -C ... push origin main`，由用户在浏览器完成 Git Credential Manager 登录。不要自己去翻已存凭证。10-18 那次推送没弹登录（凭证已缓存）。

## 加密的项目总结页 /project-summary/（10-18 建立）
- 每次更新 PROJECT_SUMMARY_*.md 后都要重新发布。工具是网站仓库里的 `scripts/encrypt-page.mjs`（`npm run encrypt-page -- <md> <html> --title "Project Summary"`）：用 marked 转 HTML，再用 PBKDF2-SHA256（60 万次）+ AES-256-GCM 加密，浏览器本地解密；脚本自带两项自检（能解密还原、页面骨架里没有原文片段）。
- 原稿复制到 `private/`（已加进 .gitignore，绝不提交）；输出到 `public/project-summary/index.html`，只提交这一个文件。
- 密码只由用户在终端标签里输入：不设 PAGE_PASSWORD，脚本会隐藏输入、输两遍。密码不进聊天、不进任何文件。至少 12 个字符；太短会报出收到几个字符并让用户重输（10-18 第一次就因为太短失败过）。
- 只改页面样式/交互（模板在脚本的 buildPage 里）时，用 `npm run encrypt-page -- --reskin public/project-summary/index.html`：沿用原密文重建页面，不需要密码，也不用让用户再输一遍。总结内容变了才需要重新加密。
- 发布前检查：grep 原文词结果为 0、`git check-ignore private/...`、只暂存该 html，给用户看要提交的内容后再推送。
