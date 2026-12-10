# RAX-AM · Sakai 团队

**面向 TOWER 长程双臂操作的经典 RGB 感知、学习型技能选择与动作执行。**

[最终评测代码](https://github.com/lauyihong/g2a-challenge/tree/sakai-verification) · [代码与模型映射](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/MAPPING.md) · [权重](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/CHECKPOINTS.md) · [技术报告](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/report/TOWER_Sakai_technical_report.pdf) · [English](README.md)

## 从这里开始

最终 RAX-AM 实现在 **`sakai-verification`** 分支。默认分支保留早期实验及下方比赛介绍；选择代码前请先查看[分支导航](docs/BRANCHES.md)。

| 你想做什么 | 入口 |
|---|---|
| 运行最终评测策略 | [安装与启动说明](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/README.md)、[历史干净环境检查](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/VERIFICATION_20261111.md) |
| 找到匹配的代码与权重 | [提交映射](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/MAPPING.md)、[权重清单](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/CHECKPOINTS.md) |
| 理解模型如何训练 | [训练入口](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/README.md#5-training) |
| 查看早期 Task4 / Task5 实验 | [分支导航](docs/BRANCHES.md) |
| 提交复现结果或改进方案 | [参与说明](CONTRIBUTING.md) |

从当前公开仓库取得固定版本：

```bash
git clone --single-branch --branch sakai-verification https://github.com/lauyihong/g2a-challenge.git rax-am
cd rax-am
git checkout a5f5ffb3114df4b0b8ddd910b6b04cd4ddb2c949
```

随后按该分支说明安装依赖、下载权重、校验身份并启动。历史 README 的 clone 命令仍使用旧仓库名称，请使用上面的当前仓库地址。RAX-AM 策略推理可用 CPU，训练使用 PyTorch；完整仿真另需模拟器与相应 GPU 环境。11月11日的验证覆盖包身份和协议探针，不等于本轮重新完成了仿真评测。

## 方法与发布状态

官方训练示范提供技能标签与动作目标，RAX 提供几何重定向及教师增广，学习型选择器和执行器结合经典 RGB 感知与策略状态生成动作块；系统还包含经典安全过滤及版本相关的控制模块。[技术报告](https://github.com/lauyihong/g2a-challenge/blob/sakai-verification/report/TOWER_Sakai_technical_report.pdf)说明数据使用与各模块职责。

送审归档中已有评测实现、训练脚本和权重映射。可移植的完整训练流程与自主演进循环仍是开发目标，尚未作为完整流水线验收发布。

成绩口径：最佳单次 RAX-AM 提交为 **91.93 分、91/100 成功**。**93.58** 是跨提交逐变体取最高的组合，包含 RAX 程序版；**93.50** 排除程序版，但仍组合了包括 π0.5 在内的学习型提交。详见报告结果与附录 A。

欢迎围绕教师增广、动作模型压缩和失败恢复开展可复现比较，提交时请按[参与说明](CONTRIBUTING.md)注明代码、模型版本和评测条件。

---

## 原比赛介绍

<div align="center">
  <img src="assets/tower-logo.png" alt="TOWER" width="600" />
  <h1>TOWER CoRL Challenge</h1>
  <p><strong>长程双臂积木塔操作 · <a href="https://actiongapworkshop.github.io/">G2A: From Generative Models to Robot Actions（CoRL 2026 Workshop）</a></strong></p>
  <p>
    <a href="https://challenge.tower-benchmark.com/">官网</a> ·
    <a href="https://challenge.tower-benchmark.com/docs/">文档</a> ·
    <a href="https://huggingface.co/spaces/tower-benchmark/TOWER-Leaderboard">排行榜</a> ·
    <a href="#参赛流程">参赛流程</a> ·
    <a href="#提交内容submit-your-run">提交</a> ·
    <a href="docs/protocol.md">协议</a> ·
    <a href="README.md">English</a>
  </p>
  <img src="assets/previews/task1-3_tower_transfer_3.jpg" alt="Tower Transfer 3 层：四路相机的起始帧（上）与结束帧（下）" width="900" />
</div>

仿真中的长程双臂积木塔操作。参赛者用 **TOWER-SimData** 训练策略，把策略部署成一个
WebSocket 服务；组委会在 TOWER Isaac Sim 评测平台上调用你的服务完成评测。
**参赛者不需要安装 Isaac Sim 或评测代码。**

## 资源

| 资源 | 链接 |
|---|---|
| 比赛官网（提交入口） | [challenge.tower-benchmark.com](https://challenge.tower-benchmark.com/) |
| 文档 | [challenge.tower-benchmark.com/docs](https://challenge.tower-benchmark.com/docs/) |
| 训练数据（331 条，225 GiB，HDF5） | [tower-benchmark/TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData) |
| 仿真资产 | [tower-benchmark/TOWER-Assets](https://huggingface.co/datasets/tower-benchmark/TOWER-Assets) |
| 策略服务协议 | [docs/protocol.md](docs/protocol.md) |
| 排行榜 | [tower-benchmark/TOWER-Leaderboard](https://huggingface.co/spaces/tower-benchmark/TOWER-Leaderboard) |

## 任务

六个任务：Tower Transfer（2/3 层）、Cross Tower Transfer（2/3 层）、Vertical Stacking（2/3 层），
文件夹命名见 [README.md](README.md#tasks)。两台 AgileX Nero 7 自由度机械臂（`left`、`back`），
四路 RGB 相机，18 维绝对动作。SimData 没有官方划分，全部可用于训练。

每张图为一条示范的四路相机画面：上排为起始帧，下排为结束帧。

<table>
  <tr>
    <td align="center"><img src="assets/previews/task1-2_tower_transfer_2.jpg" width="420" /><br/><b>Task1-2</b> Tower Transfer（2 层）</td>
    <td align="center"><img src="assets/previews/task1-3_tower_transfer_3.jpg" width="420" /><br/><b>Task1-3</b> Tower Transfer（3 层）</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/previews/task2-2_cross_tower_transfer_2.jpg" width="420" /><br/><b>Task2-2</b> Cross Tower Transfer（2 层）</td>
    <td align="center"><img src="assets/previews/task2-3_cross_tower_transfer_3.jpg" width="420" /><br/><b>Task2-3</b> Cross Tower Transfer（3 层）</td>
  </tr>
  <tr>
    <td align="center"><img src="assets/previews/task3-2_vertical_stacking_2.jpg" width="420" /><br/><b>Task3-2</b> Vertical Stacking（2 层）</td>
    <td align="center"><img src="assets/previews/task3-3_vertical_stacking_3.jpg" width="420" /><br/><b>Task3-3</b> Vertical Stacking（3 层）</td>
  </tr>
</table>

预览图来自 [TOWER-SimData](https://huggingface.co/datasets/tower-benchmark/TOWER-SimData)（CC BY 4.0）。

## 时间线

| 日期（AoE） | 事项 |
|---|---|
| **2026 年 10 月 4 日** | 比赛开放，开始报名 |
| **2026 年 10 月 31 日** | 提交截止 |
| **2026 年 11 月 12 日** | 公布结果，CoRL 2026 Workshop 现场报告（美国得州奥斯汀） |

## 参赛流程

1. **报名**：在[比赛官网](https://challenge.tower-benchmark.com/)注册队伍。
2. **训练**：基于 TOWER-SimData 训练策略，架构不限；使用额外数据须申报。
3. **起服务**：使用 [`policy_server/serve_policy.py`](policy_server/serve_policy.py)，
   或沿用你现有的 openpi 服务，只需实现 `Policy.infer`：

   ```bash
   pip install -r requirements.txt
   export TOWER_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
   python policy_server/serve_policy.py --port 8000 --checkpoint /path/to/ckpt
   ```

4. **暴露端口**：不需要公网 IP、域名，也不用付费。推荐免费的
   [Cloudflare Quick Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/)，
   无需注册账号。详细步骤见 [docs/public_endpoint.md](docs/public_endpoint.md)。

   ```bash
   cloudflared tunnel --url http://localhost:8000
   # 输出 https://<随机名>.trycloudflare.com，提交时写 wss://<随机名>.trycloudflare.com
   ```
5. **自检**：在外网机器上运行，与评测端调用方式完全一致：

   ```bash
   python tools/check_policy.py wss://your-host:8000 --api-key-env TOWER_API_KEY \
       --output check_report.json
   ```

6. **提交**（见下），并在填写的可用时间窗口内保持服务在线。

## 提交内容（Submit your run）

在比赛官网提交：**[challenge.tower-benchmark.com](https://challenge.tower-benchmark.com/)**，详细步骤见[文档](https://challenge.tower-benchmark.com/docs/)。需准备：

| 内容 | 必需 | 说明 |
|---|---|---|
| `submission.json` | 是 | 按 [`submission/submission_template.json`](submission/submission_template.json) 填写：队伍、联系人、模型、服务地址、可用时间窗口 |
| `check_report.json` | 是 | 提交前 24 小时内对该地址运行 `tools/check_policy.py` 的输出 |
| API key | 是 | 只填在提交表单里，使用专用 key |
| 方法说明 | 前列队伍 | 1–2 页 PDF：模型结构、训练数据、训练算力 |

提交后：组委会先复跑自检（失败不计次数）→ 在你的时间窗口内跑完全部任务（初始布局和种子固定且不公开）→
核验后更新排行榜。

规则：每队取最好一次评测成绩（提交次数上限见[文档](https://challenge.tower-benchmark.com/docs/)）；评测期间不得更换模型；策略只能使用提供的观测，
禁止人工干预、读取仿真器内部状态或针对测试布局硬编码；前列队伍需提供推理代码或 Docker 镜像供复核。

## 评测指标

| 层级 | 指标 | 定义 |
|---|---|---|
| 任务级 | 任务成功率 ↑ | 完整成功 episode 数 ÷ 有效 episode 数 |
| 操作级 | 抓取成功率 ↑ | 成功抓取的目标块 ÷ 全部预定目标块 |
| 操作级 | 放置成功率 ↑ | 稳定放置的目标块 ÷ 全部预定目标块 |
| 长程级 | 长程进度率 ↑ | 按顺序连续完成的任务点 ÷ 全部任务点 |
| 安全级 | 扰动物块数 DBC ↓ | 每个 episode 被扰动的非目标块数（同一块只计一次） |

排名（草案）：六个任务的平均任务成功率；并列时依次比较平均长程进度率、更低的 DBC、更早的提交时间。
推理期间仿真暂停，网络延迟不影响分数，但单次请求超过 60 秒未回复记为失败。

## 联系方式

- 官网：[challenge.tower-benchmark.com](https://challenge.tower-benchmark.com/) · [文档](https://challenge.tower-benchmark.com/docs/) · [排行榜](https://huggingface.co/spaces/tower-benchmark/TOWER-Leaderboard)
- 邮箱：[corl_action_gap_workshop_pc@googlegroups.com](mailto:corl_action_gap_workshop_pc@googlegroups.com)
- Discord：[加入 challenge 服务器](https://discord.gg/RN4xGnMJ3G)
- 问题反馈：在本仓库提 issue

微信答疑群（扫码入群；二维码会定期更新，过期请在 Discord 或邮件中索取）：

<img src="assets/wechat-group.jpg" alt="微信群二维码" width="280" />
