# RAX-AM

**从示范和结构化 RAX 教师出发，学习技能选择与紧凑动作模型。**

[English](README.md) · [训练说明](docs/TRAINING.md) · [技术报告](report/TOWER_Sakai_technical_report.pdf) · [参与贡献](CONTRIBUTING.md)

这是 Sakai 团队面向 TOWER 双臂操作挑战的开源策略项目。RAX-AM 将传统 RGB 感知与学习得到的技能选择器、动作执行器结合，**推理只需 CPU，无运行时大语言模型或外部 API**。我们开放代码、权重、训练入口和校验工具，让参赛者能够运行、检查并共同改进这一方法。

首发版基于 `sakai-verification` 送审档案整理。`tree/` 保留历史代码；便携命令行是本次新增的研究预览版。

## 策略演示

| 塔迁移 · RAX-AM v6d | 插入 · RAX-AM v6d |
|---|---|
| [![塔迁移](docs/media/t13_raxam_v6d.jpg)](docs/media/t13_raxam_v6d.mp4) | [![插入](docs/media/t52_raxam_v6d.jpg)](docs/media/t52_raxam_v6d.mp4) |

点击预览查看历史比赛运行录像。下方 CPU 自检不会启动模拟器，也不会生成这些录像。

## 方法与结果

训练路径：**合法训练划分中的示范 → RAX 技能结构与几何重定向教师 → 技能/动作标签 → 学习选择器与执行器 → NumPy 动作权重**。

部署路径：**官方 RGB 图像、指令、关节/夹爪状态 → 传统感知 → 技能选择 → 30 Hz、最多 16 行动作块**。策略可以使用自身命令历史，不能读取示范后续动作或仿真物体真值。训练期特权标签的用途在报告与输入审计中披露。

| 历史评测口径 | 结果 |
|---|---|
| 单次 RAX-AM v6d 全十变体提交 | **91.93 分，91/100 局成功** |
| 团队跨提交、逐变体取最优 | 93.58；包含 RAX 程序与 π0.5，不能称为单个 RAX-AM 的成绩 |

出处见[报告](report/TOWER_Sakai_technical_report.pdf)和[提交映射](SUBMISSIONS.json)。当前仍含传统感知、任务结构及版本化动作处理；“自主演进并超越 RAX 教师”是下一步研究问题，**尚非已验证结论**。

## 快速开始

需要 Python 3.11+。首次推荐 T1–3：约 **12.8 MB 权重**，无需 GPU、数据集或 Hugging Face 登录。

```bash
git clone --branch codex/rax-am-first-release --single-branch https://github.com/lauyihong/g2a-challenge.git rax-am
cd rax-am
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 改用：.venv\Scripts\Activate.ps1
python -m pip install -e .
rax-am fetch --task t123
rax-am demo --task t123 --output runs/t123-smoke.json
```

`fetch` 按任务下载固定版本权重，校验大小、SHA256 和原始后端身份；不下载额外的 π0.5 权重。`demo` 对真实网络运行合成特征前向计算，再用空白图像验证本地协议、重置与安全保持动作。输出 `software_status: PASS` 只说明软件自检通过，`simulation: NOT_RUN` 明确表示未做仿真评测。

其他任务：`t4-2`、`t4-3`（共享约 32 MB 包），`t5-2`、`t5-3`（每个历史包约 377 MB，因为完整身份涵盖两个变体的网络）。先执行对应 `fetch`，再执行 `demo`。

```bash
rax-am fetch --task t4-2
rax-am serve --task t4-2 --port 8000
```

服务只监听 `ws://127.0.0.1:8000`，协议为 `tower-infer-v1`，策略标识为 `rax-am-preview-t4-2`。需另接匹配的官方评测客户端与轨道；每个进程运行一个后端。便携版有独立身份，不冒充历史正式提交版本。安装不包含 Isaac Sim。

## 训练入口

```bash
python -m pip install -e ".[train]"
rax-am train --task t4-2 --data data/t4/task4-2_full_tower_pushdown_2 --out runs/t4-2 --dry-run -- --device cpu
```

准备好[训练说明](docs/TRAINING.md)列出的数组后，移除 `--dry-run` 即可调用原训练器并导出 `.npz`。T4 可用 CPU；T5 原训练器要求 CUDA。入口记录输入与输出哈希。原始 HDF5 到训练数组的预处理尚未全部便携化，完整重训也尚未在首发环境验证，不能将此命令理解为一键复现历史成绩。

## 一起推进什么

- 补齐可复现的教师造数流程、冻结数据划分和来源记录。
- 在相同闭环评测下比较更小模型、延迟与成功率。
- 检验纠错数据和更好的教师标签能否让学生超越 RAX。
- 分别消融传统感知、技能边界、重定向和动作后处理。

欢迎提交[问题与实验建议](https://github.com/lauyihong/g2a-challenge/issues)或 PR。请附任务、版本、环境和证据，区分接口自检与仿真成绩。详见[贡献说明](CONTRIBUTING.md)、[研究路线](docs/ROADMAP.md)、[首发验证](docs/VALIDATION.md)。

自有代码采用 [MIT](LICENSE)；第三方代码、官方数据/协议资产和独立发布的权重保留各自适用条款，见 [THIRD_PARTY.md](THIRD_PARTY.md)。原送审说明保留在 [HISTORICAL_VERIFICATION.md](HISTORICAL_VERIFICATION.md)。TOWER 是本项目使用的基准；本仓库的主角是 RAX-AM 策略。
