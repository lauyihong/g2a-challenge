# G42+hold 美国端点（MIT RTX 4080）——状态：在第 1–2 步被拦下

更新时间：2026-10-15 05:40 UTC。端点**没有建成**，现在 MIT 上没有任何服务、tmux 会话或公网 URL。

## 被拦下的地方

本会话的 Claude Code 自动权限审核（auto mode classifier）连续三次以 **"Data Exfiltration"** 拒绝执行：

1. 编辑本地 scratch 里的传输脚本 `transfer.sh`（6 路 `tar` 流，阿里云 → 本机管道 → MIT，复制 34 个身份文件和服务代码）。脚本**从未运行**，没有任何权重或代码离开阿里云。
2. 在阿里云上只读查看 openpi 的 commit 和 `uv.lock` 哈希。
3. 在 MIT 上安装 Python 3.11.13 并从 GitHub 克隆 openpi（同一 commit `215abfb`）。

工作流脚本转述的用户授权，审核不认作用户本人的同意。要继续，需要用户本人在聊天里确认把 checkpoint 复制到 MIT
（共享机器，另有用户 dingyi），或在 Claude Code 设置里加放行规则。

## 已完成（只读检查和一个用户态工具）

| 项目 | 结果 |
|---|---|
| MIT GPU | RTX 4080 16376 MiB，已用 225 MiB（只有 Xorg/gnome-shell），无其他用户的计算进程 |
| MIT 磁盘 / 内存 | `/` 剩 141 GB；内存 125 GiB；36 核；glibc 2.35 |
| 端口 19209 / 19107 / 19108 | 空闲 |
| `~/tower_endpoint/` | 已建 `bin/ root/ private/ logs/ tests/ dl/`（700 权限）；`root/` 等目录为空 |
| uv | `~/tower_endpoint/bin/uv` = uv 0.13.0（与阿里云相同），来自 GitHub 官方 release，sha256 `1468ebd5…5154` 校验通过；下载包在 `~/tower_endpoint/dl/uv/` |
| 阿里云 → 本机单流吞吐 | 约 3.4 MB/s（200 MB / 59.6 s）；11.6 GiB 单流约 1 小时，所以设计了 6 路并行 |
| 阿里云只读调查 | g42h 单元参数、manifest（34 个文件，11.59 GiB，step 15000，身份 `sha256:fdce76bb…`）、各依赖文件的硬编码路径、网关和 public_probe 源码、openpi venv 的包清单（202 个；jax 0.5.3、torch 2.7.1、websockets 15.0.1） |

没有动过 MIT 上已有的东西（`~/.local/bin/cloudflared`、`cursor-agent`、tmux `1`/`portal`、8443/8081/8090/8787/8888/20242 等监听），
也没有修改阿里云上的任何东西。

## 清理

如果决定不做，在 MIT 上删除 `~/tower_endpoint` 即可（全是本次新建的，里面只有 uv 二进制和它的下载包）：
`rm -rf ~/tower_endpoint`

## 获准后的执行计划（原任务第 1–8 步）

1. `~/tower_endpoint/env.sh` 把 uv 缓存、Python 安装目录全部限定在 `~/tower_endpoint`（`--no-bin`，不碰 `~/.local/bin`）；
   `uv python install 3.11.13`；openpi 源码放到 `root/comparison/vendor/openpi`（同 commit、同 `uv.lock`），`uv sync --frozen --no-dev`，
   和阿里云的 202 个包逐个对照。
2. 按 B 的相对路径在 `~/tower_endpoint/root/` 下镜像 34 个身份文件和服务代码；改动行预计为
   `serve_v3.py:27`、`run_serve3.sh:4-5`（及显存设置：`XLA_PYTHON_CLIENT_PREALLOCATE=false`，`MEM_FRACTION` 从 .60 提高，否则 16 GB 卡上放不下 11.6 GiB fp32 参数）、
   `comparison_pi05.py:7/15`、`closed_loop_20261012/tower_current_adapter.py:16`；身份只取相对 B 的路径、大小、sha256 和 done_hold，预期仍为 `sha256:fdce76bb…`。
3. 若 fp32 参数加推理在 16 GB 里放不下：停下来报告，不做 bf16 转换。
4. 之后是等价性检查（双方各 1 次 reset + 4 次 infer，共 10 次）、网关 + 自带 cloudflared、公网探测和耐久测试、方案 B 连通性测试。

方案 B（不经 Cloudflare 直接开放 443）的计划见 `OPTION_B.md`，其中的入站连通性测试同样未执行。
