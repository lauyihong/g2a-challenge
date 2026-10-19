# TOWER 官方文档对照：差距分析（2026-10-15）

- 文档来源：`official_docs_20261015/`，抓取时间为 2026-10-15 02:52 UTC。`html/` 是逐字保存的 HTML，内容完整。`text/*.md` 是转出的可读文本。
- 更正（约 03:40 UTC）：§4-10 所说 actions、encoding、python-example 三页的截断已经修好，`fetch_docs.mjs` 改为先保护代码块再去标签，三页重新生成。其余 10 页的文本没有变化。这三页的行号与本报告引用的行号可能略有出入，其余页面的引用不受影响。
- 引用格式：官方文档写作 `text/<页>.md:<行>`；入门套件写作 `SKILL.md:<行>` 或 `contract.md:<行>`（均位于 `starter_kits/adapter/tower-policy-adapter/`）；我方文件写仓库相对路径加行号；服务器证据注明“服务器”，全部为只读检查所得。
- 时间统一用 UTC；个别地方附 CST（UTC+8）。本文不含任何带秘密路径的 URL。
- 本报告合并了协议、运营、任务、参考实现四位审查者的结论，已去重。“负责”一栏中，“你”指用户，“Claude”指本助手。

---

## 1. 一句话结论 + 最紧急的 3 件事

**结论：** 接口和协议层面我们基本符合文档，ACT 10/10 跑通就是证明。官网上的失败（Y30000 两次 0/10，A15000 4/10）都出在运营层面。Y 是排队期间停了服务。A 的 5 次中途断线，原因还没查清：公网只有一条 Quick Tunnel、只有一条 edge 连接，但 edge 断线的时刻和这 5 次断线并不重合；我方日志也不足以定位是哪一环断的。方向上有两件事要马上定：排行榜到底按哪种评测选择排名；多任务模型的 prompt 方案偏离了文档推荐的“每次请求直接用 `observation.instruction`”。

**最紧急的 3 件事：**

1. **补跑 A15000 的 6 条未完成 episode（P0，你+Claude）。** 我方能控制的前提条件都满足（10-15 03:18 UTC 只读复核）：a15k 服务从 10-14 02:53:56 UTC 起一直运行，NRestarts=0；身份没有变；路由还在；隧道从 10-12 18:04 UTC 起没有重启，URL 没变。按钮本身是否出现，只能由你在官网确认。顺序如下。
   - 你先在官网打开 View failure details 并下载失败日志。
   - 等 200 GiB 下载结束，或经你同意暂停下载。这是保守做法，文档没有规定带宽或 RTT 门槛：今天的 metadata 3.4 s 仍低于 10 s 上限，单次推理上限是 180 s，墙钟上限是 7200 s。之所以建议等，是因为 A 的断线原因还没查清。
   - Claude 跑一次只读 public probe，确认通路正常。
   - 你点 **Retry failed episodes**。
   - 补跑期间不动 a15k 服务、网关、隧道和 routes.json。
   - 依据：`text/qualification.md:32-37`。文档说这个按钮只在原 release 的兼容 worker 还在时可用；“拖得越久越可能失效”是我们的推断。
2. **定下“先看官网再动服务”的规则（P0，你+Claude）。** Y 的两次 0/10 是因为它在排队时被停服、删了权重（`text/getting-started.md:81`）。
   - 今后停止或修改任何模型服务、路由、隧道，或者改动计入 artifact_identity 的文件之前，都先到 Your runs → Evaluations 确认没有 queued、checking 或 running 的条目引用它，也没有可以 Retry 的失败评测还要用到它。“没有流量”不能当作判断依据。
   - 清理 Y/Z 降为可选。按 10-15 官网截图，Y 的两条都已失败，Z 没有评测条目，所以已经没有可取消的排队。你愿意的话，可以注销 Y/Z 端点，这只是整理（`text/getting-started.md:91-95`）。
   - g42h 排进官方队列之前，建议先加固，再跑一次官方 Check endpoint，见 P0-4（核实后降为 P1）。加固的内容是 Restart=on-failure，并和 Isaac 实验流量分开。文档只要求用 tmux 或进程守护；现在的临时 systemd 单元已经算进程守护，所以加固不是文档的硬性要求。
3. **定方向（P0，主要是你）。**
   - (a) 在官网确认排行榜按哪种选择排名：Task3-2 单任务、Task1–3（60 个 episode），还是十任务全选（100 个 episode）。这决定 Task3-2 是否还值得继续做。
   - (b) 多任务训练开始前，定下 prompt 方案。推荐用 `observation["instruction"]` 原文，再加上按 `task_variant` 选出的变体后缀，训练和服务都用同一规则。现在的 `train_mt.py:749,753` 断言写死了 HDF5 文本，必须先改。
   - (c) 你下载 “Task1–3 · six tasks” @10 Hz 和当前 Task3-2 @10 Hz 的 track.json，交给 Claude 比对。

---

## 2. 官方文档要点（按页概括）

### index（首页）
- 文档分成五块：连接模型、实现接口（协议名 `tower-infer-v1`）、用编码代理适配、使用任务指令、查看结果（`text/index.md:11-44`）。
- 首页单独强调：每次请求都把 `observation.instruction` 映射为模型的文本 prompt（`text/index.md:35`）。
- 整体流程分三步。第一步，把策略服务放到评测 worker 能连上的 WebSocket URL。第二步，在网页上保存端点并通过检查。第三步，提交评测，然后查看分数和录像（`text/index.md:48-52`）。

### getting-started（参赛者入门）
- 参考服务器用的是“保持当前位置”策略，把 `hold_policy` 换成模型推理即可。需要 Python 3.11 及以上。starter kit 包含服务器、协议辅助函数、锁定版本的依赖和 agent skill（`:7-18`）。
- 登录后按“任务 + 控制频率”下载 track.json，相机尺寸、动作边界、控制周期和超时都以这份文件为准。artifact_identity 要填真实 checkpoint 的 64 位小写 sha256（`:20`）。
- 10 Hz 和 30 Hz 要分别做资格检查，两种频率同时评测时各用一个端点（`:22,28`）。新增了 Task4（推塔）和 Task5（插入），以及“十任务全选”（100 条）；已有的 Task1–3 端点可以继续用 “Task1–3 · six tasks”（`:24`）。
- 所有 10 个变体都使用固定的数据集 revision `5ad6adc9…`（`:26`）。
- 正式评测要求 TLS、公网 `wss://`、443 端口，由 worker 主动连接；URL 可以带路径（`:30,71`）。文档给出了 Quick Tunnel 的示例命令（`:32-71`）。
- 可用性要求：排队、检查、评测全程都要保持策略服务和 cloudflared 运行；Quick Tunnel 重启会换 URL，需要重新做资格检查；端点不能要求浏览器登录；Quick Tunnel 没有可用性保证，需要稳定域名时用自有域名的托管隧道（`:81-87`）。注销端点之前，要先等检查和评测结束，或者取消评测并等 worker 停下（`:91-95`）。

### walkthrough（视频流程）
- 注册时密码至少 12 位。在 Connect your model 中选任务和频率，下载 track.json（`text/walkthrough.md:16-20`）。
- 保存模型不会启动评测。Check endpoint 有 queued、checking、passed 三种状态，通过后才能点 Queue evaluation。换任务或换频率都要重新检查（`:28-40`）。
- 每个任务 10 条 episode，每条最多 210 s 仿真时间；Task1–3 共 60 条，十任务共 100 条。实际耗时取决于 worker 空闲情况、推理和录制（`:46`）。
- 结果页显示 TSR/GSR/PSR/LHPR/ODR 和四路录像。评测中断时看 View failure details；符合条件的评测行会直接出现 Retry failed episodes，已接受的分数保留（`:50-52`）。
- 评测完成和上榜是两个独立步骤，组委会审核后才发布（`:54`）。页面附有 mp4 和中英字幕，本地尚未保存（`:7-12`）。

### websocket（连接与 metadata）
- worker 会带三个请求头：X-Tower-Task-Variant、X-Tower-Track-Version（取 `policy_track_version`）、X-Tower-Evaluation-Version。路由用 task 头，兼容性看 schema，**不要只因为评测版本号变了就拒绝连接**（`text/websocket.md:5-12`）。
- 接受连接后 10 s 内发出二进制 metadata；每个连接的状态相互独立（`:14-15`）。
- metadata 字段：protocol、type、ready、policy_id、artifact_identity、plugin、plugin_version、seed_scheme、seed_mode、supports_seed_reset，以及由 helper 生成的 observation_spec 和 action_spec（`:20-33`）。
- policy_id 为 1–128 个字符，取值范围是 `[A-Za-z0-9_.-]`。身份格式为 `sha256:` 加 64 位小写十六进制。资格检查会固定这两个值，之后每次连接都必须一致（`:36`）。
- 要用 spec helper 精确匹配 release；适配器有改动时要更新 plugin_version（`:38`）。消息顺序为 metadata → reset/reset_ack → 反复 infer/infer_result（`:40-46`）。

### encoding（二进制编码）
- 使用二进制 MessagePack，单条消息不超过 64 MiB。NumPy 数组用 ExtType 42 编码为 `[dtype, shape, bytes]`（`text/encoding.md:5-11`）。
- wire 上允许的 dtype 只有 `|u1`、`<f4`、`<f8`；图像用 `|u1`，动作必须用 `<f4`。本地 text 副本在这里被截断，完整内容见 `html/encoding.html` 或 `contract.md:169-170`。
- 参考配置关闭了 WebSocket 压缩。观测直接传原始 RGB 数组，不用 JSON 列表、base64 或 JPEG（`:13`）。

### observations（请求与观测）
- 每个请求都带五个身份字段：protocol、session_id、trial_id、request_id、policy_id。回复时要原样回显（`text/observations.md:5`）。
- observation 的字段有：schema、step_index、sim_time_s、task_variant、instruction、joint_positions（`<f4` [2,7]）、gripper_widths_m（[2]），以及按相机名组织的 images（`:15-24`）。
- 第 0 行是左臂，第 1 行是后臂，各 7 个关节；夹爪值是全开口宽度，单位为米（`:34,37`）。
- step_index 是已经执行过的控制动作数，不是推理调用的次数（`:43`）。
- 四个相机名：left_back、right_front、left_wrist、back_wrist（均带 `_camera` 后缀）。必须按名称取图；结果播放器里的“竖直显示”不影响模型收到的数组（`:48`）。
- 文档只保证 **Task4/5** 的官方观测与数据集 JPEG 朝向一致；腕部相机保留原始朝向；自己需要的变换在适配器里做（`:50`）。

### actions（动作）
- 返回有限值的 `<f4` [H,16]，1 ≤ H ≤ max_chunk_actions。每行依次为左臂 7 个关节、左夹爪全宽、后臂 7 个关节、后夹爪全宽。关节是绝对弧度，夹爪单位是米，所有值都要落在 action_lower/upper 之内（`text/actions.md:5-14`）。
- infer_result 要回显身份字段，并包含 plugin/plugin_version（与 metadata 一致）、base_seed、seed_scheme、sample_index、sample_seed、actions、dt_s。本地 text 副本在 `:31` 截断，完整内容见 `contract.md:100-121`。
- dt_s 必须等于 track 中的 action_dt_s：10 Hz 为 0.1，30 Hz 为精确的 1/30，不能四舍五入（`:35`）。
- 等待推理时仿真时间暂停（10 Hz 时每个动作对应 3 个 30 Hz tick），但推理超时和 episode 墙钟超时照常计算（`:37`）。
- chunk 上限 16。按每 chunk 16 个动作算，30 Hz 每条 episode 的推理调用次数约为 10 Hz 的 3 倍（`:39`）。

### reset-seeds（重置与种子）
- reset 消息带五个身份字段和一个 uint32 seed。收到后清空时序缓存和 episode 状态，保留权重，然后回复 reset_ack（base_seed、seed_scheme、next_sample_index=0）（`text/reset-seeds.md:5-17`）。
- sample_seed 由固定前缀、base_seed 和 sample_index 一起做 SHA-256，取前 8 字节得到（`:19`）。
- sample_seed 模式下用这个种子采样；deterministic 模式下照样回填种子字段。同一连接上可以多次 reset，不同连接之间不能共享可变状态（`:21`）。
- reset seed 只影响模型采样，与场景选择无关；重试时场景配置保持不变（`:23`）。
- `policy_seed_mode: "fixed"` 时，10 个场景都用同一个 reset seed；即使 seed 重复，reset 时也必须清空状态（`:25`）。

### task-prompts（任务指令与场景）
- prompt 就是 `observation.instruction`，每次请求都会带上，直接传给模型的文本输入。`task_variant` 只用于在需要时选择该任务专用的适配器（`text/task-prompts.md:5`）。
- 共 10 个变体，5 句官方指令。**同一任务的 2 层和 3 层变体用的是同一句话**（`:24-37`）。
- 每次请求都要读 instruction，这样一个端点可以服务多个任务；metadata 不能设定或覆盖 prompt。变体 ID 用全名，具体文字以所选 release 为准（`:39-41`）。
- 鲁棒性 release 每个任务跑 10 条 episode，每条 210 s；十任务共 100 条，Task1–3 共 60 条（`:43`）。
- 10 种场景：标称、偏轻、偏重、质量不均、低摩擦、高摩擦、整体平移（每轴 ≤15 mm，偏航 ≤10°）、逐层错位（≤8 mm/≤5°）、光照（强度 0.25–2.0×、色温 3000–8500 K、方位角变化 ≤60°）、组合场景。底座、桌面、机器人、相机标定和目标锚点固定不变，场景顺序打乱（`:45-78`）。
- 同一 release 内，所有队伍面对的场景设置相同；track 中有场景承诺值（scene commitment），比赛期间不公开场景种子。历史 nominal release 每个任务只有 5 条（`:80-84`）。

### qualification（资格检查、日志与重试）
- Check endpoint 对选中的每个变体验证 metadata、reset_ack 和 infer。检查包含两次全新的 reset，输入为全零图像和边界内的关节角（`text/qualification.md:5`）。
- 检查可以和正在进行的评测同时运行，包括同一个端点，各自使用独立的会话（`:7-10`）。每队最多 6 个排队或运行中的评测；同一时间只跑一个评测；单个评测最多 8 个 worker 并发；检查还会额外占一个会话（`:12-16`）。
- ready=true 时必须能立即推理。reset 和 infer 各自要在 inference_timeout_s 内完成，超时的调用不会重放。Task1–3 的仿真预算是 210 s；墙钟另有 episode_wall_timeout_s 限制（`:18-20`）。
- View failure details 中的日志记录尝试时间、失败阶段、仿真进度、推理次数和 WebSocket 关闭事件，时间为 UTC。**单凭连接断开，无法判断是哪一个组件关闭的**（`:26-30`）。
- Retry failed episodes 的使用条件：先恢复原端点。已接受的分数保留，包括已打分的失败 episode。补跑沿用原身份、release、频率和场景种子。worker 释放租约后按钮才出现，而且原 release 的兼容 worker 必须还在（`:32-37`）。
- `endpoint_disconnected` 指完整回复送达之前连接就关闭了，应在失败时刻对照模型服务和隧道日志排查。`websockets.serve` 要设 `ping_timeout=None`，同时保留 keepalive（`:43-52`）。

### results（结果、录像与发布）
- 五个指标的定义见 `text/results.md:10-23`。计数先在各变体内以及整套评测上求和，再做除法；计划总数包含跳过和未开始的操作（`:25`）。
- ODR 的扰动定义：非目标木块的中心位移超过 10 mm。每个操作中每块最多计一次；当前目标、固定底座和工具不计入；失败操作中的扰动也计入（`:27`）。
- 每个计划内的 episode 都有已接受的结果后，评测才定稿。协议和基础设施失败与任务结果分开记录。结果包含逐 episode 计数、评分协议、release 身份和校验和（`:29`）。
- 排名在同一 release 内比较，10 Hz 和 30 Hz 分开排名（`:31`）。**文档没有说明按哪个指标排名。**
- 录像只对本队的登录会话开放。静态相机在显示时被转正，原始视频文件和模型输入保持原字节（`:35-37`）。
- 公开挑战上的每次提交都是正式评测。evaluated 表示结果已经生成，awaiting review 表示还在等组委会审核。审核通过的是某个具体的结果校验和，结果有新版本时需要重新审核（`:43-45`）。

### python-example（参考服务器）
- 参考服务器实现了封包、NumPy codec、reset 握手和种子计数器，默认策略保持当前关节角（`text/python-example.md:9`）。
- 推理钩子为 `predict(observation, *, prompt, seed)`：prompt 就是本次请求的 instruction，seed 由当前 reset 和调用序号派生，返回绝对关节 16 维目标（`:16-20`）。
- 推理放在 worker 线程中执行。每个连接的可变状态要相互隔离，并在 reset 时清空。seed_mode 和 plugin 身份要与适配器实际情况一致（`:23`）。
- 模型自己的相机、状态、动作转换都在这个边界内完成（`:25`）。完整代码见 `html/python-example.html` 或 `starter_kits/example/server.py`；text 副本在 `:203` 截断。

### agent-skill（编码代理 skill）
- skill 位于 starter kit 的 `.agents/skills/tower-policy-adapter/`，另外也有独立 zip（`text/agent-skill.md:11-19`）。
- 交给 agent 的材料：track.json、推理代码、checkpoint、预处理配置、归一化统计。示例 prompt 要求在本地测试 reset、种子和并发连接（`:23-39`）。
- 如果相机对应关系、动作单位或夹爪语义没有写明，需要人工补充（`:41-43`）。本地验证通过后再上公网跑 Check。资格检查只验证接口，评测才衡量任务表现（`:47-49`）。

### 入门套件（SKILL.md / contract.md，只读）
- 保留模型原有的框架、预处理和推理行为。使用参赛者选定的 track，不要自己编默认值（`SKILL.md:8-17`）。
- 不要猜相机对应关系，不要为了适配模型补齐状态向量，不要把末端位姿输出当作关节角，也不要用任意裁剪掩盖映射错误（`SKILL.md:39-41,71-72`）。
- 有状态的模型每个连接用一个实例，在发 reset_ack 之前清空状态。模型 API 只接受较窄的种子时，要记录确定性的映射方式（`SKILL.md:85-96`）。
- 本地验收清单：metadata 正确；两次 infer 加一次二次 reset；不同 instruction 确实到达模型；两个并发连接相互独立；覆盖畸形输出（`SKILL.md:98-110`）。
- 与 10-12 的旧副本相比，server.py、tower_protocol.py、requirements.txt 逐字节相同；contract.md 只新增了 Task4/5 朝向一段（`contract.md:81-83`）。

---

## 3. 必须做但还没做

### P0

**P0-1　A15000 补跑：Retry failed episodes（负责：你点按钮，Claude 做预检和冻结）**
- 依据：`text/qualification.md:32-37`；`text/walkthrough.md:52`；`text/results.md:29`（所有计划 episode 都被接受后，评测才定稿）。
- 现状：官网显示 4/10 accepted、6 条未完成。track 中 `infrastructure_retries=0`（`closed_loop_20261012/task3-2_track_10hz.json:77`）。文档没有解释这个字段，“平台不会自动重试”是我们按字段名做的推断。我方能控制的补跑条件目前都满足（10-15 03:18 UTC 复核）：
  - 服务器上 tower-task32-v2-a15k 从 10-14 02:53:56 UTC 起一直 active，NRestarts=0，127.0.0.1:9205 仍在监听。
  - `serve_v2.py:42-44` 启动时会断言身份没变，manifest 的 policy_id 为 task32-pi05-A15000-v1，身份前缀 `sha256:0a0054c3…`。
  - routes.json 中仍有 pi05-a15k 路由（max_connections=12）。这一条来自 `enable_public_routes.py:51` 和 `enable_public_route_v3.py:48-51` 的代码：v3 脚本只删 Y/Z、只新增 g42h。本次没有打开 private/ 目录核对。
  - tower-task32-tunnel 从 10-12 18:04 UTC 起 NRestarts=0，公网域名没有变过。
  - 网关在 10-15 02:47 UTC 重启过一次，用来加 g42h 路由。只要网关正常运行，重启不影响 A 的 URL。
- 不补跑的后果：A 拿不到完整的 TSR/GSR/PSR/LHPR/ODR、逐 episode 计数和录像。一旦 Quick Tunnel 重启换了域名，原端点就再也无法恢复；按钮本身也有时效。
- 步骤：
  1. 你先下载 A15000 的 View failure details 日志（见 P0-2），以免补跑后难以对照。
  2. 处理带宽：等下载结束，或者由你决定暂停或限速 `tower-mt-download`（`multitask_20261015/CONTRACT.md:10` 写明不要擅自停止，见 P1-6）。
  3. Claude 跑一次只读 public probe 和隧道检查。参考标准是 metadata 低于约 2 s、RTT 低于约 3 s、隧道 NRestarts 不变。这几个数字是按 10-14 的正常值定的经验门槛，不是文档要求；文档的硬性上限是 metadata 10 s、单次推理 180 s。
  4. 可选：你先对 A 端点按 Task3-2 / 10 Hz 跑一次 Check endpoint。检查使用独立会话，不会互相影响（`text/qualification.md:7-10`）。前提是任务选择器里还有 Task3-2 单任务。如果没有，不要换成别的选择去检查 A：A 会以 invalid_task_variant 拒绝其他变体，检查必然失败，而失败的检查会不会影响 Retry，文档没写。
  5. 你点 Retry failed episodes。
  6. 补跑结束前，不重启网关、隧道和 a15k 服务，不改 routes.json，不在同一隧道上跑大流量探测。

**P0-2　取得官方失败详情，与我方日志逐条对齐（负责：你取日志，Claude 做对照表）**
- 依据：`text/qualification.md:26-30,43-46`。
- 现状：我方 obslog（UTC）记录到 A 共 11 次尝试，对应 10 个计划 episode。下面中断的几条，时间段的终点是我方最后一次回复的时刻；真正断开的时刻没有记录，网关日志不带时间戳。
  - -8：05:05:01–05:08:40，21 次推理，仿真 32.0 s
  - -9：05:06:26–05:08:40，8 次，11.2 s
  - -10：05:06:27–05:08:17，6 次，8.0 s
  - -11 到 -16：每条 132 次推理，仿真 209.6 s，正常关闭，墙钟 919–972 s
  - -17：06:48:41–06:51:02，13 次，19.2 s
  - -18：07:02:11–07:05:41，20 次，30.4 s

  我方日志里有 6 条跑满，官网只接受了 4 条，原因不明（见 §8）。
- 做法：你下载 A（以及 Y）的失败日志，交给 Claude 按 UTC 时间、推理次数和仿真时间与上表逐条对齐。同时看一下 Z 和旧 pi05 有没有排队中的条目。

**P0-3　确立“退役前先查官网”的流程；清理 Y/Z 为可选（负责：你+Claude）**
- 依据：`text/getting-started.md:81,91-95`；`text/qualification.md:12-13,32-37`。
- 做法：
  - 规则（P0，建议写进 AGENTS.md 或 PROJECT_LOG，由你决定）：停止服务、删除权重、改路由、重启隧道、改动计入 artifact_identity 的文件之前，必须先在官网确认两件事：没有 queued、checking 或 running 的条目引用它；也没有还能 Retry 的失败评测要用它。结果最终确定之前保留权重。Y 在排队期间完全没有流量（05:56→15:06），所以“没有流量”不能作为依据。
  - 清理（P2，可选）：按 10-15 官网截图，Y 的两条都已失败，Z 没有评测条目，已经没有可取消的排队（PROJECT_LOG.md:525 记录 10-14 已请你取消）。可以在 Registered endpoint 中注销 Y、Z，以及不再需要的旧 pi05、hold 等端点；不注销也没有文档规定的后果。注销不影响已有的评测和结果（`text/getting-started.md:92`）。

**P0-4（核实后降为 P1）　g42h 排进官方队列之前建议加固（负责：你批准，Claude 实施）**
- 依据：`text/getting-started.md:81` 要求排队、检查、评测全程都在线，远程机器用 tmux 或进程守护。现在的临时 systemd 单元已经是进程守护，满足文档的字面要求；下面各项是降低风险的建议，不是合规缺口。另见 `text/qualification.md:13-18`。
- 现状（服务器 systemctl，10-15 03:18 UTC 复核）：
  - tower-task32-v3-g42h 是临时单元（`/run/systemd/transient/`），Restart=no，进程一旦崩溃不会自动拉起。这是最实际的风险。
  - tower-task32-v2-a15k 也是临时单元（Restart=on-failure）。服务器重启后两者都不会恢复，这一点和 tmux 一样。
  - tower-replica-tunnel 把租用服务器的 18788 端口反向接到本机 9209，用的是同一个 g42h 进程。
  - `pi05_v3_candidate.py:27` 的 GPU_LOCK 让所有连接串行推理。单次推理约 0.1 s，复刻环境每条 episode 约每 2 s 才发一次请求，排队造成的延迟估计在亚秒级，和 180 s 的上限相比可以忽略。真正的问题是：实验进程如果出故障，会连带官方进程。
  - obslog `pi05-g42h.jsonl` 已有 12.8 MB。目前全是本地自检、复刻环境和我方探测的连接，还没有官方流量；以后实验和官方连接会混在一起。
- 做法：
  - 给官方端点单独起一个 `/etc/systemd/system` 下 enabled 的持久单元（Restart=on-failure，独立端口，必要时独立 GPU），参数和身份不变，freeze 断言会保证这一点。
  - 至少把 Isaac 反向隧道改指向另一个副本进程。
  - A 服务在补跑结束后也改成持久单元。
  - 切换必须在没有检查和评测时进行，需要你批准。
  - g42h 可能要连续在线好几个小时，Y 当时就排了约 9 小时。

**P0-5　确认排行榜按哪种评测选择排名（负责：你）**
- 依据：`text/results.md:31`（只说同一 release 内排名、按频率分开）；`text/getting-started.md:24`；`text/task-prompts.md:43`。
- 现状：我们所有提交都是 Task3-2 单任务 @10 Hz。10-14 看到的榜单页（`ADVICE_AND_METRICS_20261014.md:94`）按“变体 × release × 频率”分榜，按 TSR 排序，总表显示覆盖的变体数（x/10），总榜公式还没公布。文档现在加入了“十任务全选”和 “Task1–3 · six tasks”。
- 做法：登录后查看排行榜页面和 Connect your model 的任务选择器，确认有哪些选项、哪些 release 有榜、总榜怎么算，记进 PROJECT_LOG。如果只排多任务选择，多任务模型（甚至 Task4/5）就是上榜的前提。

**P0-6　多任务训练开始前定下 prompt 方案（负责：你决定，Claude 实施；详见 §4-4）**

### P1

**P1-1　G42h 还没有做官方 Check endpoint（负责：你）**
- 依据：`text/walkthrough.md:34-40`；`text/agent-skill.md:47-49`；`text/qualification.md:5`。
- 现状：在 `pi05-g42h.jsonl` 中，上线后的连接 23–27（10-15 02:48–02:50 UTC）都是我们自己的探测，session 以 `extern` 开头，seed 为 42。日志里没有官方检查那种“seed 0、两次 reset”的短连接，A 的官方检查见 `pi05-a15k.jsonl` 连接 7，10-14 03:38:49。
- 做法：最好先完成 P0-4 的加固。然后在官网保存 `task32-pi05-G15000events-hold100-v1` 及其 URL，选 Task3-2 / 10 Hz，跑 Check endpoint。前提是选择器里还有 Task3-2 单任务；如果没有，这个端点在单任务赛道上就没法用了（见 P0-5）。检查通过后，等 A 补跑结束再决定是否排队，因为每队同一时间只跑一个评测（`text/qualification.md:12-13`）。

**P1-2　重新下载当前 Task3-2 @10 Hz 的 track.json 并逐字段比对（负责：你下载，Claude 比对）**
- 依据：`text/getting-started.md:20`；`text/websocket.md:5-12,38`；`SKILL.md:14-17`；`text/results.md:29`。
- 现状：本地 track 是 10-12 下载的，`version 20261010-v2-ood`、`policy_track_version 20261008-v1`，sha256 `fc0aa2cd…`，本地与服务器一致。`serve_v2.py:106` 和 `serve_v3.py:126` 写死了这个路径，`tower_current_adapter.py:75` 断言 id 为 Task3-2、dt 为 0.1。A 在 10-14 通过了检查，ACT 也跑完了，说明当时接口一致。但官网此后加入了 Task4/5 和 30 Hz，release 可能已经更新。
- 做法：比对 policy_track_version、cameras、action_lower/upper、max_chunk_actions、action_dt_s、两个 schema、inference_timeout_s、episode_wall_timeout_s、infrastructure_retries、policy_seed_mode、scene_manifest_identity 和 instruction。如果只有 version 或 runtime 字段变了，不需要改服务；只有 spec 变了，才需要换 track、升 plugin_version、重新检查。下载的 track 不要提交到公共仓库。

**P1-3　多任务服务：Task1–3 track、新适配器、逐变体验证（负责：你下载 track，Claude 写代码）**
- 依据：`text/getting-started.md:20,24`；`text/qualification.md:5,39`；`text/task-prompts.md:39-43`；`text/websocket.md:36-38`；`SKILL.md:98-110`。
- 现状：`tower_current_adapter.py:75` 和 `pi05_v3_candidate.py:34` 都断言 track id 为 Task3-2；`:91-92` 会以 invalid_task_variant 拒绝其他变体；`multitask_20261015/` 里只有数据和训练代码，没有服务代码，也没有接口合同。
- 做法：
  - 你下载 “Task1–3 · six tasks” @10 Hz 的 track.json。
  - Claude 写新适配器：新的 plugin 名和版本、新的 policy_id；artifact_identity 计入 prompt 映射表和归一化文件；未知 task_variant 一律明确拒绝并记录。
  - 本地验证覆盖：6 个变体各做 reset/infer、二次 reset、8 个以上并发连接互相隔离、不同 instruction 确实到达模型。
  - 新路由单独注册，单独跑 Check。

**P1-4　网关和模型服务的日志补齐（负责：Claude 准备，你批准后在空闲时重启）**
- 依据：`text/qualification.md:26-30,43-46`；`text/websocket.md:5-12`。
- 现状（服务器）：
  - `gateway.py:41,45` 只打印事件、模型名和字节数，没有时间戳、关闭码和原因，也没有记录 X-Tower-* 头。
  - `gateway.py:35` 会把上游非白名单的关闭码（包括 1006）一律改写成 1011 再转发。
  - `gateway.py:20` 返回 503 Busy 时不记日志。
  - 后端拒绝连接时，网关先接受 WebSocket 再以 1011 关闭（`:38-42`），官方看到的只是断线，看不出端点不可用。
  - `serve_v2.py:95` 和 `serve_v3.py:112` 只在正常结束时写 closed 行；`pi05-a15k.log` 中的报错也没有时间戳。
- 做法：每个连接记录 UTC 时间、连接 id、路由、三个 X-Tower 头、两个方向的原始关闭码和原因、连接时长、503 拒绝。
  - 关闭码的改写本身要保留。1005、1006、1015 是保留码，不能写进 close 帧（RFC 6455 §7.4.1），websockets 也会拒绝发送，所以 `:35` 把它们换成 1011 是必要的。要补的是把**原始**关闭码和原因记进日志。另外，白名单可以补上 1002、1003、1007、1010、1014 这几个合法码。
  - 后端端口不可达时，在握手阶段直接返回 503。
  - 模型服务也要在异常关闭时写一条带关闭码的 closed 行。
  - 这一项会改动公网服务，**必须排在 A 补跑之后**，并在官网确认没有排队和运行中的条目时进行。

**P1-5　修正“服务、网关、隧道都正常”的结论（负责：Claude）**
- 见 §4-3。“worker 一侧先断”这半句有证据，要改的是“隧道正常”那半句。等官方失败详情（P0-2）回来后重新下结论，并修正 `SOLUTION_OVERVIEW_20261014.md:127`。`:17` 只写了“客户端一侧中断”，可以保留。

**P1-6　带宽：评测、补跑、检查期间避开大流量下载（负责：你决定，Claude 监控）**
- 依据：`text/websocket.md:14`（10 s 内必须发出 metadata）；`text/qualification.md:18-20`；`text/actions.md:37`。说明：文档没有带宽或 RTT 方面的要求，今天的数值也都在硬性上限之内。这一项是在断线原因未明时的保守做法：入站带宽被占时 RTT 明显上升，而 A 的中途断线和网络状况有没有关系，现在还不知道。
- 现状：
  - tower-mt-download 开了 4 个 worker，每个文件 5.7–6.8 MB/s。
  - 今天的探测（`public_probe_v3_g42h_20261015.json`）metadata 为 3428 ms，RTT 为 5249–5372 ms。10-14 的探测（`public_probe_v2.json` 等）metadata 为 0.88–2.19 s，RTT 为 1.07–2.29 s。
  - 每次推理请求入站约 3.69 MB，一条完整 episode 约 487 MB、132 次请求。A 补跑 6 条约需 2.9 GB 入站。
- 做法：A 补跑和 g42h 检查、评测都排在下载结束之后（按目前速度粗估在 10-15 05:00–06:00 UTC 前后），或者由你批准暂停下载。每次提交前，Claude 跑一次 probe，metadata 低于约 2 s、RTT 低于约 3 s 才提交。

**P1-7　Task1–3 时间预算与 done-hold 规则（负责：Claude）**
- 依据：`text/qualification.md:20`；`text/task-prompts.md:43`。
- 现状：服务器上只读统计的 HDF5 示范时长如下。
  - Task1-2：115–119 s
  - Task1-3：177–181 s（目前 47 条），约占 210 s 预算的 85%
  - Task2-2：60 s；Task2-3：94 s（各 1 条）
  - Task3-2：58–61 s
  - Task3-3：85–87 s

  done-hold 写死为“后爪松手 2 次 + 之后 100 步内后爪没有新的开合事件，就保持”（`pi05_v3_candidate.py:40-45,63-65`；计数见 `pi05_v3_phase.py:54-81`）。这个规则只在 Task3-2 示范上标定过。用到 Task3-3（3 块）或 Task1-2/1-3（HDF5 文本为搬 4/6 块）时，只要第二次松手后后爪停顿超过 10 s，就会提前冻结，导致失败。是否一定会冻结，取决于后续抓取的节奏，不是必然。目前 `pi05_v3_candidate.py:34` 断言 track 为 Task3-2，不改代码不会误用。
- 做法：多任务适配器不要直接复用 done-hold。要用的话，按变体设置松手次数和步数，或者在非 Task3-2 变体上关闭。多任务本地评测按任务报告完成用时和超时比例。

**P1-8　记录 ACT 的官方结果，用来校准本地评测（负责：你）**
- 依据：`text/walkthrough.md:50`；`text/results.md:5,29,33-39`。
- 现状：ACT 是我们唯一一个已经 evaluated 的结果，但逐 episode 计数还没记下来。`SOLUTION_OVERVIEW_20261014.md:134` 等的是 **A** 的逐 episode G/P/TSR（用来判断官方容差），不是 ACT 的；A 的评测还没定稿，结果页能不能显示这些数，要你看过才知道。
- 做法：打开 ACT 的 View result，记下逐 episode 计数、release 身份和校验和，保存几条录像。同时看一下 A 已接受的 4 条能不能看到计数。对照录像时注意：静态相机在播放器里是转正后的画面，不是模型输入的方向（`text/results.md:37`）。

### P2

- **P2-1　多任务图像朝向要逐任务核实（Claude）。** 文档只保证 Task4/5 与数据集 JPEG 一致（`text/observations.md:50`）。`PROJECT_LOG.md:149` 只抽查了 Task3-2。多任务上线前，每个新任务取一帧官方输入与数据集同一相机的帧对比，可以和第一次小规模评测一起做。
- **P2-2　下载 walkthrough 视频和中英字幕（你同意后再做）。** 来源为 `challenge.tower-benchmark.com/docs/assets/walkthrough/`。MANIFEST.json 中只有 13 个页面、2 个 zip、索引和 sitemap。字幕里可能能看到任务选择器的选项，有助于回答 P0-5。
- **P2-3　修正本地 text 副本的截断（Claude，需你同意）。** 见 §4-10。
- **P2-4　在 PROJECT_LOG 补记（Claude）：** Task3-2 训练所用的 revision `cefb1139` 与官方固定的 `5ad6adc9` 在 Task1–3 范围内逐字节相同；openpi 环境保留了 numpy 1.26.4 和 msgpack 1.1.0，与 kit 锁定的版本不同，但 codec 已在官方检查和评测中跑通。
- **P2-5　30 Hz 赛道（你）。** 它单独排名（`text/results.md:31`），但需要 30 Hz 标签、重新训练和独立端点；每条 episode 约 394 次请求，按 6.5 s/次约 43 分钟。暂缓，等 P0-5 有结论后再评估。

---

## 4. 已经做了但不合适 / 不符合文档

**4-1　Y30000 在排队期间被停服、删权重 → 两次 0/10，且无法补跑（P0）**
- 依据：`text/getting-started.md:81`、`text/walkthrough.md:24`（排队期间也要保持运行）；`text/qualification.md:12-13,34-35`；`text/getting-started.md:91-95`。
- 证据：
  - `pi05-y30k.jsonl` 连接 7（05:56:33–05:56:43）的形态是 2 次 reset、2 次推理、仿真 0.0，与官方资格检查一致。
  - `PROJECT_LOG.md:493`：07:08 以“05:56 后无流量”为由停服，删除了 checkpoint。
  - `PROJECT_LOG.md:525`：Y 于 15:06 开跑，随即失败。
  - 服务器 gateway.log 中 pi05-y30k 有 9 条 ConnectionRefusedError，均为 0 字节关闭。
  - `enable_public_route_v3.py:34,48-49` 已删除 Y/Z 路由，之后再来的连接只会得到 404，而且网关不记录。
- 影响：Y 的身份已被资格检查固定，权重删了就永远无法 Retry。失败的评测拿不到最终结果（`text/results.md:29`），损失是队列名额和时间。
- 处理：见 P0-3。

**4-2　上线脚本的保护条件只看当前连接数，不看排队情况（核实后由 P0 降为 P1）**
- 依据：`text/getting-started.md:81`；`text/qualification.md:7-10`。
- 证据：`enable_public_route_v3.py:52-54` 和 `enable_public_routes.py:53-54` 只用 `ss` 统计 9107 端口上已建立的连接，为 0 就重启网关。所有路由共用一个网关进程，网关最近一次启动是 10-15 02:47 UTC。Y 的情况已经证明，排队中的评测不会产生任何连接。
- 影响要分开看：
  - 单纯重启网关，只有约 3 s 不可用，URL 也不变。排队中的评测只要在网关恢复之后才开始，就不受影响；只有恰好在这几秒内开始的检查或 episode 会失败。
  - 真正危险的是脚本顺带删路由（`enable_public_route_v3.py:34,48-49` 删了 Y/Z），以及停后端。这和 4-1 是同一类问题，已由 P0-3 的规则覆盖。
- 处理：脚本加一步显式确认“你已在官网确认所有经过此网关的端点都没有 queued/checking/running 条目，也没有待 Retry 的评测”，否则不执行。删路由的操作尤其要这样确认。

**4-3　“每次都是客户端一侧先断，我方服务、网关、隧道都正常”：前半句有证据，后半句证据不足（P1）**
- 依据：`text/qualification.md:29-30`（单凭断线无法判断是谁关的）、`:43-46`。
- 证据：
  - `SOLUTION_OVERVIEW_20261014.md:127` 写了整句；`:17` 只写了“被客户端一侧中断”。
  - 前半句有证据。`pi05-a15k.log` 中有 7 处 `received 1011 … then sent 1011`，说明是网关先向模型服务发了 1011。按服务器 `gateway.py:25-35` 的转发逻辑，网关只会在面向 worker 的那一侧连接结束之后，才用 1011 关后端；模型服务出错时则会是“sent 在前”。所以“面向 worker 的一侧先断”是成立的。
  - 但面向 worker 的一侧包括 worker、Cloudflare edge、cloudflared 和网关的入站端。原始关闭码没有记录：`gateway.py:35` 把 1006 等码换成了 1011，`:41,45` 也不记关闭码和时间戳。因此“隧道正常”无法证明。
  - 隧道只有 1 条 edge 连接（日志中只有 connIndex=0，节点在 lax/sjc）。10-14 的 edge 断线时刻为 04:56:36、05:00:15、05:01:58、05:31:12、09:30:51、13:32:10，10-15 又有一次 01:45:44，每次 5–22 s 后重新注册。这些时刻**与 5 次中断都不重合**，但 04:56–05:31 之间集中出现了 4 次。
  - -8、-9 的最后一次回复在同一秒（05:08:40），-10 在 05:08:17。三条几乎同时断开，之后 45 分钟 A 没有任何新连接（-11 于 05:52:59 才开始）。这更像是上游的共同事件，可能在 Cloudflare 一侧，也可能在官方 worker 一侧，而不是我方 handler。
  - 5 条中断连接的最后一条记录都是我方已经发出的 result，没有 closed 记录（n_infer == n_result），我方推理约 0.08 s。
- 结论：模型服务没有主动断开，断点在 worker ↔ Cloudflare ↔ cloudflared ↔ 网关 这一段，具体是哪一环还不能确定。
- 处理：P0-2（官方日志）、P1-4（日志补丁）。总览 `:127` 改为“面向 worker 的一侧先断；隧道与官方侧哪一环断开未定”。

**4-4　多任务计划用 task_variant 映射到 HDF5 文本，没有使用 observation.instruction（P0，训练前必须定）**
- 依据：`text/task-prompts.md:5`（instruction 传给模型的文本输入；需要时用 task_variant 选择任务专用的适配器）、`:39`（每次请求都读取）、`:41`（具体文字以所选 release 为准）；`text/index.md:35`；`SKILL.md:34,106`（验收要求不同 instruction 确实到达模型）。资格检查不会、也无法检查这一点，所以这是偏离文档约定，不是接口不合规。
- 证据：
  - `multitask_20261015/CONTRACT.md:18-19` 规定服务时把 task_variant 映射到 HDF5 instruction。
  - `train_mt.py:749` 断言 6 个 prompt 互不相同，`:753` 断言 Task3-2 prompt 等于训练原文。原文写成 `:498/:502`，行号有误：`:498` 是分词那一行。
  - HDF5 文本与官方指令不同。已核实 3 个任务：Task3-2 为 “Transfer 2 aligned single blocks onto the destination foundation, …”；Task1-2、Task1-3 分别为 “Transfer 4 / 6 upper side blocks from the source tower onto the destination foundation.”（服务器 `comparison_mt/prepared/*/audit.json`）。其余 3 个任务还没准备好，暂未核对。
  - 官方指令在 2 层和 3 层变体之间完全一样（`text/task-prompts.md:24-37`）。
- 权衡：
  - 好处：训练和服务用同一段文字，分布一致，文本还写明了块数，能区分 2 层和 3 层。
  - 坏处：偏离文档反复强调的约定；以后 release 改了文字，我们也不会跟着变。组委会会在发布前审核结果（`text/walkthrough.md:54`、`text/results.md:45`），但文档没有说审核会看适配器代码，所以“审核时会被发现”只是一种可能。
  - 反过来，如果只用官方文本，2/3 层变体在文本上无法区分，`train_mt.py:749` 会直接失败。
- 推荐方案：服务时 prompt = `observation["instruction"]` 原文 + 由 task_variant 选出的变体后缀（例如 HDF5 文本中的块数说明），训练时用官方文本按同样规则拼接。这样官方指令原样到达模型，task_variant 只用于选择适配，符合 `text/task-prompts.md:5`。
- 备选方案：训练时每个样本随机用官方文本或 HDF5 文本。
- 两种方案都需要：重新确认 token 数小于 128；修改 `train_mt.py:749,753`（Task3-2 会失去与 recipe A 的逐位一致）。服务端还要每次核对 instruction 是否等于 track 中该变体的原文，不一致就告警，未知变体直接拒绝，并在 config_metadata 中写明映射。必须在下载完成、训练启动之前定下来；拿不准的地方可以问组委会（§8）。

**4-5　已部署的 π0.5 模型训练用 HDF5 prompt、服务时喂官方 instruction，A15000/G42 上的影响没有验证过（P1，接口合规但不合适）**
- 依据：`text/task-prompts.md:5,30-31,39`；`SKILL.md:9,29-34`（保持模型原有的预处理和推理行为）。
- 证据：
  - 训练端：`comparison_pi05.py:25,50,113`、`comparison_pi05_v2.py:79`、`comparison_pi05_v3.py:113` 都用 HDF5 原文；服务器上各个 run 的 config.json 也一样。
  - 服务端：`tower_current_adapter.py:122` 和 `pi05_v3_candidate.py:93,96` 传入的是 `obs['instruction']`。a15k 的 obslog 中 867 条请求全部是官方文本。g42h 的 2021 条也都是官方文本，但都来自本地自检、复刻环境和我方探测，**g42h 还没有官方流量**。
  - 1750 步的旧模型做过三种对照，结论都是影响很小：
    - 开环配对：关节 RMSE +1.33%，normalized MSE +3.6%（`closed_loop_20261012/results/pi05/prompt_bounds_diagnostic.json:6-44`）。
    - 单场景闭环：只换 prompt，结果没有变化（`PROJECT_LOG.md:315`）。
    - 边界反事实：换成训练 prompt，结果没有变化（`PROJECT_LOG.md:336`，`chunk_inputs_20261013/REPORT.md:31-34,85`）。
  - A15000 和 G42 训练更久，且只见过一种文本，从来没有做过配对对照。“影响可能更大”只是推测；按 1750 的结果，更可能是小影响。
  - 本地闭环也用官方文本：MuJoCo 冻结/校准环境见 `closed_loop_v3.py:66`，Isaac 复刻环境见 `isaac_sim_20261014/replica/closed_loop.py:74`。所以本地结果和官方结果是可比的。ACT 不用语言，不受影响。
- 处理：
  1. Claude 对 A15000 和 G42 做开环配对对照，只需 GPU 几分钟。
  2. 在校准环境（第二评测环境，只读、不调参）中，对 G42h 做官方文本与训练文本的配对闭环，种子 0 和 42–46，结果单独标注。
  3. 如果差距明显，合规的修法是用官方文本或混合文本续训，而不是在服务端偷换文本。

**4-6　旧路由 act、pi05 的并发上限仍是 4（P2）**
- 依据：`text/qualification.md:12-16`（最多 8 个 worker，检查还会多一个会话）。
- 证据：服务器 `gateway.py:20` 默认 `max_connections=4`。act 和 pi05 两条路由没有单独设置，这一点是从代码推断的：`enable_public_routes.py:5,44,51` 只给新路由写 12。本次核实没有打开 private/routes.json。另外，`:20` 的计数检查和 `:23` 的自增之间存在竞争，竞争的结果是放进去的连接偏多，不会误拒。参考：A 的官方评测最多只有 4 条连接同时在跑（06:34–06:42 UTC 的 -13 到 -16）。
- 影响：如果再对这两个端点排队评测，第 5 个并发会话会被 503 拒绝。
- 处理：不再使用就注销；要保留的话，下次允许重启网关时改为 12 或以上。

**4-7　A 端点沿用了冻结适配器的 plugin 名和版本（核实后不算问题，降为备注）**
- 依据：`text/websocket.md:38`，原话是“适配器有改动时更新 plugin_version”。
- 证据：
  - `serve_v2.py` 沿用 `tower_current_adapter.py:22-23` 的 `task32-offline-candidates` / `1`，与 10-12 的冻结端点相同。
  - 适配器代码本身没有改：请求处理、观测校验、图像缩放、种子映射、动作裁剪都是 `tower_current_adapter.py` 原样复用（`serve_v2.py:4-6,111-114`）。
  - 预测器换成了 V2Predictor，但 `serve_v2.py:109` 断言 state_mode 为 `recorded`，也就是和冻结模型相同的输入处理。换的是 checkpoint，由 artifact_identity 区分。
  - v3 改动了输入处理（加入相位计数器），已经改名为 `task32-pi05-v3-events` 并升级版本（`serve_v3.py:37,56,131`），做法正确。
- 处理：不需要动。A 正在等补跑，**也不能改**。以后的新端点继续用各自的插件名和版本。

**4-8　本地和复刻环境的 ODR 口径与官方不一致；总览中的排名说法没有文档出处（P2）**
- 依据：`text/results.md:22-27,31`。
- 证据：
  - `SOLUTION_OVERVIEW_20261014.md:42` 把 ODR 写成“非目标木块被扰动超过 10 mm 的比例”，而官方定义是“扰动次数 / 计数步”，每条 episode 计 G+P+1−task_success 步。
  - `:40` 写 TSR 是“唯一的排名依据”。来源是 10-14 的页面观察：`ADVICE_AND_METRICS_20261014.md:94` 记的是榜单页，`PROJECT_LOG.md` 10-14 那一节第 3 条记为 06:35 UTC 复核 Results 页所得。10-15 抓取的 `text/results.md` 中没有这句话，可能页面已经改版，也可能这句话本来就来自榜单页。
  - `isaac_sim_20261014/replica/episode_metrics.py:27,37` 统计的“非目标块”只有冻结的 0–5 号底座块，而官方明确排除固定底座。该文件 `:37` 的注释自己也承认，这个扰动指标在结构上受限。
  - `analysis_20261014/step2_cpu.py:156` 没有计算扰动。
- 处理：按官方公式实现 ODR，只统计当前操作中非目标的可动木块，每个操作内每块最多计一次。总览改正 ODR 定义，并注明排名规则来自榜单页面。

**4-9　仓库中有过期的协议说明（P2）**
- 证据：
  - `PROJECT_LOG.md:20` 写着“单次超时 60 秒”，track 实际是 180。
  - `DEPLOYMENT_NOTES_zh.txt:3-4,21-24` 写的是旧模板：18 维 obs.state、API key、check_policy.py、hold-policy-v0。
  - `docs/protocol.md:1,16,32,87` 写的是 tower-openpi-v1、Api-Key 头和 60 s 超时。
  - `docs/public_endpoint.md:37-75,110-144` 写的是邮件提交和 API key。原文写成 `:86-102`，那一段其实是 cloudflared 的安装步骤。
- 依据：`text/getting-started.md:75,85`；`text/qualification.md:18`。
- 处理：在这些文件顶部标注“已过时，以 official_docs_20261015 为准”。PROJECT_LOG 只追加更正，不改历史记录。需要你同意。

**4-10　本地保存的文档文本副本有 3 页截断（P2）**
- 证据：`official_docs_20261015/fetch_docs.mjs:15` 先把 `<pre>` 中的 `&lt;` 解码，`:19` 再删除 `<[^>]+>`，于是 `<f4"…>` 这一段被当作标签删掉。受影响的是 `text/actions.md:31`（缺少 `astype("<f4")` 和 `dt_s` 两行）、`text/encoding.md:13`（缺少 dtype 列表）、`text/python-example.md:203`（参考代码在 `dtype="` 处断掉）。
- 影响：只看 text 副本的人会漏掉“动作必须是 `<f4`”、“允许哪些 wire dtype”和 dt_s 字段。`html/` 副本完整。
- 处理：修正提取脚本，先删标签、最后解码，或者对 pre 块做保护；然后重新生成 text/*.md 并更新 MANIFEST.json。

---

## 5. 建议做

- **改用自有域名的托管 Cloudflare Tunnel（P1，你决定，放在 A 补跑之后）。**
  - 依据：`text/getting-started.md:83,87`。
  - 现状：一条 Quick Tunnel 承载 act、pi05、pi05-a15k、pi05-g42h 全部端点，是单点；systemd 设为 Restart=on-failure，崩溃自动重启后会换成新的随机域名，所有已登记的 URL 同时失效，而且不会有任何告警。
  - 好处：托管隧道域名稳定，默认有多条 HA 连接。Task1–3 一次评测 60 条 episode，按每条约 15 分钟算，暴露在这条链路上的时间约为现在的 6 倍。
  - 迁移顺序：新端点重新注册并跑 Check；旧 Quick Tunnel 要保留到依赖它的评测和可能的 Retry 全部结束。
  - 也可以考虑把策略服务放到到 Cloudflare 链路更好的机器上。
- **提交前自检清单（Claude）。** 检查以下各项：
  - 隧道 NRestarts 和 URL 是否变化。
  - 读取指标端口 127.0.0.1:19107 上的 `cloudflared_tunnel_ha_connections`，以及 edge 断线次数。
  - public probe：metadata 低于约 2 s，RTT 低于约 3 s。
  - 目标路由的 max_connections 至少为 12。
  - 后端服务是持久单元，且 active。
  - 官网上没有冲突的排队条目。
- **新适配器捕获所有推理异常（P2，Claude）。** 目前 `tower_current_adapter.py:201` 只捕获 PolicyError、ValueError、KeyError、TypeError、OverflowError。JAX 运行时错误、AssertionError（如 `pi05_v3_policy.py:22`）会让 websockets 以 1011 断开，这一点和参考实现相同（`starter_kits/example/server.py:117-128`），但出错时官方只能看到断线。多任务版本应先回复 `type=error`（例如 `model_error`），写一条服务端日志，再以 1008 关闭。冻结的旧适配器不改。
- **多任务适配器核对请求头（P2，Claude）。** 断言 X-Tower-Task-Variant 等于 `observation.task_variant` 并记录日志（`text/websocket.md:5-12`），但不要因为 Evaluation-Version 变化而拒绝连接。
- **训练增强覆盖光照场景（P1，你+Claude）。**
  - 依据：`text/task-prompts.md:45-80`。
  - 现状：openpi 原生增强只对非腕部相机做裁剪和 ±5° 旋转，ColorJitter 为 brightness .3、contrast .4、saturation .5，没有 hue（服务器 `openpi/src/openpi/models/model.py:173-181`），覆盖不到 0.25–2.0× 的亮度和 3000–8500 K 的色温。
  - 示范的初始布局只在约 6 mm 范围内变化（`PROJECT_LOG.md:447`），而官方平移可达 15 mm/10°。平移、错位、光照、组合 4 种场景占 TSR 的 40%。
  - 做法：多任务训练前加入亮度和色温/白平衡增强，代价很小。布局泛化先在校准环境里评测，不用来调参；等官方逐场景结果出来，再决定要不要补数据。
- **监控 history_anomalies（P2，Claude）。** G 模型依赖 step_index 差值（`pi05_v3_phase.py:151-178`），建议在 obslog 和网关中保留这项计数。
- **在 manifest 中写明 identity_algorithm（P2，可选）。** v2/v3 的 manifest 也像冻结版那样写入这个字段，组委会问起时便于解释“文件清单摘要”是怎么算的。
- **G42h 只换 prompt 的闭环对照（可选，你决定）。** 见 §4-5。

---

## 6. 已经符合文档的

| 项目 | 文档依据 | 我方证据 |
|---|---|---|
| metadata 字段齐全，连接后立即发送，ready 之前已完成预热 | `text/websocket.md:14-38`；`text/qualification.md:18` | `tower_current_adapter.py:142-151,158,227`；`serve_v2.py:115-121`、`serve_v3.py:133-140` 用全零图像预热；公网 metadata_ms 为 884–3428（低于 10 s，但余量在缩小，见 P1-6） |
| policy_id 和 artifact_identity 格式正确；身份在启动时固定并校验 | `text/websocket.md:36`；`SKILL.md:80-83` | `serve_v2.py:30-47`、`serve_v3.py:40-62` 对推理用到的文件清单求 sha256，首次写入，之后每次启动都断言不变；`tower_current_adapter.py:217-222` 做了正则校验；四个在线 policy_id 都合规；每个模型一条新路由、一个新 policy_id，从不复用。注意：这是清单摘要，不是单个 checkpoint 文件的摘要（见 §8） |
| plugin/plugin_version 在 metadata 和 infer_result 中一致；v3 改了输入处理后已改名并升版本 | `text/websocket.md:38`；`contract.md:121` | `tower_current_adapter.py:145,194`；`serve_v3.py:37,56,131`（例外见 §4-7） |
| 五个身份字段原样回显；请求校验比参考实现更严格 | `text/observations.md:5`；`starter_kits/example/server.py:51-116` | `tower_current_adapter.py:162-200`（unpack 放在 try 内，身份字段要求是不超过 256 字符的非空字符串）；`check_tower_current.py:135-188` 的 25 个负面用例都返回 error 并以 1008 关闭；官方 A 评测的请求没有出现 error |
| reset/reset_ack、种子流、sample_index 每次加 1、64 位映射有记录、fixed 模式 | `text/reset-seeds.md:5-25`；`SKILL.md:90-96` | `tower_current_adapter.py:123-124,176-198`；π0.5 声明 sample_seed，ACT 声明 deterministic；`check_tower_current.py:221-233` 验证重复种子结果逐位相同；官方 obslog 中 reset seed 全为 0，与 `policy_seed_mode=fixed` 一致 |
| 每个连接状态独立，reset 时先清空再发 ack，同一连接可多次 reset，评测进行中也能做检查 | `text/websocket.md:15`；`text/reset-seeds.md:21`；`text/qualification.md:7-16`；`SKILL.md:85-88` | `tower_current_adapter.py:159-161`；`pi05_v3_candidate.py:47-61`（每个连接复制一份状态，共享权重）；`serve_v3.py:99-102,146-148`（先调 on_reset，再发 ack）；`episode_check_g42h.json` passed；05:56 时 Y 的资格检查与 A 的 -11 号 episode 同时进行，互不影响 |
| step_index 的用法与文档语义一致 | `text/observations.md:43` | `pi05_v3_phase.py:151-178`；官方 a15k 请求的 step_index 每次正好加 16，最后一次为 2096 / 209.6 s |
| 动作格式：`<f4` [16,16]、绝对关节角 + 夹爪全宽（米）、dt_s 取自 track、只按官方边界裁剪并上报 | `text/actions.md:5-14,35`；`contract.md:89-121`；`SKILL.md:71-74` | `tower_current_adapter.py:113,130-137,196`；实测只有后臂夹爪在 0.1 m 上限处被裁，最大 0.74 mm（π0.5）和 1.3 mm（ACT），属于物理上限，不是映射错误 |
| 观测解析：按相机名取图，严格校验形状和 dtype，臂序 left/back，Task3-2 预处理与训练逐位一致 | `text/observations.md:7-48`；`SKILL.md:29-41` | `tower_current_adapter.py:24,88-121`；`check_tower_current.py:51-52,67-75`（state 与 HDF5 逐位相等，升降机构位置全为 0，有数据支撑补 0）；`PROJECT_LOG.md:231` |
| 编码和传输：官方 codec、关闭压缩、64 MiB、ping_timeout=None（服务和网关两侧都是） | `text/encoding.md:5,13`；`text/qualification.md:48-52` | `tower_current_adapter.py:19,229-230`；`serve_v2.py:131`；`serve_v3.py:150`；服务器 `gateway.py:38,47`；websockets 15.0.1 与 kit 相同 |
| 不因评测版本号变化而拒绝连接；网关转发 X-Tower-* 头；单任务端点拒绝其他变体 | `text/websocket.md:5-12` | 服务器 `gateway.py:12-20,37`；`tower_current_adapter.py:91-92` |
| 公网 wss/443、URL 带路径、不需要浏览器登录 | `text/getting-started.md:30,71,85` | 网关按 `/policy/<路由>/<密钥>` 路由，使用常数时间比较；probe 中 `invalid_path_rejected=true` |
| 能正确应对资格检查（两次 reset、全零图像） | `text/qualification.md:5,22` | A 的 obslog #7（03:38，seed 0）和 Y 的 #7（05:56）都正常完成。A 的 #5（03:19）是我方自己的探测（session 以 `extern` 开头，seed 42），不是官方检查 |
| 只提供 10 Hz，dt 取自 track；推理和墙钟时间都远低于上限 | `text/getting-started.md:22`；`text/actions.md:35-37`；`text/qualification.md:18-20` | infer 最大 99.5 ms（a15k）和 115 ms（g42h），上限 180 s；完整 episode 墙钟 919–972 s，上限 7200 s；用 30 Hz track 启动会直接失败。**提交时只能选 Task3-2 / 10 Hz（你）** |
| 每次请求都读 observation.instruction，校验非空，metadata 不覆盖 prompt | `text/task-prompts.md:39`；`text/python-example.md:17,25` | `tower_current_adapter.py:93-94,119,122`；`pi05_v3_candidate.py:93,96`（训练文本不一致的问题见 §4-5） |
| Task3-2 的变体 ID 和指令与文档逐字相同 | `text/task-prompts.md:30-31,41` | `task3-2_track_10hz.json:11-13`；官方 obslog 中 `task_variant=task3-2_vertical_stacking_2` |
| episode 数、仿真上限、超时、release 类型 | `text/task-prompts.md:43`；`text/qualification.md:18-20` | track 中 episodes=10、180/7200/210 s、tower-robustness-v1、`policy_seed_mode=fixed` |
| 数据集使用固定的 revision | `text/getting-started.md:26` | `multitask_20261015/download_tasks.py:28`、`prepare_mt.py:66-67` 固定为 `5ad6adc9`；Task3-2 用的 `cefb1139` 在 Task1–3 范围内逐字节相同（`download_tasks.py:94` 有断言） |
| Python 版本与通信依赖 | `text/getting-started.md:9`；`SKILL.md:21-23` | openpi venv 为 Python 3.11.13；官方 kit 代码与 `closed_loop_20261012/official/` 逐字节相同（diff rc=0）。kit 无需改代码 |

---

## 7. 对照官网截图中的失败：文档能解释什么，我们怎么处理

| 官网条目 | 文档能解释的部分 | 我方证据 | 文档解释不了 / 仍需确认 | 处理 |
|---|---|---|---|---|
| **task32-pi05-Y30000-v1，两次都失败，0/10** | **能完整解释。** 每队同一时间只跑一个评测，其余排队（`text/qualification.md:12-13`）；排队期间服务和隧道必须一直在线（`text/getting-started.md:81`）；补跑要求恢复原端点并沿用原身份（`text/qualification.md:32-35`） | 资格检查于 05:56 通过；07:08 停服并删除权重（`PROJECT_LOG.md:493`）；15:06 开跑，网关记录 9 次 ConnectionRefused，均为 0 字节 | 为什么提交了两次？A 的最后一条连接在 07:05，Y 为什么到 15:06 才开始，A 这 8 小时处于什么状态？ | Y 无法补救。确立“先查官网再停服”的规则（P0-3）。按 10-15 截图，Y/Z 已经没有排队条目，注销是可选的整理。g42h 排队前建议先加固（P0-4，已降为 P1） |
| **task32-pi05-A15000-v1，失败，4/10 accepted，6 条未完成** | **部分能解释。** endpoint_disconnected 的定义（`:43-46`）；单凭断线无法判断是谁关的（`:29-30`）；track 中 `infrastructure_retries=0`，按字段名推断不会自动重试，文档没有解释这个字段；可以用 Retry 补跑，已接受的分数保留（`:32-37`）；所有 episode 都被接受后才定稿（`text/results.md:29`） | 共 11 次尝试：6 条跑满 210 s 且正常关闭，5 条中途断开。断开前我方最后一次回复的时刻：-8/-9/-10 在 05:08，-17 在 06:51，-18 在 07:05；最后一条记录都是我方已发出的回复。-8/-9/-10 几乎同时断开，之后 45 分钟没有新连接。模型服务日志显示是网关先发了 1011，即面向 worker 的一侧先断。隧道只有 1 条 edge 连接，04:56–05:31 断线 4 次，但与中断时刻不重合。原始关闭码没有记录 | 我方日志有 6 条跑满，官网只接受 4 条，原因不明；11 次尝试对应 10 个 episode，说明至少有一个场景被跑了两次，或者有跑满的 episode 在评分或录制阶段没被接受。断线发生在 Cloudflare 一侧、cloudflared 还是官方 worker，也不清楚 | P0-1 补跑（建议先避开大流量下载、做探测，期间冻结一切）；P0-2 拿官方日志逐条对齐；P1-4 补日志；后续换托管隧道 |
| **task32-act-s43-v1，evaluated 10/10，awaiting_review** | **能完整解释。** evaluated 表示结果已生成，awaiting review 表示待组委会审核；审核通过的是这个结果的校验和；结果有新版本要重新审核；公开挑战上的每次提交都是正式评测（`text/results.md:43-45`） | ACT 端点全程正常；ACT 路由的并发上限是 4，但 10 条都跑成了 | 当时的实际并发数（如果是 8 个 worker，上限 4 应该会触发 503，看官方日志可以确认）；审核通过后是否自动上榜，能否撤回 | 不需要操作；记录逐 episode 计数、release 身份和校验和，用于校准本地评测（P1-8）；如果不希望它被发布，问组委会 |

---

## 8. 不确定、需要问组委会或需要你在官网上看的地方

**需要你在官网上看：**
1. 排行榜目前按哪些选择排名（Task3-2 单任务、Task1–3、十任务全选），总榜怎么计算；任务选择器里有哪些选项（P0-5）。
2. A15000 每条失败或未接受 episode 的 View failure details（UTC 时间、失败阶段、仿真进度、推理次数、关闭事件），以及为什么 6 条跑满只接受了 4 条（P0-2）。
3. Retry failed episodes 按钮现在是否可用（worker 租约是否已释放，原 release 的兼容 worker 是否还在）。
4. Y、Z、旧 pi05 以及其他端点还有没有 queued 或 checking 的条目；每队最多 6 个的排队名额现在占用了几个（`text/qualification.md:12`）。
5. A 在 07:05 之后、Y 在 15:06 开始之前的状态记录；Y 为什么被提交了两次。
6. 当前 Task3-2 @10 Hz 和 Task1–3 @10 Hz 的 track.json（下载给 Claude 比对，P1-2、P1-3）。
7. ACT 结果页上的逐 episode 计数、release 身份和校验和（P1-8）。

**建议问组委会：**
1. 多任务适配器如果把 `task_variant` 映射为自己的训练文本，或者在官方 instruction 后面拼接变体后缀，审核时能否接受？`text/task-prompts.md:5` 允许“按 task_variant 选择任务专用适配器”，但 `:39` 要求把 instruction 映射为 prompt。
2. artifact_identity 用“推理所需文件清单的 sha256”（orbax 参数是一个目录），而不是单个 checkpoint 文件的摘要，是否可以接受？格式合规，A 也通过了检查，但 `text/getting-started.md:20` 的原话是“实际 checkpoint 的摘要”。
3. 跑满 210 s、我方正常关闭的 episode，为什么没有被接受？是否与录像上传或评分阶段有关？
4. Retry 按钮会保留多久？是否占用排队名额，是否需要重新审核？
5. ACT 结果审核通过后是否会自动发布，能否撤回或不发布？
6. Task1/2 的官方观测是否与数据集 JPEG 朝向一致？文档只对 Task4/5 作了保证（`text/observations.md:50`）。

**我们自己还不确定：**
1. A 的 5 次中途断开发生在哪一环：Cloudflare edge、cloudflared、网关，还是官方 worker？需要官方日志，加上网关补日志之后的数据（§4-3）。
2. 训练和服务的 prompt 不一致，对 A/G 模型闭环表现的实际影响有多大（§4-5）。
3. 当前官网 release 是否已经更新，进而影响 instruction、超时或场景清单（P1-2）。
4. 200 GiB 下载什么时候结束（粗估在 10-15 05:00–06:00 UTC 前后），A 补跑是等下载结束还是先暂停下载，由你决定。
5. walkthrough 字幕里有没有任务选择器或排行榜的细节；下载这些文件需要你同意（P2-2）。

---

## 9. 核实记录（对抗核实，2026-10-15 约 03:20 UTC）

核实范围是 §1 的最紧急 3 件事，以及 §3、§4、§7 的每一条。每条都对照了 `text/*.md`、入门套件（只读，未执行）和我方代码；服务器只做了只读检查：systemctl、ss、obslog 汇总、gateway.py、tunnel.log、模型服务日志。没有打开任何 private/ 目录或 *PRIVATE* 文件，也没有输出带秘密路径的 URL。

**改动的条目及原因**

- **§1 结论：** 原文说“Quick Tunnel 不稳定”是 A 失败的原因。但 edge 断线时刻和 5 次中断都不重合，原因其实未定，已改写。
- **§1 第 1 件、P0-1：**
  - 带宽门槛（metadata < 2 s、RTT < 3 s）注明为经验值，不是文档要求。文档的硬性上限是 10 s、180 s、7200 s，今天的数值都在范围内。
  - `infrastructure_retries=0` 意味着不会自动重试，注明是推断。
  - 补充了前提：路由状态是从脚本代码推断的，没有看 routes.json；网关 10-15 02:47 重启过一次。
  - 新增提醒：可选的 Check 只能在还有 Task3-2 单任务选择时做，否则 A 会以 invalid_task_variant 失败。
- **§1 第 2 件、P0-3、§7 Y 行：**
  - 按 10-15 官网截图，Y 的两条都已失败，Z 没有评测条目，“取消排队”已无对象，清理降为可选（P2）。
  - 规则补上了“也没有待 Retry 的评测要用到它”。
- **P0-4 降为 P1：** `getting-started.md:81` 只要求用 tmux 或进程守护，临时 systemd 单元已经满足。真正的风险是 g42h 设为 Restart=no、不随服务器重启恢复，以及和实验进程共用。GPU_LOCK 带来的延迟估计在亚秒级，原文“拖慢官方请求”的说法夸大了。另外，g42h 的 obslog 里还没有官方流量，原文说“实验和官方混在一起”不准确，已改为“以后会混在一起”。
- **P1-1：** 增加了任务选择器的前提，以及“每队同一时间只跑一个评测”的依据。
- **P1-4：** 原建议“不再把 1006 改写成 1011”不可行。1005、1006、1015 是保留码，不能写进 close 帧（RFC 6455 §7.4.1），websockets 也会拒绝发送。已改为：保留改写，把原始关闭码记进日志，白名单补上其他合法码。
- **P1-5、4-3：**
  - “客户端一侧先断”这半句其实有证据。`pi05-a15k.log` 中 7 处都是 `received 1011 … then sent 1011`，按 `gateway.py:25-35` 的逻辑，说明面向 worker 的一侧先结束。证据不足的只是“隧道都正常”。标题和处理已相应改写，`SOLUTION_OVERVIEW:17` 不需要改。
  - 补充了 -8/-9/-10 几乎同时断开、之后 45 分钟没有连接这一现象，以及 10-15 01:45:44 的一次 edge 断线。
  - 注明表中时刻是最后一次回复的时刻，实际断开时刻没有记录。
  - 重新注册的间隔改为 5–22 s，原文写“约 18 s”。
- **P1-6：** 注明文档没有带宽要求，这一项是断线原因未明时的保守做法。
- **P1-7：** “必然失败”改为“可能提前冻结”。done-hold 只计后爪，只要 100 步内后爪有新的开合事件就不会触发。`pi05_v3_candidate.py:34` 断言 track 为 Task3-2，不改代码不会被误用。补充了 Task1-2、Task1-3 的 HDF5 文本（搬 4/6 块）。
- **P1-8：** 引用有误。`SOLUTION_OVERVIEW:134` 等的是 A 的逐 episode 数据，不是 ACT 的。
- **4-2 由 P0 降为 P1：** 单纯重启网关只有约 3 s 窗口，URL 不变；真正危险的是删路由、停后端，这已由 P0-3 覆盖。
- **4-4：**
  - 行号更正：`train_mt.py:498/502` 改为 `:749,753`，§1 和 §4-4 中的三处都已改。
  - “task_variant **只**用于选择适配器”是对原文的过度解读，原文说的是“需要时可用来选择任务专用适配器”。
  - “审核时读到适配器会被发现”是推测，文档没说审核会看代码。
  - HDF5 文本与官方不同，实际核实了 3 个任务，另 3 个任务还没准备好。
  - 注明资格检查不检查这一点：这是偏离约定，不是接口不合规。
- **4-5：**
  - 标题从“从未验证”改为“在 A15000/G42 上没有验证”。1750 步模型做过开环、单场景闭环和边界反事实三种对照，结论都是影响很小（`PROJECT_LOG.md:315,336`，`chunk_inputs_20261013/REPORT.md`）。原文漏了后两项，“影响可能更大”只是推测。
  - g42h 的 2021 条不是官方流量。
  - “本地 Isaac 闭环”改为“MuJoCo `closed_loop_v3.py:66` + Isaac `replica/closed_loop.py:74`”。
- **4-6：** 注明 act、pi05 两条路由的上限 4 是从脚本推断的，没有打开 routes.json。竞争的结果是放进去的连接偏多，不会误拒。补充了一个参考：A 评测时最多 4 条并发。
- **4-7 降为备注（不算问题）：**
  - 文档要求的是“适配器改动时升版本”。A 的适配器代码原样复用，`serve_v2.py:109` 也断言了与冻结模型相同的 `recorded` 输入处理。换的只是 checkpoint，由 artifact_identity 区分。
  - v3 改了输入处理，也已经升了版本。
- **4-8：** TSR 排名一句，补上 PROJECT_LOG 中“来自 Results 页复核”的记录，说明现行文档里已经没有这句话。episode_metrics 的引用补为 `:27,37`。
- **4-9：** 引用更正。`docs/public_endpoint.md:86-102` 实际是 cloudflared 安装步骤，API key 和邮件提交的内容在 `:37-75,110-144`。
- **§7 A 行：** `infrastructure_retries` 一条注明为推断；补充了网关先发 1011、原始关闭码缺失，以及 -8/-9/-10 同时断开。
- **顺带修正 §6：** “A 的 obslog #5（03:19）”是我方的 extern 探测（seed 42），不是官方资格检查。官方检查是 #7（03:38，seed 0）。

**核实后成立、未改的条目**

- **P0-2：** 11 次尝试的推理次数和仿真时间与 obslog 逐条一致；墙钟 920–972 s，原文写 919–972 s，差别可以忽略。
- **P0-5、P0-6、P1-2、P1-3、P2-1 至 P2-5。**
- **4-1：** 9 次 ConnectionRefusedError、0 字节关闭；Y 的检查在 05:56:33–43。
- **4-10：** `fetch_docs.mjs:15,19` 的先解码后删标签，确实会截掉 `<f4` 之后的内容。
- **§7 ACT 行。**
- 服务器状态复核结果：
  - a15k 是临时单元，Restart=on-failure，从 10-14 02:53:56 UTC 起运行，NRestarts=0。
  - g42h 是临时单元，Restart=no。
  - 隧道从 10-12 18:04:34 UTC 起运行，NRestarts=0。
  - 网关 10-15 02:47:07 UTC 启动。
  - 9205 和 9209 都在监听。
  - 截至 03:18 UTC，g42h 还没有官方检查。
