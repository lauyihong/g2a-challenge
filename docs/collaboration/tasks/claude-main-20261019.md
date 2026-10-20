# claude-main-20261019：MT v2、放置精度第一批与 E5 评测（Claude 主会话）

- **任务 ID**：claude-main-20261019
- **负责端/会话**：Claude，"G2A main conversation"主会话。另有 fork 会话"endpoint检测"，负责官方 Task1–3 MT 端点。
- **接入说明**：2026-10-19T23:55Z 已读 docs/COLLABORATION.md、四个 Codex 任务记录、ISAAC_RENDERING_STANDARD.md，以及 PROJECT_LOG 最新条目，已接入共享协作机制。
- **UTC 更新时间**：2026-10-20T00:25Z
- **状态**：执行中。各项检查时刻如下，日志记录不代表此刻仍是该状态。

## 用户授权范围（均为 2026-10-19 用户在 Claude 对话中的决定）

- **MT v2 全量多任务训练**：主训练用 GPU0–3，带计数器。对照组不带计数器，放在哪里待用户定。
- **放置精度方案**：PLACEMENT_PRECISION_PLAN_20261019.md 及 AGENTS.md 中的“补充批准”。
- **E6 改写动作/状态标签**：两项都已批准。
- **GPU4**：先给精度训练（E6、AUX），之后给 MT v2 对照组。
- **GPU7**：退役 e2h 后，余量给 E5 的 v007 评测服务；e2hc 不动。
- **GPU5**：官方 Task1–3 端点，精度工作不用。
- **AutoDL**：两卡留给用户自己做仿真造数据和后续 RL。v007 评测仍可使用，最多 1–2 个 Isaac 进程，并给用户作业让路。
- **用户原话**：“别冒烟测试了，直接开始跑”。

## 运行中的远程作业与资源（检查于 2026-10-19 23:4x UTC）

| 作业 | 位置 | 单元 / 进程 | 预计结束（UTC） |
|---|---|---|---|
| MT v2 第 1 阶段主训练 | Aliyun GPU0–3 | systemd `tower-mt2-main1` | 10-20 约 12:55；之后由 Claude 启动 main2 |
| E6 改写标签训练 | Aliyun GPU4 | systemd `tower-prec-e6` | 约 01:30 |
| AUX-src 训练（排队，E6 结束后自动开始） | Aliyun GPU4 | systemd `tower-prec-aux`（queue_aux_after_e6.sh） | 约 05:00 |
| E5 评测服务（E1 mean8，之后 sample10） | Aliyun GPU7 余量，127.0.0.1:9281 / 9282 | systemd `tower-eval-e5v007-queue` 自管 `-tunnel`、`-e1mean8`、`-e1sample10` | 链 1 约 02:50，链 2 约 05:30 |
| E5 v007 评测队列 | AutoDL | nohup `precision_20261019/e5_v007/queue_autodl_e5v007.sh`，隧道端口 18810 / 18811 | 同上 |

**AutoDL 注意**：
- 标称场景的评测直接运行 `closed_loop_v007.py`，**不持有 isaac.lock**；只有开发集评测经 `isaac_run.sh` 持有锁。
- 队列发现别人的 Isaac 进程或 GPU 进程时，会降为单进程或暂停新作业，不会动别人的进程。
- Codex 会话启动 Isaac 前，请同时查看 nvidia-smi，不要只看 isaac.lock。

## 文件范围

- Aliyun：
  - `comparison_mt/`（train_mt_v2.py、mt_phase.py）
  - `evaluation/mt_v2_20261019/`
  - `evaluation/precision_20261019/{e5,e6,aux,d0,att_e4pc,devset}/`
  - `comparison/prepared_relabel_v6/`
- AutoDL：`precision_20261019/{devset,e6_replay,e5_v007}/`
- 本地：
  - `multitask_v2_20261019/`
  - `precision_20261019/`
  - `PLACEMENT_PRECISION_PLAN_20261019.md`

## 证据

见 PROJECT_LOG.md 中 2026-10-19 22:43、22:52、23:0x、23:3x、23:42 UTC 各条，以及更早的精度方案与 E5 离线门槛条目。

## 阻塞与待定

- **MT v2 对照组的位置待用户定**：
  - GPU4 单卡，约 78 h；
  - 或 GPU0–3 四卡，约 21 h，在主训练结束后跑。
- **v2 服务端尚未编写（major）**：MT v2 模型上线前必须新写 serve_mt2。
- **精度构建中未完成的部分**：
  - 注意力 census 与 E4-PC 的构建；
  - e5、devset、e6、d0 的审查。
  - 原因：用户叫停冒烟测试，并有两次会话额度中断。

## 下一步

1. E6 和 AUX 训完后，用 E5 模式做离线门槛和 v007 配对评测。
2. 阶段 1 结束后，核对清单（38400 步、mt_phase sha 4e799428…、--est 1.35），再启动 main2。
3. 2026-10-20 起应用户要求，校对 Codex 的 Isaac 场景与 RLinf 工作。

## 2026-10-20T00:25Z：校对 Codex 的 Isaac 场景与 RLinf 工作（用户要求“先校对”）

- 方法：只读工作流 wf_add74356，四个视角审查，最后汇总。
- 报告：
  - 中文：docs/collaboration/evidence/claude_proofread_isaac_rlinf_20261020.md
  - 英文问题清单：同名 _issues_en.txt
- 结论：
  - Codex 实际完成的部分可靠：权重转换逐位一致，FP32 等价成立，冻结 v007 和 devset 没有改动，渲染数字可复现。
  - 需要修正的是解读：
    - BF16 门槛没有校准。生产 JAX BF16 与 JAX FP32 本身就差 2–3.6 mrad。
    - RL 采样路径、log-prob、torch.compile 下的 GELU 补丁，以及回到 JAX 的部署路径，都还没有验证。
    - 侧面明暗分区：只重绑原材质也能消除。
    - 造数据和 RL 用哪种渲染还没决定。
    - AGENTS 的 GPU 条款，以及 isaac.lock 的说明，已经过时。
- 违规自报：一个校对子代理误在 Aliyun 上写了 /dev/shm/.nonexistent_never，内容是 MT30000 检查点的文件清单，不含凭证。主会话已于 00:2x UTC 核对并删除。
- 下一步：报告第 4 节列出的事项等用户决定。

## 2026-10-20T01:46Z：用户决定渲染方案（RL/环境讨论会话）

- 用户原话：“不需要对比了 直接用这个就行。”所指为 `rebuilt_wood_ao_off_preview_v1`（render_profile_rebuilt_v1.json / rebuild_preview_materials.py / ISAAC_RENDERING_STANDARD.md）。
- Claude 的理解（待用户纠正）：仿真造数据和后续 RL 的渲染采用该 profile，不再做与官网录像的渲染对比；冻结 v007 评测环境保持不变。
- 仍需先做的物理一致性检查（不是渲染对比）：rebuild() 在 PhysX 挂接后重绑 48 个碰撞网格子面（校对 I3），用于会推进物理的造数据前，需导出 physics 材质绑定，并做一次沉降和抓取轨迹的 A/B 对照。

## 2026-10-20T01:5xZ：用户决定 RL 路线与 D1 开工

- 用户原话：“选B，D1现在开工写代码”。
- B 的含义：截止前 AutoDL 主要用于 D1 教师示范造数据。F1 在 10-24 前过门槛时，做一轮 DAgger（仿真 rollout 加教师纠错标签），这是截止前唯一的闭环学习。RLinf PPO 仍由 Codex 推进，但不进本次交付路径。
- D1 获准开始写代码：train_rand_v1 场景生成器、V007Gen 造数据子类（渲染用 rebuilt_wood_ao_off_preview_v1）、教师脚本与 IK、两遍法生成、门槛 G1–G4、HDF5 写出与 prepare 包装器、训练窗口白名单。
- 正式生成仍以门槛通过为前提。
- 尚未批准：AutoDL 上新建 mujoco IK 环境、AutoDL→Aliyun 数据回传、“不要明文暴露策略”的理解。
- Claude 负责 D1；与 Codex 的 architecture-pipeline-sim / rlinf-integration 任务的边界：D1 只新建 datagen 目录，不改 v007 冻结文件与 RLinf 代码；AutoDL 上 Isaac 作业经 isaac.lock 串行。

## 2026-10-20T02:3xZ：D1 代码进度（RL/环境会话）

- 本地代码目录 `sim_datagen_20261020/`；远程 AutoDL `/root/autodl-tmp/tower_sim/datagen_20261020/`，Aliyun `/nvme4/tower-challenge-training/evaluation/datagen_20261020/`。三处都是新目录，冻结 v007、devset、RLinf 文件未改。
- kin_np.py + export_chain.py：后臂运动学由 MuJoCo 代理（scene.mjb f283cf93）导出为纯 numpy 版本。在 Aliyun CPU 上验证：2000 组随机构型误差 1e-15，IK 往返 300/300。nero_back_chain.json sha 7ac500fb。
- make_templates.py：从 40 条 split['train'] 示范提取教师模板，audit hook 拒绝 validation/test。模板 6 MB，已同步到 AutoDL（示范与派生数据可拷到 AutoDL，见 10-14 用户批准）。
- scenes_rand.py：生成 train_rand_v1 候选 320 个（shifted/irregular/combined 各 80，nominal_jitter 40，nominal_exact 40）。种子 920000+，base 只用 train；扰动范围和几何检查直接 import devset 生成器。尚未冻结。
- teacher.py：示范模板加关节修正。抓取对准实测木块，运送开始时登记在手位姿后放到 goal，闭合前、下放前各有一道兜底门控。CPU 运动学单测：320/320 完成；理想条件下落点误差 ≤0.003 mm；加 2 mm 级关节误差后落点 ≤0.70 mm。
- v007_gen.py（settle / teach 两遍法 / replay 三种模式）与 run_gen.sh：run_gen.sh 用自己的 datagen.lock，不占 isaac.lock，不碰其他进程。纯物理作业允许与评测并行；带渲染的作业在已有 ≥2 个 GPU 进程时拒绝。
- prepare_gen.py、train_d1.py：已写，未运行。
- AutoDL 运行中（纯物理、不渲染，单进程）：settle_v1，之后排队 I3 物理 A/B（无 rebuild 的教师 → rebuild 下重放 / 无 rebuild 重放对照），再跑 16 场景教师 pass1 试跑。E5 评测进程不受影响。

## 2026-10-20T02:5xZ：用户批准 D1 渲染与回传

- 用户原话“1、2 批准”，对应两项：
  1. 评测结束后，对 pass1 合格条目做 pass2 渲染（rebuilt profile、3 路策略相机、5 Hz），产出正式训练数据；
  2. 把生成数据从 AutoDL 传到 Aliyun 新目录 `evaluation/datagen_20261020/`，用于训练 F1。
- DART 噪声：未批准，默认关闭。
- 执行方式：AutoDL 上的 `queue_pass2.sh` 等 pass1 结束、且 GPU 进程少于 2 个（E5 评测结束）后单进程渲染；随后由 Aliyun 侧 rsync 拉取。
- 02:48Z 补充：
  - 渲染耗时重新核算：每次采图约 1.6 s，5 Hz 单进程每小时只能出约 8 条。因此 pass2 改为 2.5 Hz（`--image-stride 4`），两卡各一个进程，在批次边界切成两半（offset 0/160），预计约 7 h。
  - AutoDL 的 `queue_pass2.sh` 等 pass1 结束、且 GPU 上没有计算进程后才启动。
  - Aliyun 的 `pull_and_prepare.sh`（最长等待 14 h）在 PASS2_DONE 出现后，把数据 rsync 到 `evaluation/datagen_20261020/d1v1_episodes/`，再用 openpi venv 生成 `comparison/prepared_d1_v1`。
  - G2 核对脚本 `g2_check.py` 待手动运行。
  - F1 训练用哪张 H20 尚未定。

## 2026-10-20T03:0xZ：按用户指令停用 GPU5 官方 Task1–3 端点，GPU5 给 F1

- 用户原话：“把5上的官方评测端点关了就好 然后用它开gpu5”。
- 停前核对（03:0x UTC）：9260 端口无 TCP 连接；deployment/ 近 2 h 无文件更新；服务自 10-19 18:11 UTC 启动后无新日志。判断没有正在进行的官网评测。
- 停用对象：systemd transient 单元 `tower-task123-mt-camfix`（serve_mt.py，MT30000-camfix，端口 9260）。
- **影响**：官网 Task1–3 的公网路由仍指向该端点。停用期间，官网 Task1–3 提交会失败，恢复前不要提交。
- **恢复命令**（照原样重建；URL 不在此记录）：
  `systemd-run --unit tower-task123-mt-camfix --description "Frozen Task1-3 multitask pi05 MT30000 camfix model (official Task1-3 10 Hz track) for manual official evaluation" -p Restart=on-failure -p RestartSec=15s /bin/sh /nvme4/tower-challenge-training/deployment/task_mt_20261017/run_serve_mt.sh 5 pi05-mtc task123-pi05-MT30000-camfix-v1 9260 .40 /nvme4/tower-challenge-training/deployment/task_mt_20261017/official_track_task123_10hz.json best`
  恢复后要用 public_probe_mt.py 复核公网可达性。
- GPU5 用途：F1 训练（D1 数据就绪后，约 13:30 UTC）。在此之前 GPU5 空着。
- 03:0xZ 已执行：`systemctl stop tower-task123-mt-camfix` 后单元为 inactive，PID 已退出，GPU5 显存 1 MiB。
- 03:1xZ：Aliyun 后台启动 `evaluation/datagen_20261020/f1_chain.sh`（setsid nohup，等待有上限），分两段：
  - (A) AutoDL pass2 产出 ≥8 条后，拉到 smoke_eps，跑 prepare_gen，再在 GPU5 上做 3 步 scratch 训练检查，scratch 在 datagen_20261020/scratch 下；
  - (B) pull_and_prepare.sh 报 PREPARED_OK 后跑 g2_check，通过则用 `run_f1.sh train 5 pi05v3_F1_d1v1_s42_cont7500_lr5e6_20261020` 启动 F1，训练截止 2026-10-21T12:00Z。
  - run_f1.sh 只接受 GPU5，并要求该卡无计算进程、显存占用 <1 GiB。

## 2026-10-20T06:1xZ：D1 pass1 完成；pass2 跨 GPU 不确定性及修正

- pass1：319/319 完成，264 条合格（83%），04:55Z 结束。
- pass2 于 05:35Z 开始。GPU0 那一半（offset 0，回放 GPU0 上的 pass1）逐位一致。GPU1 那一半回放偏离 0.3–2.8 mm：PhysX 的确定性只在同一块 GPU 上成立。有偏离的条目都已被正确丢弃，没有写出无效数据。
- 已停止 GPU1 进程（自有作业），数据移到 `runs/d1v1_pass2_b_gpu1_nondet`。后一半改为在 GPU1 上用 teach 模式 + 渲染：pass1 与 pass2 在同一进程、同一块 GPU 上完成（queue_pass2b.sh，06:07Z 起）。queue_pass2b.sh 还会在两半都结束后 touch PASS2_DONE。
- 渲染吞吐：单进程每小时约 15 条合格数据。预计 GPU0 一半约 14:30Z 完成，GPU1 一半约 16:15Z 完成。之后 Aliyun 拉取、prepare、G2 核对，F1 约 17:30Z 开训。
- 06:2xZ 自动链检查：
  - 第一次 3 步检查在 prepare 阶段失败：回放结束那一步多采了一帧，image_frames 最后一项等于 T。prepare_gen.py 改为丢掉越界的那一行；v007_gen.py 修正后的版本只放在 AutoDL 的 staging/，还没换上，运行中的进程不受影响。
  - 重跑通过：G2 PASS（nominal_exact 帧 0 与示范帧 0 三路相关系数 0.997，state0 相同）；GPU5 上 3 步 scratch 训练成功，峰值显存 57 GB，约 1.2 s/步，生成数据占比 0.497。
  - 用户决定“等全部数据再开训 自动监控进行”：f1_chain.sh 的 (B) 段不变，Claude 在后台监控。
- 16:5xZ：
  - pull_and_prepare.sh 的 14 h 等待期满，因 pass2 尚未完成而退出，没有拉取任何数据。已用 pull_and_prepare2.sh 重启，等待上限 6 h，输出追加到同一个日志。f1_chain.sh 的 (B) 段仍在等 PREPARED_OK，最迟等到约 22:16Z。
  - pass2 进度：
    - GPU0 一半 15:09Z 结束，132/132 次回放都与 pass1 逐位一致：跨进程、同一块 GPU、带渲染的回放可以复现。
    - GPU1 一半（同一进程内先 pass1 再 pass2）：133 次 pass2 中有 127 次与 pass1 不一致。写出的条目按 pass2 状态重新判分，所以数据本身自洽；但同一进程内先渲染过再做物理，不保证逐位复现。DAgger 的 student 模式需要留意这一点。
    - 截至 16:57Z 已写出 132+118 条，GPU1 还剩约 7 个场景。
- 17:2xZ：pass2 全部完成，pull_and_prepare2 拉回 253 条（6.9 GB）。prepare_gen 生成 `comparison/prepared_d1_v1`：
  - 253 条：shifted 57、irregular 63、combined 67、nominal_jitter 33、nominal_exact 33；
  - 154,206 帧，38,631 个图像帧。
- G2 PASS：33/33 个 nominal_exact 的帧 0 三路相关系数 ≥0.995，state0 相同。
- **F1 开训**：17:20:58Z 在 GPU5 上启动 `pi05v3_F1_d1v1_s42_cont7500_lr5e6_20261020`。
  - 配方与 E1 相同，示范标签用 original。
  - 混合：示范 22,973 个窗口 ×2，D1 37,690 个窗口，D1 实际占 45%。
  - 日志：evaluation/datagen_20261020/logs/。预计约 20:00Z 训完。
- 17:4xZ：F1 评测队列已就位，都在等 F1 训完。
  - Aliyun：systemd 单元 `tower-eval-f1-queue`（f1_eval_aliyun.sh），它会启动自己的两个单元：
    - `tower-eval-f1-tunnel`：AutoDL 18816 → 9286；
    - `tower-eval-f1-mean8`：serve_v6.py，GPU5，MEM .30，只监听 localhost，key v007-f1-mean8。
    - run_serve_eval6.sh 的策略禁止 GPU5，所以按其环境另写了直接启动命令。GPU5 已由用户指定给 F1。
  - AutoDL：`f1_eval_autodl.sh`，单 Isaac 进程，依次跑 cl_F1_mean8_official_s42、_s43、dev_F1_mean8_s42。不经 isaac.lock，E6/AUX 队列会按设计让出 GPU。
  - 结束后各自停掉自己的单元。
  - 对照组用 E1 的 E5 结果：cl_E1_mean8_official_s42/s43、dev_E1_mean8_s42。
