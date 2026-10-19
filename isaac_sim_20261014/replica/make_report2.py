"""Build Chinese delivery report strictly from completed Task 2 evidence."""
import datetime,json,pathlib,statistics
W=pathlib.Path('/root/autodl-tmp/tower_sim');R=W/'replica/results'
def load(p):return json.loads(p.read_text())
data=load(R/'TASK2_SUMMARY.json');verify=load(R/'TASK2_VERIFICATION.json')
assert all(data['rendering'][v]['complete']==7 for v in ['pt16','pt64','rt'])
assert all(data['rendering'][v]['success5']==7 for v in ['pt16','pt64','rt'])
real=load(R/'task2_A_210_fast/summary.json');assert real['full_210s_evaluation']
batch=load(R/'task2_batch_dummy/aggregate.json');assert batch['completed_210s']==2 and all(x['skipped_finished'] for x in batch['episodes'])
invocations=[json.loads(line) for line in (R/'task2_batch_dummy/invocations.jsonl').read_text().splitlines()]
first_batch=next(x for x in invocations if x['skipped']==0);resume=next(x for x in invocations if x['skipped']==2)
timeout_history=[json.loads(line) for line in (R/'task2_batch_timeout_smoke/invocations.jsonl').read_text().splitlines()]
assert timeout_history[0]['completed']==0 and timeout_history[-1]['completed']==2
cfg=load(R/'task2_A_210_fast/config.json');t=real['timing'];req=load(R/'task2_A_210_fast/requests.json')
fresh=load(R/'task2_fresh_sync16f2/summary.json');assert all(c['mae_to_converged']==0 for x in fresh for c in x['cameras'].values())
rows=[]
for variant,label in [('pt16','PathTracing 16 spp，同步'),('pt64','PathTracing 64 spp，同步'),('rt','RTX RaytracedLighting，同步')]:
 x=data['rendering'][variant];runtime=load(R/('task2_accept_pt64_separate' if variant=='pt64' else f'task2_accept_{variant}')/'runtime.json')
 rows.append(f"| {label} | {x['render_mean_s']:.3f} | {x['render_max_s']:.3f} | {runtime['total_wall_s']:.1f} | {x['success5']}/7 |")
camera_rows=[]
for c in ['left_back_camera','right_front_camera','left_wrist_camera','back_wrist_camera']:
 vals=[data['rendering'][v]['cameras'][c] for v in ['pt16','pt64','rt']]
 camera_rows.append('| '+c+' | '+' | '.join(f"{x['ssim']:.4f} / {x['mae']:.2f}" for x in vals)+' |')
replay_rows=[]
for x in data['rendering']['pt16']['episodes']:
 replay_rows.append(f"| {x['scene']} | {x['xy_mm'][0]:.3f} / {x['xy_mm'][1]:.3f} | {x['rmse']:.7f} |")
video_rows=[]
for name in ['task2_no_video','task2_video_requests','task2_video_fresh']:
 s=load(R/name/'summary.json');assert s['completed'] and s['sim_seconds']==16
 video_rows.append(f"| {name} | {s['total_wall_s']:.2f} | {s['timing']['render_observation_s']:.2f} | {s['timing']['render_video_extra_s']:.2f} | {s['timing']['video_encode_s']:.2f} |")
eq=all(x['full_q_bitwise_identical'] and x['full_block_trajectory_bitwise_identical'] for x in verify['replays']['pt16']['comparisons_to_task1'])
eq_text='推荐PT16的7条全部关节/夹爪数组与完整木块轨迹，均与Task 1基线逐位一致。' if eq else '逐条差异详见 TASK2_VERIFICATION.json；成功判定保持7/7。'
pt64_delta=max(d for row in verify['replays']['pt64']['comparisons_to_task1'] for d in row['final_block_position_difference_mm'])
pt64_q_delta=max(row['joint_q_max_difference_rad'] for row in verify['replays']['pt64']['comparisons_to_task1'])
mass=data['m4']['mass']['stage']['mass'][6];friction=data['m4']['friction']['stage']['friction'][:2]
metric=real['metrics'];xy=real['final_status']['xy_error_mm'];success=real['final_status']['success_by_xy_mm']
text=f'''# Isaac Sim replica Task 2 交付报告

生成时间：{datetime.datetime.now(datetime.timezone.utc).isoformat()}。开始：2026-10-14 22:34 UTC。

**真实模型 A 的完整210秒episode用时 {real['total_wall_s']:.1f} 秒（{real['total_wall_s']/60:.2f}分钟，含初始化），2100步、132请求。{'达到约10分钟目标。' if real['total_wall_s']<=600 else '未达到10分钟目标，见计时分解。'}推荐 PathTracing 16 spp + 同步捕获 + 只在请求步渲染。七条专家回放保持7/7双块<5mm。**

批量、续跑和五类M4钩子已实测。所有数据为本地副本诊断，不是官方成绩。选择配置只依据示范图像、专家回放和性能，不依据模型成功率。

## 速度与图像时效

原入口与 GPU0 的 `replica_A_final_s0_000046` 未停止、修改或复用；新实验使用 GPU1。保留旧 `closed_loop.py`、`replica_env.py` 和 `boot.py`。新入口为 `closed_loop_fast.py`，独立环境文件为 `replica_fast_env.py`。

发现一个关键问题：减少 `sim.render()` 次数会读到缓存图像。PT16手动2帧约0.03秒、PT64手动4帧约1.22秒的“快速结果”均被否决；运动后的图像与上一请求逐像素相同。单纯首帧SSIM无法发现此问题。8次手动渲染可更新图像，但64 spp约3.45秒/请求。

采用 Replicator `step(delta_time=0, wait_for_render=True, pause_timeline=False)`，捕获时禁止物理推进，检查关节、木块、仿真时钟和120Hz步长不变。PT16在7个运动时刻、四相机的当前图像与同姿态充分渲染全部 MAE=0、SSIM=1。默认viewport停止更新，仅四个观测render products参与采集。

| 渲染设置 | 请求渲染平均秒 | 最大秒 | 7条诊断总墙钟秒¹ | 专家终态<5mm |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

¹含应用初始化、首帧对照、保存图片和完整30Hz专家回放；请求渲染按每1.6秒仿真一次。PT64采用每episode独立进程，包含7次初始化；不是210秒策略episode时间。CPU PhysX保留未改；没有尝试GPU PhysX。

PT64最初在一个进程顺序跑多个场景时，第二场景约16秒处无进展数分钟，GPU1空闲；该对照被中止并保留 `task2_accept_pt64/ABORTED.json`，不计入验收。容器拒绝外部非阻塞读栈，不能确证底层原因；随后使用与批量runner一致的每episode独立进程边界重试，带120秒栈诊断和300秒进程超时。上表PT64仅引用重试完成的七条结果。

真实模型 `{cfg['policy_id']}`，场景000046、种子0，`task2_A_210_fast` 的计时：

| 项目 | 墙钟秒 |
|---|---:|
| 初始化 | {t['startup_s']:.2f} |
| 120Hz物理推进 | {t['physics_s']:.2f} |
| 132次四相机观测渲染（含首帧） | {t['render_observation_s']:.2f} |
| 策略发送 | {t['policy_send_s']:.2f} |
| 等待策略回复（含隧道/排队/推理，不能进一步分离） | {t['policy_wait_s']:.2f} |
| 编解码、诊断与其他开销 | {real['total_wall_s']-sum(t[k] for k in ['startup_s','physics_s','render_observation_s','policy_send_s','policy_wait_s']):.2f} |
| 总计 | {real['total_wall_s']:.2f} |

请求往返平均 {statistics.mean(x['latency_s'] for x in req):.3f} 秒，最大 {max(x['latency_s'] for x in req):.3f} 秒。端点未协商WebSocket压缩，发送四路原尺寸RGB；没有缩图、JPEG替换或修改策略。原GPU0运行未加探针，因此不能把其历史160分钟全部归因于某一项。

录像对照：同一hold dummy、16秒、10请求。低帧率请求录像重复最近观测，标注图像采样时间；不增加物理或渲染步。

| 测试 | 含初始化总秒 | 观测渲染秒 | 录像额外渲染秒 | 编码秒 |
|---|---:|---:|---:|---:|
{chr(10).join(video_rows)}

## 示范首帧保真与冻结物理

与M1完全相同：七个冻结场景，匹配示范第0帧JPEG解码后直接比较，480×640 RGB，不做配准。下表为七场景平均 `SSIM / MAE（0–255）`。

| 相机 | PT16同步（推荐） | PT64同步 | RTX实时同步 |
|---|---:|---:|---:|
{chr(10).join(camera_rows)}

RTX实时配置出现严重颗粒噪声，因此即便物理回放通过也不用于策略评测。PT16与原PT64首帧指标接近，外部相机SSIM略低；保持相机、几何、分辨率、光照与纹理。具体对比PNG见 `replica/results/task2_accept_pt16/`。

![后腕相机，左为示范第0帧、右为PT16副本](replica/results/task2_accept_pt16/back_wrist_camera.png)

冻结配置 `configs/v005_response_filter.json` SHA256：`{verify['frozen_config_sha256']}`。控制器、过滤器、接触参数、CPU PhysX、120Hz、成功阈值没有修改；默认关闭所有M4扰动。

{eq_text}七条全部双块持续双指抓取并完成堆叠，5/10/15mm均7/7。

RTX同进程七条轨迹也与Task 1逐位一致。PT64每条独立进程与Task 1顺序复位基线相比，最终块三维位置最大差 {pt64_delta:.3f}mm，逐点关节最大差 {pt64_q_delta:.7f}rad；并非逐位一致，但所有终态仍通过5mm，配置与积分/控制方法均未改变。逐条差异保存在验收JSON。

| 场景 | 最终两块xy误差mm | 14关节RMSE rad |
|---|---|---:|
{chr(10).join(replay_rows)}

专家入口可读取示范命令用于回放诊断。闭环入口拒绝访问示范目录和HDF5；只把当前图像与关节/夹爪观测发送给策略，物体位姿仅用于被动记录和终态验收。

本次完整A试跑的终态5/10/15mm分别为 {success['5']}/{success['10']}/{success['15']}；两块xy {xy[0]:.2f}/{xy[1]:.2f}mm；双块抓取={metric['both_blocks_grasped']}；后臂第二次释放命令后闭爪 {metric['gripper_closes_after_second_release']} 次。这里只验证运行和记录，不以该结果调参。

## 批量、续跑与指标

`batch_runner.py` 接收JSON `(scene,seed)` 清单和策略端口。每条输出 trajectory、requests、events、config、summary及可选video；`progress.json`/`requests.jsonl`运行中持续更新。总目录 `aggregate.json` 保留逐条路径与指标、210秒终态5/10/15mm成功数/成功率、完成与计划分母。

实际验证：GPU1上两个进程各跑满210秒hold dummy，分别132请求，两条合计墙钟 {first_batch['wall_s']:.1f} 秒（吞吐 {7200/first_batch['wall_s']:.1f} 条/小时；仅接口测试，非真实策略吞吐）；随后重跑同一批次，两条均跳过，耗时 {resume['wall_s']:.3f} 秒。预置的“未完成目录”测试夹具保持不动，runner使用新attempt；它明确标记为合成夹具，不冒充真实失败episode。完整录像解码和逐请求状态/动作/种子与轨迹对齐检查通过。

另用0.01秒墙钟上限实际终止两个新建测试子进程，确认失败记录和非零退出；将上限恢复后，同一批次的两个1秒接口测试在新attempt完成。短测试未计入210秒成功率。

```bash
cd /root/autodl-tmp/tower_sim/replica
# batch_example.json: 000046/seed0、000021/seed0，可自行扩展清单。
bash run.sh batch_runner.py --episodes batch_example.json \\
  --tag A_validation_s0 --port 18787 --workers 1 --gpus 1 \\
  --expected-policy-id {cfg['policy_id']}
# 重复相同命令续跑；已完成episode会跳过。

# 只有GPU0原episode结束后，才可用两条真实策略并发：
bash run.sh batch_runner.py --episodes batch_example.json \\
  --tag A_validation_parallel --port 18787 --workers 2 --gpus 0,1 \\
  --expected-policy-id {cfg['policy_id']}
# 可选低帧率录像：追加 --video-fps 1。
```

默认GPU1、PT16、同步2子帧、首帧12子帧、无视频；描述性配置存于 `configs/render_fast_v1.json`。可显式追加 `--renderer PathTracing --spp 16 --capture-mode sync --render-frames 2 --warmup-frames 12 --video-fps 0`。真实策略端口用文件锁限制新增episode：原运行在时最多1条，结束后最多2条；运行中的GPU0受保护。批量新建子进程另有默认900秒墙钟上限，可用 `--episode-timeout-s` 调整；超时保留失败尝试供续跑。配置/代码/场景指纹不一致时拒绝同tag续跑。换模型请用新tag；`--expected-policy-id`防止端口复用为其他模型。

抓取要求双指>0.01N、抬升>20mm连续≥0.5秒，闭环诊断10Hz。闭爪/释放按每臂命令50/70mm滞回计数，既报告双臂也报告后臂主标量。非目标块0–5按中心最大三维位移>10mm记录；但冻结副本这六块为运动学底座，所以该量受结构限制，不能冒充官方ODR。官方隐藏scorer与扰动分布仍未知。

## M4钩子

以下参数可加在单条或批量命令后，默认全关；只修改本次内存stage，原始assets/data/reference只读。

| 类型 | 已实测命令 | 生效证据 |
|---|---|---|
| 木块质量 | `--mass-scale 1.5` | 质量 {mass['before']:.4f}→{mass['after']:.4f}kg；明确惯量同步缩放 |
| 木块摩擦 | `--friction-scale 0.6` | 静摩擦0.4→0.24、动摩擦0.23→0.138；木块私有材质，不改机器人/桌面 |
| 整体布局 | `--layout-shift-mm 12 -10 --layout-yaw-deg 8` | 记录前后8块位姿；目标随目标底座变换 |
| 分层错位 | `--layer-shift-mm 6 --layer-yaw-deg 4 --perturb-seed 23` | 按初始高度分层，记录每层确定性随机平移/yaw |
| 光照 | `--light-scale 0.7 --light-color 1 0.85 0.7` | 主光3000→2100，Dome400→280，保存首帧对照 |

每类独立运行2秒录制命令并保存状态、应用值与图片。整体平移限每轴±15mm、yaw±10°；分层平移限每轴±8mm、yaw±5°，越界拒绝。分层yaw围绕各块自身中心；整体yaw绕底座中心。它们覆盖要求的扰动类型，不声称复现未提供的官方采样分布。关闭全部选项的七条回放证据见上表。

## 交付与边界

服务器代码 `/root/autodl-tmp/tower_sim/replica/`，本地镜像在本报告旁 `replica/`。完整命令和字段定义见 `replica/README_TASK2.md`；过程在 `PROGRESS.md`，验收为 `replica/results/TASK2_VERIFICATION.json`。原14份输入SHA和55份示范size/mtime均不变；旧入口与冻结配置哈希不变。未提交git，未训练，未登录或操作其他服务器，策略仅连接获准localhost端口，未探查隧道背后的主机，未写凭证内容。诊断用py-spy安装在租用服务器本项目vendor目录，使用容器已有pip源。

仍需区分：本地物理验收不是官方成功率；hold并发测试不是学习策略成绩。两张GPU的真实策略并行吞吐未实测，本次完整真实策略计时仅GPU1一条；脚本支持并行并强制既定并发上限。NVIDIA遥测继续经原boot.py关闭，最终检查结果见验收JSON。
'''
(W/'REPORT_codex_2.md').write_text(text)
print(W/'REPORT_codex_2.md')
