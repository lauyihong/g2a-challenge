import pathlib,json,datetime,csv,numpy as np,argparse
R=pathlib.Path(__file__).resolve().parent;W=R.parent
ap=argparse.ArgumentParser();ap.add_argument('--matrix',default='task3_matrix');args=ap.parse_args()
read=lambda p:json.loads(pathlib.Path(p).read_text())
freeze=read(R/'results/task3_freeze.json');comp=read(R/'results/task3_comparison.json');verify=read(R/'results/TASK3_VERIFICATION.json')
hold=read(R/'results/task3_hold_candidate002/summary.json');fit=read(R/'results/task3_fit_train.json')
comparisons={v:read(R/'results'/f'task3_A_{v}_s0/task3_analysis.json') for v in ['v005','v006']}
matrix_path=R/'results'/args.matrix/'task3_analysis.json';matrix=read(matrix_path) if matrix_path.exists() else None
official=comp['official_reference'];selected=comp['selected'];short={'pi05v2_A_long_s42_20261013.final':'A','task32-pi05-G15000events-hold100-v1':'G42 + done-hold','task32-pi05-G15000events-v1':'G42'}
def f(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def flags(row):return '/'.join('✓' if row['final_status']['success_by_xy_mm'][str(mm)] else '×' for mm in [5,10,15])
all_rows=[dict(version=v,**r) for v,d in comparisons.items() for r in d['episodes']]
if matrix:all_rows += [dict(version='matrix_'+selected,**r) for r in matrix['episodes']]
csv_path=R/'results/task3_episode_table.csv'
fields=['version','policy_id','scene','seed','release_1_s','release_2_s','closes_after_release_2','empty_closes','first_close_after_release_2_s','block6_x_m','block6_y_m','block7_x_m','block7_y_m','block6_xy_error_mm','block7_xy_error_mm','success_5mm','success_10mm','success_15mm','both_blocks_grasped','disturbed_5mm','disturbed_10mm','disturbed_15mm','folder']
with csv_path.open('w',newline='') as file:
 writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
 for r in all_rows:
  o={k:r[k] for k in fields if k in r};o.update(block6_x_m=r['final_xy_world_m'][0][0],block6_y_m=r['final_xy_world_m'][0][1],block7_x_m=r['final_xy_world_m'][1][0],block7_y_m=r['final_xy_world_m'][1][1],block6_xy_error_mm=r['final_xy_error_mm'][0],block7_xy_error_mm=r['final_xy_error_mm'][1])
  for mm in [5,10,15]:o['success_'+str(mm)+'mm']=r['final_status']['success_by_xy_mm'][str(mm)];o['disturbed_'+str(mm)+'mm']=r['stack_later_disturbed_sustained_1s'][str(mm)]
  writer.writerow(o)
L=['# Isaac Sim 副本 Task 3 报告','',f'生成时间：{datetime.datetime.now(datetime.timezone.utc).isoformat()}。任务开始：2026-10-14 23:39 UTC。','',f'**v006 专家回放7/7通过5mm验收，左臂平均状态RMSE下降{100*(1-freeze["mean_v006_left_rmse"]/freeze["mean_v005_left_rmse"]):.2f}%。七场景A闭环比较选择 {selected}；选择依据为官方行为差异，不依据策略成功率。**','', '所有结果来自租用服务器副本，不是官方比赛成绩。未训练或修改策略；只连接获准的三个localhost端口。','', '## 控制器：已完成与边界','',
'`v006_controller_creep.json` 使用驱动参考偏置 `b(t)=b0+v·t+a·exp(-t/τ)`，再由原PhysX关节驱动推进真实关节。线性项可解释为带速度偏置的执行器参考积分器；这是示范拟合的现象模型，不能据此认定找到了官方实现。复位仍读取冻结场景，之后不设置关节位置、不覆写观测、不读取示范。后臂偏置全为0；控制增益、120Hz、接触、摩擦、几何、相机与成功规则均保持v005。','',
'先描述性复核全部55条示范的已知现象，再仅用固定40条训练示范拟合参数；7条验证用于验收。8条test参与了描述性审计，未用于参数拟合，不能声称test完全未观察。候选001只做离线探索，候选002通过210秒持位与7条专家验收；最终配置与候选002数值完全相同。','',
f'参数于 **{freeze["frozen_utc"]}** 冻结，在任何v006学习策略评测之前。之后未按策略结果修改参数。最终SHA256：`{freeze["configs"]["v006_controller_creep.json"]}`。v005保留：`{freeze["configs"]["v005_response_filter.json"]}`。','',
'| 恒定命令指标 | 录制训练示范 | v006 PhysX实测 |','|---|---:|---:|',
f'| 左J1斜率 rad/s | {fit["training_slopes_mean"][0]:.10g} | {hold["slope"][0]:.10g} |',
f'| 左J7斜率 rad/s | {fit["training_slopes_mean"][6]:.10g}（全段线性近似） | {hold["slope"][6]:.10g} |',
f'| 左J2 observed−command rad | {fit["samples"]["0"]["recorded"][1]:.8f}（t=0） | {hold["intercept"][1]:.8f}（5–210秒线性截距） |',
f'| 左J4 observed−command rad | {fit["samples"]["0"]["recorded"][3]:.8f}（t=0） | {hold["intercept"][3]:.8f}（5–210秒线性截距） |','',
f'J1斜率相对误差为{abs(hold["slope"][0]/fit["training_slopes_mean"][0]-1)*100:.6f}%。初始静差由冻结场景保留，J7初始observed−command约0.007201rad。J7录制曲线具有分段平台/变化，单一平均漂移没有完全复现；其验证RMSE仍约0.00016–0.00020rad。J1近乎重合不意味着所有左臂维度都精确重合。约60秒示范向210秒外推，尤其J7仍有限制。','',
'后臂没有≥4秒的精确恒定命令段；对40条训练示范近似持位段（关节命令速度<0.001/0.005/0.02rad/s）拟合observed−command，其斜率随片段改变正负，且与运动滞后混杂。未找到类似左J1的统一线性项，故未修改后臂。完整片段统计见 `replica/results/task3_fit_train.json`。','',
'| 场景 | v005左臂RMSE rad | v006左臂RMSE rad | 降低 | 双块最终XY误差 mm |','|---|---:|---:|---:|---|']
for r in freeze['comparison']:L.append(f'| {r["scene"]} | {r["v005_left_rmse"]:.8f} | {r["v006_left_rmse"]:.8f} | {r["improvement_percent"]:.1f}% | {r["final_xy_mm"][0]:.3f} / {r["final_xy_mm"][1]:.3f} |')
L+=['',f'平均左臂RMSE：{freeze["mean_v005_left_rmse"]:.8f}→{freeze["mean_v006_left_rmse"]:.8f}rad。7/7双块持续双指抓取，5/10/15mm均7/7；全部木块轨迹及后臂状态与Task2 PT16基线逐位相同。','', '![控制器保真](replica/results/task3_figures/controller_fidelity.png)','', '## A：v005 / v006 七场景闭环','',
'同一模型 `pi05v2_A_long_s42_20261013.final`、seed0、7冻结场景，各运行完整210秒。PT16、同步捕获、每16步请求一次、10Hz执行；无成功早停。释放/闭爪按命令向上/向下穿越60mm计数，时刻是命令区间起点；这与Task2的50/70mm滞回统计分开。','',
'官方参考来自本任务提供的6条完整episode分析：释放1为24.0–25.4s，释放2为48.1–49.5s，第二次释放后均5次空夹，首次71.6–72.7s。未在此任务重新处理官方原始日志；官方场景未知，以下是非配对分布比较，不能把每行差异归因为控制器唯一因素。','',
'| 指标 | v005范围 / 平均 | v006范围 / 平均 | v005参考误差 | v006参考误差 | 误差降低 |','|---|---|---|---:|---:|---:|']
labels={'release_1_s':'释放1（秒）','release_2_s':'释放2（秒）','first_close_after_release_2_s':'后续首次闭爪（秒）','closes_after_release_2':'后续闭爪次数'}
for key,label in labels.items():
 a=comp['metrics']['v005'][key];b=comp['metrics']['v006'][key];e=comp['errors'][key]
 L.append(f'| {label} | {a["min"]:.1f}–{a["max"]:.1f} / {a["mean"]:.2f} | {b["min"]:.1f}–{b["max"]:.1f} / {b["mean"]:.2f} | {e["v005"]:.3f} | {e["v006"]:.3f} | {f(e["reduction_percent"],1)}% |')
L+=['','时间参考误差为每episode到官方范围的距离再取平均，落在范围内记0；次数误差为相对5次的平均绝对偏差。范围误差不是对未知官方场景的配对误差。', '',f'v006在四项行为误差中有{comp["v006_better_components"]}项较低，v005有{comp["v005_better_components"]}项较低；按预先写入比较脚本的多数项规则选择 **{selected}**（若打平，按专家状态保真选择v006）。不使用5/10/15mm成功率选环境。','',
'**保真有所改善，但尚未匹配官方闭环行为。** v006七条的两次释放和首次后续闭爪均早于官方范围；每条第二次释放后均为4次空夹，仍少于官方的5次。28次后续闭爪全部按宽度和接触证据判为空夹。其10mm终态成功为4/7，低于v005的5/7，未据此修改环境或选择规则。','',
'| 版本 | 场景 | 释放1/2 s | 后续闭爪/空夹 | 首次闭爪 s | 两块XY误差 mm | 5/10/15mm |','|---|---|---|---:|---:|---|---|']
for v,d in comparisons.items():
 for r in d['episodes']:L.append(f'| {v} | {r["scene"]} | {f(r["release_1_s"],1)} / {f(r["release_2_s"],1)} | {r["closes_after_release_2"]}/{r["empty_closes"]} | {f(r["first_close_after_release_2_s"],1)} | {r["final_xy_error_mm"][0]:.2f}/{r["final_xy_error_mm"][1]:.2f} | {flags(r)} |')
L+=['','![A闭环时序](replica/results/task3_figures/closed_loop_timing.png)','', '每次后续闭爪的 `时间秒:观测宽度中位数mm` 如下；E=空夹，H=宽度/双指接触支持持物，?=不确定。宽度统计在闭爪后0.5–2秒，空夹要求中位宽度<47mm且前2秒无双指接触；保留完整极值和接触证据。','', '| 版本/场景 | 每次后续闭爪 |','|---|---|']
for v,d in comparisons.items():
 for r in d['episodes']:
  text='；'.join(f'{c["time_s"]:.1f}:{f(c["observed_width_median_mm"],2)}'+{'empty':'E','holding_like':'H','ambiguous':'?'}[c['classification']] for c in r['closes'])
  L.append(f'| {v}/{r["scene"]} | {text or "无"} |')
L+=['','| 版本/场景 | block6最终[x,y] m | block7最终[x,y] m |','|---|---|---|']
for v,d in comparisons.items():
 for r in d['episodes']:
  p=r['final_xy_world_m'];L.append(f'| {v}/{r["scene"]} | [{p[0][0]:.6f}, {p[0][1]:.6f}] | [{p[1][0]:.6f}, {p[1][1]:.6f}] |')
repeat=read(R/'results/task3_repeat_audit.json')
oldr=repeat['old_behaviour'];newr=repeat['new_behaviour']
L+=['','## 历史对照核正、重复性与运行故障','',
'核对原始轨迹后，需要修正背景中的历史时序归属：`replica_A_final_s0_000046`原慢入口的60mm释放时刻为33.5/54.4秒（70mm为33.7/54.5）；`task2_A_210_fast`快速入口的60mm释放为25.5/47.8秒（70mm为25.7/47.9）。两者不是相同的闭环时序。快速入口按60mm计后续闭爪3次，旧50/70mm滞回计2次。详见 `task3_event_threshold_audit.json`；本报告所有主要对比统一使用本任务指定的60mm释放定义，闭爪也用60mm向下穿越，并保留旧指标。','',
f'固定v005的000046/seed0历史与本次重跑不一致：Task2释放1/2为{oldr["release_1_s"]:.1f}/{oldr["release_2_s"]:.1f}s、后续闭爪{oldr["closes_after_second"]}次、XY误差{oldr["final_xy_error_mm"][0]:.2f}/{oldr["final_xy_error_mm"][1]:.2f}mm；本次为{newr["release_1_s"]:.1f}/{newr["release_2_s"]:.1f}s、{newr["closes_after_second"]}次、{newr["final_xy_error_mm"][0]:.2f}/{newr["final_xy_error_mm"][1]:.2f}mm。','',
'核验显示代码/配置/场景哈希相同，首个观测的四相机哈希、状态、动作chunk完全相同；第2次请求状态仍完全相同，但后腕图像哈希不同，动作最大差0.002409rad，此后闭环分岔。历史快速运行使用GPU1，本次该场景使用GPU0；现有证据只能定位到图像输入开始不同，不能确证底层根因或单独归因于GPU编号。详见 `task3_repeat_audit.json`。本次新旧快速入口的主要释放时刻接近，但最终xy差异明显；不能把慢入口33.7秒与快速入口的差异归因于v006，因为两次历史运行均为v005。','',
'额外GPU0短渲染诊断不连接策略，只执行已记录的首chunk：同一物理状态额外捕获后的图像MAE约0.008–0.010（0–255尺度），说明存在微小捕获差异；这不是对未保存的历史原始图像差异的量化。GPU1诊断在两条评测同时运行时停滞，并伴随评测捕获耗时增至约50秒/次。先停止诊断，继而只重启本任务v006评测进程；配置/策略未变，重试恢复正常。两个未完成attempt保留ABORTED.json和请求记录，均不计入成绩。','',
'矩阵默认降为2个worker，每GPU1个，不超过用户的总4条/每端口2条上限。这里的环境选择是有限七场景的行为证据，重复性与J7近似使它不足以证明副本已完全等价于官方。','', '## 三模型比较','']
if matrix:
 L += [f'使用{selected}冻结环境，7场景×种子{{0,42,43,44,45,46}}，每模型目标42条，全部210秒终态判定。A的seed0七条来自上述同配置结果，其余新增；没有把复用项当成独立重复实验。实际完成{len(matrix["episodes"])}条模型/场景/种子组合。','', '| 模型 | 完成 | 5mm成功 | 10mm成功 | 15mm成功 | 双块抓取 | 后续闭爪均值 | 双块XY误差均值mm |','|---|---:|---:|---:|---:|---:|---:|---|']
 for pid,m in matrix['models'].items():
  n=m['n'];s=m['success_at_210s'];xy=m['final_xy_error_mean_mm'];L.append(f'| {short[pid]} | {n}/42 | {s["5"]}/{n} ({s["5"]/n:.1%}) | {s["10"]}/{n} ({s["10"]/n:.1%}) | {s["15"]}/{n} ({s["15"]/n:.1%}) | {m["both_blocks_grasped"]}/{n} | {m["closes_after_release_2"]["mean"]:.2f} | {xy[0]:.2f}/{xy[1]:.2f} |')
 L+=['','| 模型 | 原始60mm后续闭爪均值 | 50mm闭爪/60mm释放周期均值 | 旧50/70mm周期均值 |','|---|---:|---:|---:|']
 for pid,m in matrix['models'].items():L.append(f'| {short[pid]} | {m["closes_after_release_2"]["mean"]:.3f} | {m["cycle_50_60_closes_mean"]:.3f} | {m["legacy_50_70_closes_mean"]:.3f} |')
 L+=['','原始60mm穿越可能把阈值附近抖动计为多次命令释放，因此另列50mm闭爪/60mm释放的完整命令周期：释放仍须越过60mm，但只有此前到过<50mm才重新计数。完整逐episode的两套时刻都在JSON内。主表保留用户指定60mm边界的原始统计，辅助列避免把短暂抖动解释为一次真正的任务放置；成功判据不受此离线统计影响。','', '| 模型 | block6平均最终[x,y] m | block7平均最终[x,y] m |','|---|---|---|']
 for pid,m in matrix['models'].items():
  p=m['final_xy_world_mean_m'];L.append(f'| {short[pid]} | [{p[0][0]:.6f}, {p[0][1]:.6f}] | [{p[1][0]:.6f}, {p[1][1]:.6f}] |')
 L+=['','| 模型 | 中途曾成功5/10/15mm | 成功后又被扰坏5/10/15mm |','|---|---|---|']
 for pid,m in matrix['models'].items():L.append(f'| {short[pid]} | '+ '/'.join(str(m['ever_stack'][str(mm)]) for mm in [5,10,15])+' | '+ '/'.join(str(m['later_disturbed'][str(mm)]) for mm in [5,10,15])+' |')
 L+=['','“中途成功”与“后来扰坏”各要求持续1秒，以10Hz记录离线计算，速度用块位姿差分估计；这是被动诊断，终态成绩仍使用真实PhysX线速度。扰坏统计表示曾成功之后曾持续失败，即使随后恢复也计入；不等于“中途成功数−终态成功数”。','',f'逐条两块最终世界xy、误差、成功、抓取和扰坏见 [完整CSV](replica/results/task3_episode_table.csv)；每次闭爪宽度及全部指标见 [矩阵JSON](replica/results/{args.matrix}/task3_analysis.json)。CSV中的A seed0在对比与矩阵各列一次，仅为呈现，分析分母不重复计数。','', '| 模型 | seed | 5/10/15mm成功数（分母7） |','|---|---:|---|']
 for pid in matrix['models']:
  for seed in [0,42,43,44,45,46]:
   rr=[r for r in matrix['episodes'] if r['policy_id']==pid and r['seed']==seed];L.append(f'| {short[pid]} | {seed} | '+ '/'.join(str(sum(r['final_status']['success_by_xy_mm'][str(mm)] for r in rr)) for mm in [5,10,15])+f'；实际完成{len(rr)}/7 |')
else:L+=['三模型矩阵未完成/未生成可用分析；不把计划或运行中任务记作成绩。']
L+=['','## 证据、复现与限制','',
f'- 验证了{len(verify["episodes"])}条完整210秒策略运行的132次请求、2100动作、种子、输入状态、chunk与执行轨迹逐项对齐；四路480×640RGB，policy_id逐条校验。',
'- 14份输入SHA、55条示范size/mtime未变；v005与Task1/2入口未改；没有NVIDIA telemetry进程。所有修改只在授权租用服务器tower_sim输出目录及本地isaac_sim_20261014内；未连接其它主机、未修改SSH配置、未使用密码、未提交git。',
'- 三模型并发调度总计≤4、每端口≤2，scheduler_events.jsonl和TASK3_VERIFICATION.json保留峰值证据。端口背后的模型和服务均未改动。',
'- 官方场景与完整scorer未知，副本6个基础块仍是运动学固定底座；本地成功与扰坏不能替代官方成绩/完整ODR。J7分段变化、长时外推和视觉细节仍是保真限制。',
'- 无模型训练；此任务完成的是控制器校准、专家验收和闭环评测。', '',
'精确复现命令与指标定义见 [README_TASK3](replica/README_TASK3.md)。配置见 [v006](replica/configs/v006_controller_creep.json)；验收见 [TASK3_VERIFICATION](replica/results/TASK3_VERIFICATION.json)，选择依据见 [task3_comparison](replica/results/task3_comparison.json)。代码、配置、轨迹、请求、汇总和日志随TASK3_DELIVERY_MANIFEST.json逐文件SHA256镜像。','', '本次矩阵的精确命令（相同tag为续跑；新重复实验须换tag）：','', '```bash','cd /root/autodl-tmp/tower_sim/replica',f'bash run.sh task3_matrix.py --config configs/{"v006_controller_creep.json" if selected=="v006" else "v005_response_filter.json"} --tag {args.matrix} --reuse-a task3_A_{selected}_s0','```']
(W/'REPORT_codex_3.md').write_text('\n'.join(L)+'\n');print('REPORT',len(L),'lines',csv_path)
