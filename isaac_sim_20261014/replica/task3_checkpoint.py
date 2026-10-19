"""Small local mirror checkpoint, explicitly not the final delivery."""
import pathlib,tarfile,json,datetime
R=pathlib.Path(__file__).resolve().parent;W=R.parent
files=[W/'PROGRESS.md']
files += [p for p in R.iterdir() if p.is_file() and (p.name.startswith('task3') or p.name in ['closed_loop_task3.py','replay_task3.py','batch_task3.py','replica_v006_env.py','README_TASK3.md'])]
files += list((R/'configs').glob('v006_*.json'))+[R/'configs/task3_frozen.json']
files += [p for p in (R/'results').glob('task3*.json') if p.is_file()]
files += [R/'results/TASK3_VERIFICATION.json']
for name in ['task3_A_v005_s0','task3_A_v006_s0','task3_matrix']:
 files += [p for n in ['aggregate.json','manifest.json','task3_analysis.json'] if (p:=R/'results'/name/n).is_file()]
for name in ['task3_expert_v006','task3_hold_v005','task3_hold_candidate002','task3_figures']:
 files += [p for p in (R/'results'/name).glob('*') if p.is_file()]
marker=W/'TASK3_CHECKPOINT.json';marker.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),final_delivery=False,scope='Source, configs, calibration evidence, progress; closed-loop matrix may still be running.'),indent=2));files.append(marker)
with tarfile.open(W/'task3_checkpoint.tar.gz','w:gz') as tar:
 for p in sorted(set(files)):tar.add(p,arcname=str(p.relative_to(W)),recursive=False)
print('Checkpoint',len(set(files)),(W/'task3_checkpoint.tar.gz').stat().st_size)
