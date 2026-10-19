"""Compact progress/evidence tables without printing large per-frame arrays."""
import json,pathlib,statistics,sys
R=pathlib.Path('/root/autodl-tmp/tower_sim/replica/results')
def load(p):return json.loads(p.read_text())
out={'rendering':{},'rollouts':{},'m4':{},'batch':{}}
for variant in ['pt16','pt64','rt']:
 p=R/('task2_accept_pt64_separate' if variant=='pt64' else f'task2_accept_{variant}')/'summary.json'
 if p.exists():
  rows=load(p);times=[t for r in rows for t in r['timing']['request_render_s']]
  out['rendering'][variant]=dict(count=len(rows),complete=sum(r['completed_replay'] for r in rows),success5=sum(r['final_status']['success_by_xy_mm']['5'] for r in rows),
    grasp_both=sum(all(r['grasp_success_each']) for r in rows),cameras={c:{k:statistics.mean(r['cameras'][c][k] for r in rows) for k in ['ssim','mae']} for c in rows[0]['cameras']},
    render_mean_s=statistics.mean(times),render_max_s=max(times),physics_wall_s=sum(r['timing']['physics_s'] for r in rows),
    episodes=[dict(scene=r['scene'],xy_mm=r['final_status']['xy_error_mm'],rmse=r['joint_rmse_rad']) for r in rows])
for name in ['task2_A_210_fast','task2_video_fresh','task2_video_requests','task2_no_video']:
 p=R/name/'summary.json'
 if p.exists():out['rollouts'][name]=load(p)
 else:
  p=R/name/'progress.json'
  if p.exists():out['rollouts'][name]=load(p)
for name in ['mass','friction','layout','layer','lighting']:
 p=R/f'task2_m4_{name}'/'summary.json'
 if p.exists():
  x=load(p)[0];out['m4'][name]=dict(stage=x['perturb_stage'],layers=x['perturb_scene']['layers'],options=x['perturb_scene']['options'],sim_s=x['timing']['sim_s'])
p=R/'task2_batch_dummy/aggregate.json'
if p.exists():
 x=load(p);out['batch']={k:v for k,v in x.items() if k!='episodes'}
 out['batch']['episodes']=[dict(folder=y['folder'],skipped=y['skipped_finished'],completed=y['summary'].get('completed'),total_wall_s=y['summary'].get('total_wall_s')) for y in x['episodes']]
(R/'TASK2_SUMMARY.json').write_text(json.dumps(out,indent=2))
if '--brief' in sys.argv:
 brief=dict(rendering={k:{n:v[n] for n in ['count','complete','success5','render_mean_s']} for k,v in out['rendering'].items()},
  rollouts={k:{n:v.get(n) for n in ['completed','sim_seconds','total_wall_s','timing']} for k,v in out['rollouts'].items()},batch=out['batch'])
 print(json.dumps(brief,indent=2))
else:print(json.dumps(out,indent=2))
