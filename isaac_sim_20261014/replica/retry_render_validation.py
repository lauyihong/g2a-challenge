"""One process per expert episode, matching the batch runner's isolation boundary."""
import json,pathlib,shutil,subprocess,time
ROOT=pathlib.Path(__file__).resolve().parent;R=ROOT/'results'
ids=['000023','000021','000032','000033','000040','000044','000046']
group=R/'task2_accept_pt64_separate';group.mkdir(exist_ok=False);start=time.perf_counter();rows=[];attempts=[]
for eid in ids:
 tag='task2_pt64_separate_'+eid;folder=R/tag
 cmd=['bash','run.sh','benchmark_render.py','--gpu','1','--tag',tag,'--episodes',eid,'--replay','--spp','64','--render-frames','2','--warmup-frames','12','--capture-mode','sync']
 timed_out=False
 with (R/(tag+'.log')).open('w') as f:
  try:proc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=300);returncode=proc.returncode
  except subprocess.TimeoutExpired:timed_out=True;returncode=-1
 rec=dict(scene=eid,tag=tag,returncode=returncode,timed_out=timed_out);attempts.append(rec)
 (group/'attempts.json').write_text(json.dumps(attempts,indent=2))
 if returncode!=0:raise RuntimeError('Expert diagnostic failed: '+json.dumps(rec))
 row=json.loads((folder/'summary.json').read_text())[0];assert row['completed_replay'];rows.append(row)
 shutil.copy2(folder/f'{eid}.npz',group/f'{eid}.npz')
 if eid=='000046':
  for p in folder.glob('*camera.png'):shutil.copy2(p,group/p.name)
 (group/'summary.json').write_text(json.dumps(sorted(rows,key=lambda x:x['scene']),indent=2))
 print('ISOLATED_REPLAY',eid,row['final_status'],flush=True)
(group/'runtime.json').write_text(json.dumps(dict(total_wall_s=time.perf_counter()-start,processes=7),indent=2))
