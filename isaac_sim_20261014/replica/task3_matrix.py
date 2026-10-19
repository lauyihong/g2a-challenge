"""Up to four workers, two by default after observed render contention. Immutable resume manifest."""
import argparse,pathlib,json,hashlib,threading,concurrent.futures,subprocess,time,datetime,fcntl
R=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--tag',required=True);ap.add_argument('--reuse-a',required=True);ap.add_argument('--timeout',type=float,default=1200);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--max-wall-s',type=float,default=18000);args=ap.parse_args();assert 1<=args.workers<=4
from task3_runtime import frozen_config
frozen_config(args.config)
models=[('A',18787,'pi05v2_A_long_s42_20261013.final'),('G42hold',18788,'task32-pi05-G15000events-hold100-v1'),('G42',18789,'task32-pi05-G15000events-v1')]
scenes=['000021','000023','000032','000033','000040','000044','000046'];seeds=[0,42,43,44,45,46]
episodes=[dict(model=m,port=p,policy_id=pid,scene=e,seed=s) for s in seeds for e in scenes for m,p,pid in models]
batch=R/'results'/args.tag;batch.mkdir(exist_ok=True);lock=(batch/'batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
identity=dict(episodes=episodes,config=args.config,config_sha256=sha(args.config),reuse_a=args.reuse_a,code_sha256={n:sha(R/n) for n in ['task3_matrix.py','closed_loop_task3.py','replica_v006_env.py','replica_fast_env.py','task3_runtime.py','policy_slots.py','boot.py']},scene_sha256={e:sha(R.parent/'reference/closed_loop/scenes'/f'{e}.json') for e in scenes})
p=batch/'manifest.json'
if p.exists():assert json.loads(p.read_text())==identity,'Resume identity mismatch'
else:p.write_text(json.dumps(identity,indent=2))
reuse={}
for rr in json.loads((R/'results'/args.reuse_a/'aggregate.json').read_text())['episodes']:
 if not rr.get('summary',{}).get('full_210s_evaluation'):continue
 folder=pathlib.Path(rr['folder']);c=json.loads((folder/'config.json').read_text())
 assert c['frozen_config_sha256']==identity['config_sha256'] and c['policy_id']==models[0][2]
 reuse[(pathlib.Path(c['args']['scene']).stem,c['args']['seed'])]=folder
outcomes={};pending=list(enumerate(episodes));active={p:0 for _,p,_ in models};guard=threading.Condition();start=time.perf_counter()
def aggregate():
 rows=[outcomes[k] for k in sorted(outcomes)];data=dict(requested=len(episodes),finished=len(rows),completed_210s=sum(r.get('summary',{}).get('full_210s_evaluation',False) for r in rows),wall_this_invocation_s=time.perf_counter()-start,episodes=rows,limits=dict(total=4,per_port=2),active_per_port=active)
 tmp=batch/'aggregate.json.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(batch/'aggregate.json')
def worker(wid):
 gpu=[0,1,0,1][wid]
 while True:
  with guard:
   while True:
    if not pending or time.perf_counter()-start>=args.max_wall_s:return
    eligible=next((i for i,(_,r) in enumerate(pending) if active[r['port']]<2),None)
    if eligible is not None:break
    guard.wait(1)
   index,row=pending.pop(eligible);active[row['port']]+=1
   with (batch/'scheduler_events.jsonl').open('a') as f:f.write(json.dumps(dict(event='start',index=index,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),active=dict(active)))+'\n')
  try:
   prefix=f'{args.tag}__{row["model"]}_{row["scene"]}_s{row["seed"]}';folder=None;reused=False
   if row['model']=='A' and (row['scene'],row['seed']) in reuse:folder=reuse[(row['scene'],row['seed'])];reused=True
   if folder is None:
    for attempt in sorted((R/'results').glob(prefix+'__attempt*')):
     if (attempt/'summary.json').exists() and json.loads((attempt/'summary.json').read_text()).get('full_210s_evaluation'):folder=attempt;reused=True;break
   code=0;timed_out=False;cmd=None
   if folder is None:
    n=1
    while (R/'results'/f'{prefix}__attempt{n:03d}').exists() or (batch/f'{prefix}__attempt{n:03d}.log').exists():n+=1
    tag=f'{prefix}__attempt{n:03d}';folder=R/'results'/tag
    cmd=['bash','run.sh','closed_loop_task3.py','--config',args.config,'--tag',tag,'--scene',str(R.parent/'reference/closed_loop/scenes'/f'{row["scene"]}.json'),'--seed',str(row['seed']),'--port',str(row['port']),'--expected-policy-id',row['policy_id'],'--gpu',str(gpu),'--seconds','210','--video-fps','0']
    with (batch/f'{tag}.log').open('w') as log:
     try:code=subprocess.run(cmd,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout).returncode
     except subprocess.TimeoutExpired:code=-1;timed_out=True;log.write('\nMATRIX_TIMEOUT\n')
   s=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else {}
   if not s.get('full_210s_evaluation') and folder.exists():
    (folder/'ABORTED.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=code,timed_out=timed_out,reason='Incomplete attempt preserved; excluded from completed 210s denominator.'),indent=2))
   result=dict(**row,folder=str(folder),summary=s,reused=reused,returncode=code,timed_out=timed_out,command=cmd,gpu=gpu)
   with guard:outcomes[index]=result;print('MATRIX',index,row['model'],row['scene'],row['seed'],s.get('completed'),flush=True)
  finally:
   with guard:
    active[row['port']]-=1
    with (batch/'scheduler_events.jsonl').open('a') as f:f.write(json.dumps(dict(event='end',index=index,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),active=dict(active)))+'\n')
    aggregate();guard.notify_all()
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
 for f in [pool.submit(worker,i) for i in range(args.workers)]:f.result()
aggregate()
(batch/'finished.json').write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),wall_s=time.perf_counter()-start),indent=2))
if len(outcomes)<len(episodes) or any(not r.get('summary',{}).get('full_210s_evaluation') for r in outcomes.values()):raise SystemExit(1)
