"""Resumable local batch launcher. Run with ordinary Python, not inside SimulationApp."""
import argparse,concurrent.futures,datetime,fcntl,hashlib,json,os,pathlib,subprocess,threading,time
from task3_runtime import add_options,validate
from policy_slots import protected_active,protect_gpu
ROOT=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();add_options(ap)
ap.add_argument('--config',default='configs/v005_response_filter.json');ap.add_argument('--episodes',required=True,help='JSON list of {scene: frozen scene ID or path, seed: integer}')
ap.add_argument('--tag',required=True);ap.add_argument('--port',type=int,default=18787);ap.add_argument('--workers',type=int,default=1)
ap.add_argument('--gpus',default='1',help='Comma-separated physical GPU IDs, round robin per worker')
ap.add_argument('--dummy',action='store_true');ap.add_argument('--seconds',type=float,default=210)
ap.add_argument('--video-fps',type=float,default=0);ap.add_argument('--video-mode',choices=['requests','fresh'],default='requests')
ap.add_argument('--compression',choices=['none','deflate'],default='deflate')
ap.add_argument('--expected-policy-id',default=None)
ap.add_argument('--episode-timeout-s',type=float,default=900,help='Wall deadline per child, including startup; timed-out attempts remain resumable')
args=ap.parse_args();validate(args);assert args.workers>=1
assert args.episode_timeout_s>0
assert pathlib.Path(args.tag).name==args.tag and args.tag!='replica_A_final_s0_000046'
gpus=list(map(int,args.gpus.split(',')));assert gpus and all(g in [0,1] for g in gpus)
for g in gpus:protect_gpu(g)
if not args.dummy and args.workers>(1 if protected_active() else 2):raise ValueError('Real-policy worker limit: 1 while protected episode active; 2 afterwards')
episodes=json.loads(pathlib.Path(args.episodes).read_text());assert episodes
for row in episodes:
    scene=pathlib.Path(str(row['scene']))
    if scene.suffix!='.json':scene=ROOT.parent/'reference/closed_loop/scenes'/f'{int(row["scene"]):06d}.json'
    row['scene']=str(scene.resolve());row['seed']=int(row['seed']);assert scene.is_file()
assert len({(r['scene'],r['seed']) for r in episodes})==len(episodes),'Duplicate (scene,seed)'
batch=ROOT/'results'/args.tag;batch.mkdir(exist_ok=True)
lock=(batch/'batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
settings={k:v for k,v in vars(args).items() if k not in ['workers','gpus','gpu','episodes','episode_timeout_s']}
identity=dict(config_sha256=hashlib.sha256(pathlib.Path(args.config).read_bytes()).hexdigest(),settings=settings,episodes=episodes,scene_hashes={r['scene']:hashlib.sha256(pathlib.Path(r['scene']).read_bytes()).hexdigest() for r in episodes},
    code_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/n for n in ['closed_loop_task3.py','replica_v006_env.py','replica_fast_env.py','task3_runtime.py','runtime_options.py','perturbations.py','episode_metrics.py','policy_slots.py','boot.py']]})
manifest=batch/'manifest.json'
if manifest.exists():assert json.loads(manifest.read_text())==identity,'Resume configuration/code/scene mismatch; use a new tag'
else:manifest.write_text(json.dumps(identity,indent=2))
guard=threading.Lock();outcomes={};pending=list(enumerate(episodes));start=time.perf_counter()
def aggregate():
    rows=[outcomes[i] for i in sorted(outcomes)];valid=[r['summary'] for r in rows if r.get('summary',{}).get('full_210s_evaluation')]
    data=dict(requested=len(episodes),finished=len(rows),completed_210s=len(valid),incomplete_or_failed=len(rows)-len(valid),
        success_at_210s={str(mm):dict(count=sum(s['final_status']['success_by_xy_mm'][str(mm)] for s in valid),denominator_completed=len(valid),denominator_requested=len(episodes),
            rate_completed=sum(s['final_status']['success_by_xy_mm'][str(mm)] for s in valid)/len(valid) if valid else None,
            rate_requested=sum(s['final_status']['success_by_xy_mm'][str(mm)] for s in valid)/len(episodes)) for mm in [5,10,15]},
        both_blocks_grasped=sum(s['metrics']['both_blocks_grasped'] for s in valid),
        gripper_closes_after_second_release=sum(s['metrics']['gripper_closes_after_second_release'] for s in valid),
        episodes_non_target_moved_over_10mm=sum(bool(s['metrics']['non_target_blocks_moved_over_10mm']) for s in valid),
        wall_this_invocation_s=time.perf_counter()-start,official_score=False,episodes=rows)
    tmp=batch/'aggregate.json.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(batch/'aggregate.json')
def worker(wid):
    gpu=gpus[wid%len(gpus)]
    while True:
        with guard:
            if not pending:return
            index,row=pending.pop(0)
        prefix=f'{args.tag}__{index:04d}_{pathlib.Path(row["scene"]).stem}_s{row["seed"]}'
        attempts=sorted((ROOT/'results').glob(prefix+'__attempt*'))
        finished=None
        for folder in attempts:
            p=folder/'summary.json'
            if p.exists():
                s=json.loads(p.read_text())
                if s.get('completed') and s.get('sim_seconds')==args.seconds:finished=(folder,s);break
        if finished:
            folder,s=finished;record=dict(**row,folder=str(folder),skipped_finished=True,summary=s)
        else:
            attempt=1
            while (ROOT/'results'/f'{prefix}__attempt{attempt:03d}').exists() or (batch/f'{prefix}__attempt{attempt:03d}.log').exists():attempt+=1
            tag=f'{prefix}__attempt{attempt:03d}';folder=ROOT/'results'/tag
            cmd=['bash','run.sh','closed_loop_task3.py','--tag',tag,'--scene',row['scene'],'--seed',str(row['seed']),'--gpu',str(gpu)]
            for key in ['config','port','seconds','renderer','spp','render_frames','warmup_frames','capture_mode','video_fps','video_mode','compression','mass_scale','friction_scale','layout_shift_mm','layout_yaw_deg','layer_shift_mm','layer_yaw_deg','light_scale','light_color','perturb_seed']:
                value=getattr(args,key)
                if key=='port' and args.dummy:value=args.port+wid
                cmd+=['--'+key.replace('_','-')]+list(map(str,value if isinstance(value,list) else [value]))
            for key in ['dummy','viewport','legacy_images']:
                if getattr(args,key):cmd+=['--'+key.replace('_','-')]
            if args.expected_policy_id:cmd+=['--expected-policy-id',args.expected_policy_id]
            protect_gpu(gpu)
            timed_out=False
            with (batch/(tag+'.log')).open('w') as log:
                try:proc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=args.episode_timeout_s);returncode=proc.returncode
                except subprocess.TimeoutExpired:
                    timed_out=True;returncode=-1;log.write('\nBATCH_CHILD_WALL_TIMEOUT\n')
            p=folder/'summary.json';s=json.loads(p.read_text()) if p.exists() else {}
            record=dict(**row,folder=str(folder),skipped_finished=False,returncode=returncode,timed_out=timed_out,command=cmd,summary=s)
        with guard:outcomes[index]=record;aggregate()
        print('BATCH_EPISODE',index,record.get('skipped_finished'),record['summary'].get('completed'),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
    for future in [pool.submit(worker,i) for i in range(args.workers)]:future.result()
aggregate()
with (batch/'invocations.jsonl').open('a') as f:
    f.write(json.dumps(dict(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),wall_s=time.perf_counter()-start,
        workers=args.workers,gpus=gpus,finished=len(outcomes),skipped=sum(r['skipped_finished'] for r in outcomes.values()),
        completed=sum(bool(r.get('summary',{}).get('completed')) for r in outcomes.values())))+'\n')
if any(not r.get('summary',{}).get('completed') or r.get('timed_out') for r in outcomes.values()):raise SystemExit(1)
