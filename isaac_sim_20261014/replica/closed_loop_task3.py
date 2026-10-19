"""Instrumented, request-only rendering runner; no demonstrations, no early success exit."""
import argparse,contextlib,hashlib,json,pathlib,sys,threading,time,uuid,os
from task3_runtime import add_options,app_config,frozen_config,perturbations,CAMS
ap=argparse.ArgumentParser();add_options(ap)
ap.add_argument('--config',default='configs/v005_response_filter.json');ap.add_argument('--scene',default='/root/autodl-tmp/tower_sim/reference/closed_loop/scenes/000046.json')
ap.add_argument('--tag',required=True);ap.add_argument('--port',type=int,default=18787);ap.add_argument('--dummy',action='store_true')
ap.add_argument('--seconds',type=float,default=210);ap.add_argument('--seed',type=int,default=0)
ap.add_argument('--video-fps',type=float,default=0,help='0 disables video; request mode repeats latest observation without extra rendering')
ap.add_argument('--video-mode',choices=['requests','fresh'],default='requests')
ap.add_argument('--compression',choices=['none','deflate'],default='deflate')
ap.add_argument('--expected-policy-id',default=None,help='Fail if the port points to a different policy')
args=ap.parse_args();assert 0<args.seconds<=210 and abs(args.seconds*10-round(args.seconds*10))<1e-7
assert 0<=args.video_fps<=10 and 0<=args.seed<2**32 and 1<=args.port<=65535
assert args.tag!='replica_A_final_s0_000046' and pathlib.Path(args.tag).name==args.tag
start_total=time.perf_counter()
from policy_slots import policy_slot,protect_gpu
protect_gpu(args.gpu)
slot=policy_slot(args.port,args.dummy);slot.__enter__()
from boot import SimulationApp
app=SimulationApp(app_config(args))
from replica_v006_env import Replica,W
from episode_metrics import EpisodeMetrics
import numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw
sys.path.insert(0,str(W/'reference/protocol'))
from tower_protocol import pack,unpack,sample_seed,MAX_BYTES
from websockets.sync.client import connect
from websockets.sync.server import serve
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
cfg=frozen_config(args.config);scene=json.loads(pathlib.Path(args.scene).read_text())
track=json.loads((W/'reference/protocol/task3-2_track_10hz.json').read_text())
def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def dump(name,value):
    p=out/name;tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(p)
def deny_demo(event,params):
    if event=='open' and params and isinstance(params[0],(str,bytes)):
        p=str(params[0]).lower()
        if '.hdf5' in p or '/tower_sim/data/' in p:raise PermissionError('demonstration_access_forbidden_in_closed_loop')
sys.addaudithook(deny_demo)
try:open(str(W/'data/audit_probe.hdf5'),'rb')
except PermissionError:pass
else:raise AssertionError('demonstration_guard_failed')
options=perturbations(args);options['legacy_images']=args.legacy_images
e=Replica(app,cfg,options);e.reset(scene)

def dummy(ws):
    ws.send(pack(dict(protocol='tower-infer-v1',type='metadata',policy_id='local-hold-dummy')))
    index=0;seed=0;hold=None
    for wire in ws:
        req=unpack(wire);base={k:req[k] for k in ['protocol','session_id','trial_id','request_id','policy_id']}
        if req['type']=='reset':
            seed=req['seed'];index=0;hold=None;ws.send(pack(dict(base,type='reset_ack')))
        elif req['type']=='infer':
            o=req['observation'];assert all(im.shape==(480,640,3) and im.dtype==np.uint8 for im in o['images'].values())
            if hold is None:hold=np.r_[o['joint_positions'][0],o['gripper_widths_m'][0],o['joint_positions'][1],o['gripper_widths_m'][1]].astype(np.float32)
            ws.send(pack(dict(base,type='infer_result',sample_index=index,sample_seed=sample_seed(seed,index),dt_s=.1,actions=np.tile(hold,(16,1)))))
            index+=1
@contextlib.contextmanager
def maybe_dummy():
    if not args.dummy:yield;return
    with serve(dummy,'127.0.0.1',args.port,compression='deflate',max_size=MAX_BYTES) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:yield
        finally:server.shutdown();thread.join(timeout=5)

def run():
    states=[e.state()];blocks=[e.blocks()];actions=[];requests=[];events=[];contacts=[]
    metrics=EpisodeMetrics(e.initial,states[0]);step=0;rid=0;session=str(uuid.uuid4());start=time.perf_counter();frame_count=0
    last_images=None;image_step=-1;writer=None;completed=False;error=None
    timing=dict(startup_s=start-start_total,physics_s=0.,render_observation_s=0.,render_video_extra_s=0.,video_encode_s=0.,policy_pack_s=0.,policy_send_s=0.,policy_wait_s=0.,policy_unpack_s=0.,diagnostics_s=0.,connect_reset_s=0.)
    if args.video_fps:writer=imageio.get_writer(str(out/'rollout.mp4'),fps=args.video_fps,codec='libx264',quality=6,macro_block_size=16,ffmpeg_log_level='error')
    def images(category):
        nonlocal last_images,image_step
        if image_step!=step:
            before=e.state();tic=time.perf_counter();last_images=e.images(args.warmup_frames if image_step<0 else args.render_frames)
            timing[category]+=time.perf_counter()-tic;image_step=step
            assert np.max(abs(e.state()-before))<1e-7,'render_advanced_physics'
            assert all(im.shape==(480,640,3) and im.dtype==np.uint8 for im in last_images.values())
        return last_images
    def request(kind,policy_id,**kw):
        nonlocal rid
        rid+=1;return dict(protocol='tower-infer-v1',session_id=session,trial_id='replica-'+out.name,request_id=str(rid),policy_id=policy_id,type=kind,**kw)
    try:
        with maybe_dummy():
            tic=time.perf_counter()
            with connect(f'ws://127.0.0.1:{args.port}',compression=None if args.compression=='none' else 'deflate',max_size=MAX_BYTES) as ws:
                md=unpack(ws.recv(timeout=180));pid=md['policy_id']
                if args.expected_policy_id is not None:assert pid==args.expected_policy_id,'policy_identity_mismatch'
                metadata=dict(scope='local replica, not official score',args=vars(args),config=cfg,scene_sha256=digest(args.scene),policy_id=pid,
                    track_sha256=digest(W/'reference/protocol/task3-2_track_10hz.json'),frozen_config_sha256=digest(args.config),
                    negotiated_extensions=[str(x) for x in ws.protocol.extensions],demonstration_access='denied by audit hook',
                    code_sha256={f:digest(f) for f in ['closed_loop_task3.py','replica_v006_env.py','task3_runtime.py','replica_fast_env.py','replica_env.py','runtime_options.py','perturbations.py','episode_metrics.py','policy_slots.py','boot.py']},
                    perturb_stage=e.perturb_stage_report,perturb_scene=e.perturb_scene_report)
                dump('config.json',metadata)
                ws.send(pack(request('reset',pid,seed=args.seed)));ack=unpack(ws.recv(timeout=180));assert ack['type']=='reset_ack'
                timing['connect_reset_s']+=time.perf_counter()-tic
                while step<round(args.seconds*10):
                    q=e.state();before_render=timing['render_observation_s'];im=images('render_observation_s')
                    obs=dict(schema=track['observation_schema'],step_index=step,sim_time_s=step/10,task_variant=track['variants'][0]['id'],instruction=track['variants'][0]['instruction'],joint_positions=np.stack([q[:7],q[8:15]]).astype(np.float32),gripper_widths_m=q[[7,15]].astype(np.float32),images=im)
                    req=request('infer',pid,observation=obs);t0=time.perf_counter();wire=pack(req);t1=time.perf_counter();ws.send(wire);t2=time.perf_counter();raw=ws.recv(timeout=track['inference_timeout_s']);t3=time.perf_counter();reply=unpack(raw);t4=time.perf_counter()
                    for key,dt in [('policy_pack_s',t1-t0),('policy_send_s',t2-t1),('policy_wait_s',t3-t2),('policy_unpack_s',t4-t3)]:timing[key]+=dt
                    index=len(requests);assert reply['type']=='infer_result' and reply['request_id']==req['request_id']
                    assert reply['sample_index']==index and reply['sample_seed']==sample_seed(args.seed,index) and reply['dt_s']==.1
                    chunk=reply['actions'];assert chunk.shape==(16,16) and np.isfinite(chunk).all()
                    assert (chunk>=np.array(track['action_lower'])-1e-6).all() and (chunk<=np.array(track['action_upper'])+1e-6).all()
                    rec=dict(step=step,input_state=q.tolist(),action_chunk=chunk.tolist(),sample_index=index,sample_seed=reply['sample_seed'],latency_s=t4-t0,
                        send_s=t2-t1,wait_s=t3-t2,wire_bytes=len(wire),render_s=timing['render_observation_s']-before_render,image_sha256={c:hashlib.sha256(im[c].tobytes()).hexdigest() for c in CAMS})
                    requests.append(rec)
                    with (out/'requests.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
                    for a in chunk:
                        if step>=round(args.seconds*10):break
                        tic=time.perf_counter();e.step(a,.1);timing['physics_s']+=time.perf_counter()-tic;step+=1
                        tic=time.perf_counter();q=e.state();b=e.blocks();cf=e.contact_forces();states.append(q);blocks.append(b);contacts.append(cf);actions.append(a.copy())
                        events.extend(metrics.update(step,a,b,cf));timing['diagnostics_s']+=time.perf_counter()-tic
                        if writer and step/10+1e-9>=(frame_count+1)/args.video_fps:
                            if args.video_mode=='fresh':images('render_video_extra_s')
                            tic=time.perf_counter();canvas=Image.new('RGB',(1280,992));draw=ImageDraw.Draw(canvas)
                            draw.text((8,8),f'Local replica | t={step/10:.1f}s | image t={image_step/10:.1f}s | {pid}',fill='white')
                            for i,c in enumerate(CAMS):canvas.paste(Image.fromarray(last_images[c]),((i%2)*640,32+(i//2)*480))
                            writer.append_data(np.asarray(canvas));frame_count+=1;timing['video_encode_s']+=time.perf_counter()-tic
                    progress=dict(sim_seconds=step/10,requests=len(requests),wall_s=time.perf_counter()-start,timing=timing,last_request=rec['latency_s'])
                    dump('progress.json',progress);print('FAST_PROGRESS',json.dumps(progress),flush=True)
                completed=True
    except Exception as exc:error=repr(exc);raise
    finally:
        if writer:
            tic=time.perf_counter();writer.close();timing['video_encode_s']+=time.perf_counter()-tic
        np.savez_compressed(out/'trajectory.npz',state=np.array(states),block_poses=np.array(blocks),actions=np.array(actions),contacts=np.array(contacts),time=np.arange(len(states))*.1)
        dump('requests.json',requests);dump('events.json',events)
        result=dict(completed=completed,error=error,sim_seconds=step/10,steps=step,requests=len(requests),video_frames=frame_count,wall_s=time.perf_counter()-start,
            total_wall_s=time.perf_counter()-start_total,timing=timing,dummy_interface_test_only=args.dummy,official_score=False,final_status=e.status(),
            judged_at_end_only=True,full_210s_evaluation=bool(completed and step==2100),demonstration_access_guard_passed=True,metrics=metrics.summary(e.blocks()))
        dump('summary.json',result);print('FAST_RESULT',json.dumps(result),flush=True)
try:run()
finally:app.close();slot.__exit__(None,None,None)
