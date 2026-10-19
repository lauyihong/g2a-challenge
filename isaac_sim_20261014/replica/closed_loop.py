"""210 s local-only tower-infer-v1 runner. Never reads demonstrations or exits on early success."""
import argparse,json,pathlib,sys,hashlib,time,uuid,contextlib,threading
ap=argparse.ArgumentParser();ap.add_argument('--config',default='configs/v005_response_filter.json');ap.add_argument('--scene',default='/root/autodl-tmp/tower_sim/reference/closed_loop/scenes/000046.json');ap.add_argument('--tag',required=True);ap.add_argument('--port',type=int,default=18787);ap.add_argument('--dummy',action='store_true');ap.add_argument('--seconds',type=float,default=210);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--render-frames',type=int,default=4);ap.add_argument('--video-fps',type=int,choices=[1,2,5],default=5);args=ap.parse_args()
assert 0<args.seconds<=210 and abs(args.seconds*10-round(args.seconds*10))<1e-7
from boot import SimulationApp
app=SimulationApp({'headless':True,'multi_gpu':False,'renderer':'PathTracing','samples_per_pixel_per_frame':64})
from replica_env import Replica,W
import numpy as np,imageio.v2 as imageio
from PIL import Image,ImageDraw
sys.path.insert(0,str(W/'reference/protocol'))
from tower_protocol import pack,unpack,sample_seed,MAX_BYTES
from websockets.sync.client import connect
from websockets.sync.server import serve
CAMS=['left_back_camera','right_front_camera','left_wrist_camera','back_wrist_camera']
track=json.loads((W/'reference/protocol/task3-2_track_10hz.json').read_text());cfg=json.loads(pathlib.Path(args.config).read_text());scene=json.loads(pathlib.Path(args.scene).read_text())
out=W/'replica/results'/args.tag;out.mkdir(exist_ok=False)
def digest(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def deny_demo(event,params):
 if event=='open' and params and isinstance(params[0],(str,bytes)):
  p=str(params[0]).lower()
  if '.hdf5' in p or '/tower_sim/data/' in p:raise PermissionError('demonstration_access_forbidden_in_closed_loop')
sys.addaudithook(deny_demo)
try:open(str(W/'data/audit_probe.hdf5'),'rb')
except PermissionError:pass
else:raise AssertionError('demonstration_guard_failed')
e=Replica(app,cfg);e.reset(scene)

def dummy(ws):
 ws.send(pack({'protocol':'tower-infer-v1','type':'metadata','policy_id':'local-hold-dummy'}))
 index=0;seed=0;hold=None
 for wire in ws:
  req=unpack(wire);base={k:req[k] for k in ['protocol','session_id','trial_id','request_id','policy_id']}
  if req['type']=='reset':
   seed=req['seed'];index=0;hold=None;ws.send(pack(dict(base,type='reset_ack')))
  elif req['type']=='infer':
   obs=req['observation'];assert set(obs['images'])==set(CAMS)
   assert obs['joint_positions'].shape==(2,7) and obs['gripper_widths_m'].shape==(2,)
   assert all(im.shape==(480,640,3) and im.dtype==np.uint8 for im in obs['images'].values())
   if hold is None:hold=np.r_[obs['joint_positions'][0],obs['gripper_widths_m'][0],obs['joint_positions'][1],obs['gripper_widths_m'][1]].astype(np.float32)
   ws.send(pack(dict(base,type='infer_result',sample_index=index,sample_seed=sample_seed(seed,index),dt_s=.1,actions=np.tile(hold,(16,1)))))
   index+=1
  else:raise ValueError('unsupported_request')

@contextlib.contextmanager
def maybe_dummy():
 if args.dummy:
  with serve(dummy,'127.0.0.1',args.port,compression=None,max_size=MAX_BYTES) as server:
   thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
   try:yield
   finally:server.shutdown();thread.join(timeout=5)
 else:yield

def run():
 states=[e.state()];blocks=[e.blocks()];actions=[];requests=[];events=[];step=0;index=0;rid=0;session=str(uuid.uuid4());start=time.monotonic();frame_count=0;last_images=None;image_step=-1
 writer=imageio.get_writer(str(out/'rollout.mp4'),fps=args.video_fps,codec='libx264',quality=7,macro_block_size=16,ffmpeg_log_level='error')
 def images():
  nonlocal last_images,image_step
  if image_step!=step:
   before=e.state().copy();last_images=e.images(render_frames=48 if image_step<0 else args.render_frames);image_step=step
   assert np.max(abs(e.state()-before))<1e-7,'render_advanced_physics'
  return last_images
 def request(kind,policy_id,**kw):
  nonlocal rid
  rid+=1;return dict(protocol='tower-infer-v1',session_id=session,trial_id='replica-'+out.name,request_id=str(rid),policy_id=policy_id,type=kind,**kw)
 completed=False;error=None
 try:
  with maybe_dummy():
   with connect(f'ws://127.0.0.1:{args.port}',compression=None,max_size=MAX_BYTES) as ws:
    md=unpack(ws.recv(timeout=180));pid=md['policy_id']
    metadata={'scope':'local replica; not official score','config':cfg,'scene_sha256':digest(args.scene),'policy_id':pid,'dummy':args.dummy,'seed':args.seed,'seconds':args.seconds,'action_hz':10,'chunk':16,'video_fps':args.video_fps,'render_frames':args.render_frames,'demonstration_access':'denied by audit hook','code_sha256':{f:digest(f) for f in ['closed_loop.py','replica_env.py','boot.py']},'track_sha256':digest(W/'reference/protocol/task3-2_track_10hz.json')}
    (out/'config.json').write_text(json.dumps(metadata,indent=2))
    req=request('reset',pid,seed=args.seed);ws.send(pack(req));ack=unpack(ws.recv(timeout=180));assert ack['type']=='reset_ack'
    while step<round(args.seconds*10):
     q=e.state();im=images();obs=dict(schema=track['observation_schema'],step_index=step,sim_time_s=step/10,task_variant=track['variants'][0]['id'],instruction=track['variants'][0]['instruction'],joint_positions=np.stack([q[:7],q[8:15]]).astype(np.float32),gripper_widths_m=q[[7,15]].astype(np.float32),images=im)
     req=request('infer',pid,observation=obs);tic=time.monotonic();ws.send(pack(req));reply=unpack(ws.recv(timeout=track['inference_timeout_s']))
     assert reply['type']=='infer_result' and reply['request_id']==req['request_id']
     assert reply['sample_index']==index and reply['sample_seed']==sample_seed(args.seed,index) and reply['dt_s']==.1
     chunk=reply['actions'];assert chunk.shape==(16,16) and np.isfinite(chunk).all();assert (chunk>=np.array(track['action_lower'])-1e-6).all() and (chunk<=np.array(track['action_upper'])+1e-6).all()
     requests.append({'step':step,'input_state':q.tolist(),'action_chunk':chunk.tolist(),'sample_index':index,'sample_seed':reply['sample_seed'],'latency_s':time.monotonic()-tic,'image_sha256':{c:hashlib.sha256(im[c].tobytes()).hexdigest() for c in CAMS}});index+=1
     for a in chunk:
      if step>=round(args.seconds*10):break
      e.step(a,.1);step+=1;states.append(e.state());blocks.append(e.blocks());actions.append(a.copy());events.append({'step':step,**e.status()})
      if step%(10//args.video_fps)==0:
       im=images();canvas=Image.new('RGB',(1280,992));draw=ImageDraw.Draw(canvas);draw.text((8,8),f'Isaac replica | {pid} | t={step/10:.1f}s | local diagnostic, not official',fill='white')
       for i,c in enumerate(CAMS):canvas.paste(Image.fromarray(im[c]),((i%2)*640,32+(i//2)*480))
       writer.append_data(np.asarray(canvas));frame_count+=1
      if step%100==0:print('CLOSED_LOOP_PROGRESS',step/10,'seconds',frame_count,'video_frames',flush=True)
    completed=True
 except Exception as exc:error=repr(exc);raise
 finally:
  writer.close();np.savez_compressed(out/'trajectory.npz',state=np.array(states),block_poses=np.array(blocks),actions=np.array(actions),time=np.arange(len(states))*.1)
  (out/'requests.json').write_text(json.dumps(requests));(out/'events.json').write_text(json.dumps(events))
  result={'completed':completed,'error':error,'sim_seconds':step/10,'steps':step,'requests':len(requests),'video_frames':frame_count,'wall_s':time.monotonic()-start,'dummy_interface_test_only':args.dummy,'official_score':False,'final_status':e.status(),'judged_at_end_only':True,'demonstration_access_guard_passed':True}
  (out/'summary.json').write_text(json.dumps(result,indent=2));print('CLOSED_LOOP_RESULT',json.dumps(result),flush=True)
try:run()
finally:app.close()
