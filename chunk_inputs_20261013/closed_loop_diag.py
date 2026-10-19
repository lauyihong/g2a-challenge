"""Closed-loop diagnostic rollout against a diag_server variant. Frozen proxy scene46, official track prompt.

Same loop, rules and metrics as pi05_train_prompt_20261013/run_study.py; only the endpoint differs.
Local proxy, single development scene: not an official result and not a success rate.
"""
import os
os.environ.setdefault('MUJOCO_GL','osmesa');os.environ.setdefault('LP_NUM_THREADS','8');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import sys,json,hashlib,time,asyncio,uuid,argparse,subprocess
import numpy as np
from PIL import Image,ImageDraw
B=Path('/nvme4/tower-challenge-training');E=B/'evaluation';S=E/'simulation';P=Path(__file__).resolve().parent
sys.path.insert(0,str(S));from env import Env,CAMS
sys.path.insert(0,str(E/'policy_only_20261012'));from rollout import fingerprint,deny_demonstrations
sys.path.insert(0,str(B/'closed_loop_20261012/official'));from tower_protocol import pack,unpack,sample_seed,MAX_BYTES
from websockets.asyncio.client import connect
TRACK=B/'closed_loop_20261012/task3-2_track_10hz.json';PROTOCOL=E/'policy_only_20261012/PROTOCOL.json';SCENE=E/'policy_only_20261012/scene46.json';STEPS=2100
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def check_sources():
 for f in json.loads(PROTOCOL.read_text())['environment_files']:assert sha(f['path'])==f['sha256'],f['path']
def grip_center(e):return (e.d.body('back_gripper_link1').xpos+e.d.body('back_gripper_link2').xpos)/2
async def run(tag,port):
 check_sources();initial=json.loads(SCENE.read_text());track=json.loads(TRACK.read_text());out=P/'closed_loop'/tag;out.mkdir(parents=True,exist_ok=False)
 sys.addaudithook(deny_demonstrations)
 e=Env();e.reset(initial['qpos'],initial['block_poses']);frozen=fingerprint(e.m)
 states=[e.state()];blocks=[e.blocks()];centers=[grip_center(e).copy()];actions=[];events=[];requests=[]
 held_streak=np.zeros(2,int);held_max=np.zeros(2,int);first_bilateral=None;first_grasp=None;first_close=None;stable=0;success=False;step=0;idx=0;wall=time.monotonic();b0=e.blocks().copy()
 writer=subprocess.Popen(['/usr/local/bin/ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x544','-r','5','-i','-','-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'rollout.mp4')],stdin=subprocess.PIPE)
 try:
  async with connect(f'ws://127.0.0.1:{port}',compression=None,max_size=MAX_BYTES,ping_timeout=None) as ws:
   md=unpack(await ws.recv());assert md['policy_id'].endswith('-'+tag),md['policy_id']
   write(out/'config.json',dict(scope='diagnostic closed loop; local proxy scene46; NOT official; NOT a submission candidate',variant=tag,port=port,scene=str(SCENE),scene_sha256=sha(SCENE),instruction=track['variants'][0]['instruction'],base_seed=42,seconds=STEPS/10,action_hz=10,chunk=16,full_fingerprint=frozen,policy_metadata=md,environment_files=json.loads(PROTOCOL.read_text())['environment_files'],demonstration_access='blocked in rollout; policy receives only the standard current observation'))
   sid=str(uuid.uuid4());rid=0
   def req(typ,**kw):
    nonlocal rid
    rid+=1;return dict(protocol='tower-infer-v1',session_id=sid,trial_id='statefix-'+tag,request_id=f'{sid}-{rid}',policy_id=md['policy_id'],type=typ,**kw)
   r=req('reset',seed=42);await ws.send(pack(r));ack=unpack(await ws.recv());assert ack['type']=='reset_ack'
   while step<STEPS:
    obs=e.observation(step,track);r=req('infer',observation=obs);tic=time.monotonic();await ws.send(pack(r));reply=unpack(await asyncio.wait_for(ws.recv(),600))
    assert reply['type']=='infer_result',reply
    assert reply['sample_index']==idx and reply['sample_seed']==sample_seed(42,idx) and reply['dt_s']==.1
    chunk=reply['actions'];assert chunk.shape==(16,16) and np.isfinite(chunk).all()
    assert (chunk>=np.array(track['action_lower'])).all() and (chunk<=np.array(track['action_upper'])).all()
    record=dict(step=step,input_state=e.state().tolist(),action_chunk=chunk.tolist(),sample_index=idx,sample_seed=reply['sample_seed'],latency_s=time.monotonic()-tic,image_sha256={c:hashlib.sha256(obs['images'][c].tobytes()).hexdigest() for c in CAMS})
    requests.append(record);idx+=1
    with (out/'requests.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    for a in chunk:
     if step>=STEPS:break
     e.step(a);step+=1;assert fingerprint(e.m)==frozen
     q=e.state();b=e.blocks();st=e.status();lift=b[6:,2]-b0[6:,2]
     bilateral=np.array([{'back_gripper_link1','back_gripper_link2'}<=set(c) for c in st['finger_contacts']])
     held=bilateral&(lift>.02);held_streak=np.where(held,held_streak+1,0);held_max=np.maximum(held_max,held_streak)
     if bilateral.any() and first_bilateral is None:first_bilateral=step/10
     if (held_streak>=5).any() and first_grasp is None:first_grasp=step/10
     if q[15]<.06 and first_close is None:first_close=step/10
     stable=stable+1 if st['success_candidate'] and not any(st['finger_contacts']) else 0;success=stable>=10
     states.append(q);blocks.append(b);actions.append(a.copy());centers.append(grip_center(e).copy());events.append(dict(step=step,**st,held_streak_steps=held_streak.tolist()))
     if step%2==0:
      canvas=Image.new('RGB',(1280,544));canvas.paste(Image.fromarray(e.image('left_back_camera')),(0,64));canvas.paste(Image.fromarray(e.image('back_wrist_camera')),(640,64));d=ImageDraw.Draw(canvas)
      d.text((12,10),f'PI05 FROZEN + STATE PREPROCESSING [{tag}] DIAGNOSTIC / t={step/10:.1f}s / seed42 / chunk16',fill='white')
      d.text((12,31),f'held_lift_streak={held_max.max()/10:.1f}s | grasp_pass={bool((held_max>=5).any())} | local proxy NOT official',fill='white')
      writer.stdin.write(np.asarray(canvas).tobytes())
     if step%100==0:print('PROGRESS',json.dumps(dict(id=tag,time_s=step/10,grasp_pass=bool((held_max>=5).any()),max_lift_mm=(np.max(np.array(blocks)[:,6:,2]-b0[6:,2],axis=0)*1000).tolist())),flush=True)
     if success:break
    if success:break
 finally:
  writer.stdin.close();assert writer.wait()==0;e.close()
 np.savez_compressed(out/'trajectory.npz',state=np.array(states),block_poses=np.array(blocks),actions=np.array(actions),gripper_reference=np.array(centers),time=np.arange(len(states))*.1)
 write(out/'events.json',events);write(out/'requests.json',requests)
 b=np.array(blocks);centers=np.array(centers);q=np.array(states);distance=np.linalg.norm(centers[:,None,:]-b[:,6:,:3],axis=2).min(axis=1)
 reversals=[];cancel=[]
 for prev,new in zip(requests,requests[1:]):
  if new['step']<200:continue
  p=np.array(prev['action_chunk'])[:,8:15];n=np.array(new['action_chunk'])[:,8:15];v=p[-1]-p[0];jump=n[0]-p[-1];den=float(v@v)
  if den>1e-12:reversals.append(float(v@jump)<0);cancel.append(-float(v@jump)/den)
 tail=centers[min(200,len(centers)-1):];path=float(np.linalg.norm(np.diff(tail,axis=0),axis=1).sum());net=float(np.linalg.norm(tail[-1]-tail[0]))
 result=dict(id=tag,seconds=step/10,grasp_pass=bool((held_max>=5).any()),task_success=success,first_bilateral_s=first_bilateral,first_valid_grasp_s=first_grasp,first_close_s=first_close,max_contiguous_held_lift_s=(held_max/10).tolist(),max_lift_mm=(np.max(b[:,6:,2]-b0[6:,2],axis=0)*1000).tolist(),placed_near_target_final=events[-1]['placed_near_target'],closest_gripper_reference_to_block_cm=float(distance.min()*100),final_gripper_reference_to_block_cm=float(distance[-1]*100),reverse_boundary_fraction_after20=float(np.mean(reversals)) if reversals else None,median_progress_undone_after20=float(np.median(cancel)) if cancel else None,gripper_reference_path_after20_m=path,gripper_reference_net_after20_m=net,fallen=any(s['fallen'] for s in events),requests=len(requests),wall_seconds=time.monotonic()-wall,environment_unchanged=True,valid_for_official_score=False,submission_candidate=False)
 if tag=='none':
  ref=np.load(P/'inputs/official_prompt.npz')['chunks'];mine=np.array([r['action_chunk'] for r in requests],dtype=np.float32);result['identical_to_pi05_osmesa_v1']=bool(mine.shape==ref.shape and (mine==ref).all())
 write(out/'summary.json',result);check_sources();print('COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--port',type=int,required=True);a=ap.parse_args();asyncio.run(run(a.tag,a.port))
