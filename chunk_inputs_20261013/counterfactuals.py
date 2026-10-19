"""Steps 3-4: frozen pi05 full step1750, offline single-request probes. One GPU, batch 1, no training.

Gate: recompute every logged closed-loop chunk from the step-1 archives with the logged sample seeds.
Step 3: adjacent-chunk consistency on recorded demonstration inputs (validation split, teacher forced).
Step 4: at closed-loop chunk boundaries change one input at a time and measure the new chunk.
Offline diagnostic only: demonstrations are read here for analysis, never by a rollout.
"""
import os
os.environ.setdefault('OPENPI_DATA_HOME','/nvme4/tower-challenge-training/comparison/openpi-cache')
import sys,json,pathlib,hashlib,time
import numpy as np
from PIL import Image
B=pathlib.Path('/nvme4/tower-challenge-training');C=B/'comparison';P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(B));sys.path.insert(0,str(B/'closed_loop_20261012/official'))
from tower_protocol import sample_seed
from pi05_full_policy import FullPredictor,jax
TRACK=json.loads((B/'closed_loop_20261012/task3-2_track_10hz.json').read_text());LO,HI=(np.asarray(TRACK[k],dtype='<f4') for k in ['action_lower','action_upper'])
OFFICIAL=TRACK['variants'][0]['instruction'];TRAIN='Transfer 2 aligned single blocks onto the destination foundation, keeping their centers vertically aligned.'
PROMPTS=dict(official_prompt=OFFICIAL,train_prompt=TRAIN);J=slice(8,15);ARCHIVE_CAMS=[0,2,3]  # archive order: left_back,right_front,left_wrist,back_wrist
p=FullPredictor();q=p.q;split=json.loads((C/'data_protocol.json').read_text())['split']
def infer(rgb224,state16,prompt,seed):
 # Identical to tower_current_adapter.Candidate.raw + bounded for kind=pi05.
 state=np.concatenate([state16,np.zeros(2)]).astype('<f4');ob=p.observation(rgb224[None],state[None],[prompt])
 key=jax.random.fold_in(jax.random.key(seed&0xffffffff),(seed>>32)&0xffffffff)
 out=np.asarray(p.sample(p.params,key,jax.device_put(ob)))[:,:,:18]*q['action_scale']+q['action_center'];out[:,:,~p.norm['active']]=p.norm['action_mean'][~p.norm['active']]
 return np.clip(out[0,:,:16].astype('<f4'),LO,HI)
def resize(images):return np.stack([np.asarray(Image.fromarray(images[c]).resize((224,224),Image.Resampling.BILINEAR)) for c in ARCHIVE_CAMS])
def pair(prev,new):
 d=prev[-1,J]-prev[0,J];jump=new[0,J]-prev[-1,J];den=max(float(d@d),1e-12)
 return -float(jump@d)/den,float(d@jump)/max(float(np.linalg.norm(d)*np.linalg.norm(jump)),1e-12)
def summarize(rows):
 u=np.array([r[0] for r in rows]);c=np.array([r[1] for r in rows]);return dict(n=len(rows),median_progress_undone=float(np.median(u)),mean_progress_undone=float(u.mean()),opposing_fraction=float((c<0).mean()),mean_cosine=float(c.mean()))
f=lambda x:np.asarray(x,dtype=float).round(6).tolist()
arch={t:np.load(P/'inputs'/f'{t}.npz') for t in PROMPTS};saved={}
# ---- Gate: reproduce the logged closed-loop outputs.
gate={}
for tag,z in arch.items():
 rgb=np.stack([resize(im) for im in z['images']]);saved[tag+'_rgb224']=rgb
 out=np.stack([infer(rgb[i],z['state'][i],PROMPTS[tag],int(z['sample_seed'][i])) for i in range(len(rgb))]);diff=np.abs(out-z['chunks'])
 gate[tag]=dict(requests=len(rgb),max_abs_diff=float(diff.max()),mean_abs_diff=float(diff.mean()),bit_identical=bool((out==z['chunks']).all()),passed=bool(diff.max()<=1e-4));saved[tag+'_recomputed']=out
 print('GATE',tag,json.dumps(gate[tag]),flush=True)
(P/'step3_gate.json').write_text(json.dumps(gate,indent=2))
assert all(g['passed'] for g in gate.values()),'Logged chunks not reproduced; stop before any probe'
# ---- Step 3: teacher-forced demonstration inputs.
demo_off=np.array([-0.001094,-0.010755,-0.000066,-0.076558,0.,-0.000132,-0.0002])  # train-split mean command-state, back arm (step 2)
variants=dict(recorded=lambda s,a,t:s,
 back_state_equals_previous_command=lambda s,a,t:np.r_[s[:8],a[max(t-1,0),8:16]] if t else s,
 left_state_equals_left_command=lambda s,a,t:np.r_[a[t,:8],s[8:16]],
 both_proxy_like=lambda s,a,t:np.r_[a[t,:8],a[max(t-1,0),8:16]] if t else np.r_[a[t,:8],s[8:16]])
demo={}
for prompt_tag,prompt in PROMPTS.items():
 for vname,vf in variants.items():
  rows=[];offs=[];errs=[];chunks=[]
  for e in split['validation']:
   im=np.load(C/'prepared'/e/'images.npy',mmap_mode='r');s=np.load(C/'prepared'/e/'state.npy')[:,:16];a=np.load(C/'prepared'/e/'actions.npy')[:,:16];prev=None
   for i,t in enumerate(range(0,len(s)-16,16)):
    ch=infer(np.asarray(im[t]),vf(s[t],a,t),prompt,sample_seed(42,i));chunks.append(ch);offs.append(ch[0,J]-s[t,J]);errs.append(ch[:,J]-a[t:t+16,J])
    if prev is not None:rows.append(pair(prev,ch))
    prev=ch
  offs=np.array(offs);demo[f'{prompt_tag}/{vname}']=dict(**summarize(rows),chunks=len(chunks),first_target_minus_recorded_state_mean=f(offs.mean(0)),first_target_minus_recorded_state_absmean=f(np.abs(offs).mean(0)),joint_rmse_vs_recorded_command=float(np.sqrt(np.mean(np.square(errs)))))
  saved[f'demo_{prompt_tag}_{vname}']=np.array(chunks);print('DEMO',prompt_tag,vname,json.dumps(demo[f'{prompt_tag}/{vname}']),flush=True)
# Ground-truth reference for the same metric: recorded commands cut at the same boundaries.
rows=[]
for e in split['validation']:
 a=np.load(C/'prepared'/e/'actions.npy')[:,:16];cuts=list(range(0,len(a)-16,16))
 rows+=[pair(a[t:t+16],a[t+16:t+32]) for t in cuts[:-1]]
demo['recorded_commands_reference']=summarize(rows)
(P/'step3_demo_baseline.json').write_text(json.dumps(dict(scope='teacher-forced validation demonstrations; offline diagnostic',definition='same boundary metric as step 2; chunks start every 16 recorded 10Hz frames',results=demo),indent=2))
# ---- Step 4: one-factor counterfactuals at closed-loop boundaries.
tag='official_prompt';z=arch[tag];rgb=saved[tag+'_rgb224'];st=z['state'].astype('<f4');logged=z['chunks'];seeds=[int(x) for x in z['sample_seed']]
ks=list(range(5,25));center=q['state_center'][:16].astype('<f4');cams=['left_back_camera','left_wrist_camera','back_wrist_camera']
def edit(k):
 s=st[k+1];im=rgb[k+1];d={}
 d['logged']=(im,s,OFFICIAL,seeds[k+1])
 d['seed_same_as_previous']=(im,s,OFFICIAL,seeds[k])
 d['state_from_previous_request']=(im,st[k],OFFICIAL,seeds[k+1])
 d['images_from_previous_request']=(rgb[k],s,OFFICIAL,seeds[k+1])
 for i,c in enumerate(cams):
  x=im.copy();x[i]=rgb[k,i];d['only_'+c+'_from_previous']=(x,s,OFFICIAL,seeds[k+1])
 d['left_arm_state_demo_center']=(im,np.r_[center[:8],s[8:]],OFFICIAL,seeds[k+1])
 sh=s.copy();sh[J]-=demo_off;d['back_state_minus_demo_offset']=(im,sh,OFFICIAL,seeds[k+1])
 j4=s.copy();j4[11]+=.0766;d['back_j4_state_plus_0.0766']=(im,j4,OFFICIAL,seeds[k+1])
 d['left_center_and_back_demo_offset']=(im,np.r_[center[:8],sh[8:]],OFFICIAL,seeds[k+1])
 d['back_state_training_center']=(im,np.r_[s[:8],center[8:]],OFFICIAL,seeds[k+1])
 d['train_prompt']=(im,s,TRAIN,seeds[k+1])
 return d
cf={};extra_seeds=[sample_seed(1000+j,0) for j in range(16)];spread=[]
for k in ks:
 for name,args in edit(k).items():
  ch=infer(*args);cf.setdefault(name,dict(rows=[],first=[],chunks=[]));cf[name]['rows'].append(pair(logged[k],ch));cf[name]['first'].append(ch[0,J]-st[k+1,J]);cf[name]['chunks'].append(ch)
 alt=np.stack([infer(rgb[k+1],st[k+1],OFFICIAL,s) for s in extra_seeds]);cf.setdefault('sixteen_other_seeds',dict(rows=[],first=[],chunks=[]))
 cf['sixteen_other_seeds']['rows']+=[pair(logged[k],c) for c in alt];cf['sixteen_other_seeds']['first']+=list(alt[:,0,J]-st[k+1,J]);cf['sixteen_other_seeds']['chunks']+=list(alt)
 spread.append(dict(k=k,first_target_std_across_seeds_norm=float(np.linalg.norm(alt[:,0,J].std(0))),logged_jump_norm=float(np.linalg.norm(logged[k+1,0,J]-logged[k,-1,J])),undone_min_max=[float(min(pair(logged[k],c)[0] for c in alt)),float(max(pair(logged[k],c)[0] for c in alt))]))
 print('BOUNDARY',k,flush=True)
base=np.array(cf['logged']['chunks']);result={}
for name,v in cf.items():
 chunks=np.array(v['chunks']);first=np.array(v['first']);result[name]=dict(**summarize(v['rows']),first_target_minus_actual_state_mean=f(first.mean(0)),first_target_minus_actual_state_norm_median=float(np.median(np.linalg.norm(first,axis=1))))
 if len(chunks)==len(base):result[name]['first_target_change_vs_logged_norm_median']=float(np.median(np.linalg.norm(chunks[:,0,J]-base[:,0,J],axis=1)));result[name]['whole_chunk_change_vs_logged_rms']=float(np.sqrt(np.mean(np.square(chunks[:,:,J]-base[:,:,J]))))
 saved['cf_'+name]=chunks
(P/'step4_counterfactuals.json').write_text(json.dumps(dict(scope='single-request probes at closed-loop boundaries k->k+1 (requests 5..24, 8-40 s) of pi05_osmesa_v1; previous chunk is always the logged one; offline diagnostic, not closed loop',boundaries=ks,conditions=result,seed_spread=spread,median_first_target_std_across_seeds_norm=float(np.median([s['first_target_std_across_seeds_norm'] for s in spread])),median_logged_jump_norm=float(np.median([s['logged_jump_norm'] for s in spread]))),indent=2))
np.savez_compressed(P/'probe_predictions.npz',**{k:v for k,v in saved.items() if not k.endswith('_rgb224')})
print('STEP4',json.dumps(result),flush=True);print('PROBES_COMPLETE',flush=True)
