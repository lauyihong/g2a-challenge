"""Step 2: decompose pi05 chunk-boundary jumps and compare closed-loop inputs with the demonstration distribution.

CPU only, offline diagnostic. Reads the step-1 archives and the prepared 10 Hz training episodes.
Demonstrations are used for distribution statistics, never fed to a rollout.
"""
import json,pathlib
import numpy as np
B=pathlib.Path('/nvme4/tower-challenge-training');C=B/'comparison';P=pathlib.Path(__file__).resolve().parent
J=slice(8,15);NAMES=[f'{a}_j{i+1}' for a in ['left','back'] for i in range(7)];DIMS=NAMES[:7]+['left_grip']+NAMES[7:]+['back_grip','lift_left','lift_back']
q=dict(np.load(C/'runs/pi05_full_s42_20261012/pi_normalization.npz'));split=json.loads((C/'data_protocol.json').read_text())['split']
f=lambda x:np.asarray(x,dtype=float).round(6).tolist()
def episode(e):
 s=np.load(C/'prepared'/e/'state.npy');a=np.load(C/'prepared'/e/'actions.npy');ph=np.load(C/'prepared'/e/'phase.npy');n=min(len(s),len(a));return s[:n],a[:n],ph[:n]
def token_bin(state18):
 # Same preprocessing as FullPredictor.observation, then the 256 uniform bins used for discrete state tokens.
 z=np.clip((state18-q['state_center'])/q['state_scale'],-1,1);return z,np.digitize(z,np.linspace(-1,1,257)[:-1])-1
def boundaries(chunks,state,lo,hi):
 # Same definition as chunk_diagnostics/trace_chunks.py; lo/hi are action-step bounds.
 idx=np.arange(max(0,(lo+15)//16),min(len(chunks)-1,hi//16));d=chunks[idx,-1,J]-chunks[idx,0,J];jump=chunks[idx+1,0,J]-chunks[idx,-1,J]
 track=state[idx+1,J]-chunks[idx,-1,J];offset=chunks[idx+1,0,J]-state[idx+1,J];den=np.maximum((d*d).sum(1),1e-12)
 cos=(d*jump).sum(1)/np.maximum(np.linalg.norm(d,axis=1)*np.linalg.norm(jump,axis=1),1e-12)
 return dict(boundaries=len(idx),opposing_fraction=float((cos<0).mean()),mean_cosine=float(cos.mean()),
  median_progress_undone=float(np.median(-(jump*d).sum(1)/den)),median_undone_by_tracking_term=float(np.median(-(track*d).sum(1)/den)),median_undone_by_command_minus_state_term=float(np.median(-(offset*d).sum(1)/den)),
  median_in_chunk_delta_norm=float(np.median(np.linalg.norm(d,axis=1))),median_jump_norm=float(np.median(np.linalg.norm(jump,axis=1))),median_tracking_term_norm=float(np.median(np.linalg.norm(track,axis=1))),median_offset_term_norm=float(np.median(np.linalg.norm(offset,axis=1))),
  offset_mean_by_back_joint=f(offset.mean(0)),offset_absmean_by_back_joint=f(np.abs(offset).mean(0)),tracking_absmean_by_back_joint=f(np.abs(track).mean(0)))
# Demonstration distribution (train split only).
train=[episode(e) for e in split['train']];val=[episode(e) for e in split['validation']]
S=np.concatenate([s for s,_,_ in train]);A=np.concatenate([a for _,a,_ in train]);PH=np.concatenate([p for _,_,p in train])
off=A-S;end=np.concatenate([a[15:-1]-s[16:] for s,a,_ in train]);zt,bt=token_bin(S)
demo=dict(episodes=len(train),frames=len(S),command_minus_state_mean=dict(zip(DIMS,f(off.mean(0)))),command_minus_state_absmean=dict(zip(DIMS,f(np.abs(off).mean(0)))),command_minus_state_std=dict(zip(DIMS,f(off.std(0)))),
 back_arm_offset_norm_median=float(np.median(np.linalg.norm(off[:,J],axis=1))),end_of_16_steps_target_minus_state_absmean=dict(zip(DIMS,f(np.abs(end).mean(0)))),end_of_16_steps_norm_median=float(np.median(np.linalg.norm(end[:,J],axis=1))),
 state_min=dict(zip(DIMS,f(S.min(0)))),state_max=dict(zip(DIMS,f(S.max(0)))),normalized_state_clipped_fraction=dict(zip(DIMS,f((np.abs((S-q['state_center'])/q['state_scale'])>1).mean(0)))),
 by_phase={str(p):dict(frames=int((PH==p).sum()),back_j4_command_minus_state_mean=float(off[PH==p,11].mean()),back_arm_offset_norm_median=float(np.median(np.linalg.norm(off[PH==p][:,J],axis=1)))) for p in np.unique(PH)})
# Nearest training state (back arm + gripper, normalized like the policy input); validation episodes give the in-distribution baseline.
scale=q['state_scale'][8:16];ref=S[:,8:16]/scale
def nn(x):
 x=x[:,8:16]/scale;d=np.empty(len(x));arg=np.empty(len(x),int)
 for i in range(0,len(x),256):
  dd=np.linalg.norm(x[i:i+256,None]-ref[None],axis=2);d[i:i+256]=dd.min(1);arg[i:i+256]=dd.argmin(1)
 return d,arg
vd,_=nn(np.concatenate([s for s,_,_ in val]));demo['validation_to_train_nn_distance_percentiles_50_95_99_max']=f(np.percentile(vd,[50,95,99,100]))
runs={}
for tag in ['official_prompt','train_prompt']:
 z=np.load(P/'inputs'/f'{tag}.npz');st=z['state'].astype(float);ch=z['chunks'].astype(float);s18=np.concatenate([st,np.zeros((len(st),2))],1);raw=(s18-q['state_center'])/q['state_scale'];zz,bb=token_bin(s18);d,arg=nn(s18)
 unseen=np.array([[not (bt[:,k]==bb[i,k]).any() for k in range(18)] for i in range(len(bb))]);rare=np.array([[(bt[:,k]==bb[i,k]).mean() for k in range(18)] for i in range(len(bb))])
 runs[tag]=dict(requests=len(st),window_8_30s=boundaries(ch,st,80,300),after_20s=boundaries(ch,st,200,len(st)*16),whole=boundaries(ch,st,0,len(st)*16),
  first_target_minus_state_mean=dict(zip(DIMS[:16],f((ch[:,0]-st).mean(0)))),
  state_token=dict(clipped_fraction=dict(zip(DIMS,f((np.abs(raw)>1).mean(0)))),median_raw_normalized=dict(zip(DIMS,f(np.median(raw,0)))),token_bin_never_seen_in_training_fraction=dict(zip(DIMS,f(unseen.mean(0)))),median_training_frequency_of_observed_bin=dict(zip(DIMS,f(np.median(rare,0)))),requests_with_any_unseen_bin=float(unseen.any(1).mean())),
  left_arm=dict(state_first_request=f(st[0,:8]),state_median_after_first=f(np.median(st[1:,:8],0)),commanded_constant=f(ch[0,0,:8]),demo_state_center=f(q['state_center'][:8]),shift_rad=f(np.median(st[1:,:8],0)-st[0,:8])),
  nearest_train_state=dict(distance_percentiles_50_95_max=f(np.percentile(d,[50,95,100])),fraction_beyond_validation_p99=float((d>np.percentile(vd,99)).mean()),distance_by_request=f(d),back_j4_minus_nearest_demo_j4_mean=float((st[:,11]-S[arg,11]).mean()),nearest_demo_phase_by_request=PH[arg].tolist()))
out=dict(scope='offline diagnostic of pi05 full s42 step1750 on proxy scene46; not a policy evaluation; joint-space quantities in rad',definitions=dict(progress_undone='-(jump . in_chunk_delta)/|in_chunk_delta|^2 over back-arm 7 joints',jump='next first target - previous last target = tracking_term + command_minus_state_term',tracking_term='state at replanning - previous last target',command_minus_state_term='next first target - state at replanning'),demonstrations_train=demo,rollouts=runs)
(P/'step2_boundary_stats.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=1))
