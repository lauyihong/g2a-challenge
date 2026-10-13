"""Validation-only diagnostics: image ablation, sampler choice, stage errors."""
import json,time
from pathlib import Path
import numpy as np
import torch
from diffusers import DDIMScheduler,DDPMScheduler
from comparison_run import Data,evaluate,metrics
from comparison_models import ACT,DP,StateMLP
R=Path('/nvme4/tower-challenge-training/comparison')
torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=True
data=Data();ids=data.eval_ids('validation',64);results={}
for method,cls in [('state',StateMLP),('act',ACT),('dp',DP)]:
 run=R/'runs'/f'{method}_s42';ck=torch.load(run/'best.pt',map_location='cuda',weights_only=False)
 model=cls().cuda().eval();model.load_state_dict(ck['model'])
 for zero in ([False] if method=='state' else [False,True]):
  sch=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=False)
  m,p,a,s=evaluate(model,method,data,ids,sch,zero_vision=zero)
  key=f'{method}_zero{int(zero)}';results[key]=m
  np.savez(run/f'diagnostic_validation_zero{int(zero)}.npz',pred=p,target=a,state=s)
  print(key,json.dumps(m),flush=True)
 if method=='dp':
  for sampler_cls in [DDIMScheduler,DDPMScheduler]:
   sch=sampler_cls(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=False)
   old=sch.set_timesteps
   sch.set_timesteps=lambda _steps,device,original=old:original(100,device=device)
   m,_,_,_=evaluate(model,method,data,ids,sch)
   key=f'dp_{sampler_cls.__name__}_100';results[key]=m;print(key,json.dumps(m),flush=True)
(R/'validation_diagnostics.json').write_text(json.dumps(results,indent=2))
