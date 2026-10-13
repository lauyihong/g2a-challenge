"""Final frozen-checkpoint evaluation. Never trains or chooses checkpoints from test."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
import torch
from torchvision.models import resnet18
from diffusers import DDIMScheduler
from comparison_run import Data,evaluate,predict
from comparison_models import ACT,DP,StateMLP
from comparison_metrics import metrics
R=Path('/nvme4/tower-challenge-training/comparison')

def breakdown(ids,p,a,s,data):
 by={}
 for e in sorted(set(e for e,i in ids)):
  mask=np.array([ee==e for ee,i in ids]);by[e]=metrics(p[mask],a[mask],s[mask],data.norm)
 phases=np.array([str(data.items[e]['phase'][i]) for e,i in ids])
 stage={ph:{'windows':int((phases==ph).sum()),**metrics(p[phases==ph],a[phases==ph],s[phases==ph],data.norm)} for ph in np.unique(phases)}
 return by,stage

@torch.no_grad()
def benchmark(model,method,data,sampler,zero,ids):
 encoder=None
 if method!='state' and not zero and not getattr(model,'train_vision',False):
  backbone=resnet18(weights=None)
  backbone.load_state_dict(torch.load(R/'torch-cache/hub/checkpoints/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
  encoder=torch.nn.Sequential(*list(backbone.children())[:-2]).cuda().eval()
 norm=data.model_norm;lat=[]
 mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
 std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
 for j in range(45):
  e,i=ids[j%len(ids)];state=np.array(data.items[e]['state'][i])
  images=np.load(R/'prepared'/e/'images.npy',mmap_mode='r')[i].copy() if encoder is not None or getattr(model,'train_vision',False) else None
  torch.cuda.synchronize();start=time.perf_counter()
  s=torch.tensor((state-norm['state_mean'])/norm['state_std'],device='cuda')[None]
  f=None
  if method!='state':
   if getattr(model,'train_vision',False):f=torch.tensor(images,device='cuda')[None]
   elif zero:f=torch.zeros(1,3,512,7,7,device='cuda')
   else:
    image=torch.tensor(images,device='cuda',dtype=torch.float32).permute(0,3,1,2)/255.
    f=encoder((image-mean)/std).half().float()[None]
  raw=predict(model,method,f,s,sampler).cpu().numpy()*norm['action_std']+norm['action_mean']
  assert raw.shape==(1,16,18) and np.isfinite(raw).all()
  elapsed=time.perf_counter()-start
  if j>=5:lat.append(elapsed)
 return {'batch_size':1,'warmups':5,'measured':len(lat),'p50_ms':float(np.median(lat)*1000),'p95_ms':float(np.percentile(lat,95)*1000),
  'scope':'224x224 uint8 RGB in host RAM + H2D + ImageNet encoder if used + policy + D2H + denormalization; excludes JPEG/network/resize',
  'encoder_included':encoder is not None or getattr(model,'train_vision',False)}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--runs',nargs='+',required=True);ap.add_argument('--split',choices=['validation','test'],required=True);args=ap.parse_args()
 torch.set_num_threads(8);torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=True
 data=Data();ids=data.eval_ids(args.split,64)
 for name in args.runs:
  run=R/'runs'/name;dest=run/f'final_{args.split}.json'
  assert not dest.exists(),f'Already evaluated: {dest}; do not silently overwrite test results'
  ck=torch.load(run/'best.pt',map_location='cuda',weights_only=False);method=ck['config']['method'];zero=ck['config'].get('zero_vision',False)
  vision=ck['config'].get('train_vision',False);data.set_raw_images(vision)
  model=(ACT(train_vision=vision) if method=='act' else {'state':StateMLP,'dp':DP}[method]()).cuda().eval();model.load_state_dict(ck['model'])
  style=ck['config'].get('normalization','zscore');data.set_model_normalization(style)
  sampler=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=style=='minmax')
  m,p,a,s=evaluate(model,method,data,ids,sampler,zero_vision=zero)
  by,ph=breakdown(ids,p,a,s,data)
  latency=benchmark(model,method,data,sampler,zero,ids)
  out={'run':name,'split':args.split,'checkpoint_step':ck['step'],'windows':len(ids),'aggregate':m,'per_episode':by,'by_start_phase':ph,'latency':latency}
  np.savez(run/f'final_{args.split}_predictions.npz',pred=p,target=a,state=s,episode=np.array([e for e,i in ids]),frame=np.array([i for e,i in ids]))
  dest.write_text(json.dumps(out,indent=2));print(json.dumps({'run':name,'split':args.split,'aggregate':m,'latency':latency}),flush=True)
  del model;torch.cuda.empty_cache()
 hold_dest=R/f'hold_{args.split}.json'
 if not hold_dest.exists():
  a=np.array([data.items[e]['actions'][i:i+16] for e,i in ids]);s=np.array([data.items[e]['state'][i] for e,i in ids]);p=np.repeat(s[:,None],16,axis=1)
  by,ph=breakdown(ids,p,a,s,data)
  hold_dest.write_text(json.dumps({'aggregate':metrics(p,a,s,data.norm),'per_episode':by,'by_start_phase':ph,'windows':len(ids)},indent=2))

if __name__=='__main__':main()
