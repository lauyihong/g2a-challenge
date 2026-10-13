"""Inference adapter for the trained ACT/DP/state checkpoints; no public deployment."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from torchvision.models import resnet18
from PIL import Image
from diffusers import DDIMScheduler
from comparison_models import ACT,DP,StateMLP
from comparison_run import predict
ROOT=Path('/nvme4/tower-challenge-training/comparison')
CAMERAS=['left_back_camera','left_wrist_camera','back_wrist_camera']

class Policy:
 def __init__(self,checkpoint):
  torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=True
  ck=torch.load(checkpoint,map_location='cuda',weights_only=False)
  self.method=ck['config']['method'];self.zero=ck['config'].get('zero_vision',False)
  self.norm=ck['norms'];self.mean=self.norm['action_mean'].copy();self.std=self.norm['action_std'].copy()
  minmax=ck['config'].get('normalization')=='minmax'
  if minmax:
   self.mean=(self.norm['action_max']+self.norm['action_min'])/2
   self.std=np.maximum((self.norm['action_max']-self.norm['action_min'])/2,1e-3)
  self.train_vision=ck['config'].get('train_vision',False)
  self.model=(ACT(train_vision=self.train_vision) if self.method=='act' else {'state':StateMLP,'dp':DP}[self.method]()).cuda().eval();self.model.load_state_dict(ck['model'])
  self.sampler=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=minmax)
  self.encoder=None
  if self.method!='state' and not self.zero and not self.train_vision:
   backbone=resnet18(weights=None)
   backbone.load_state_dict(torch.load(ROOT/'torch-cache/hub/checkpoints/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'))
   self.encoder=torch.nn.Sequential(*list(backbone.children())[:-2]).cuda().eval()
  self.rgb_mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
  self.rgb_std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
 @torch.inference_mode()
 def infer(self,obs,session):
  state=np.asarray(obs['state'],dtype=np.float32)
  if state.shape!=(18,) or not np.isfinite(state).all():raise ValueError('Expected finite 18-D state')
  s=torch.tensor((state-self.norm['state_mean'])/self.norm['state_std'],device='cuda')[None]
  f=None
  if self.method!='state':
   if self.zero:f=torch.zeros(1,3,512,7,7,device='cuda')
   else:
    rgb=[]
    for camera in CAMERAS:
     image=np.asarray(obs['images'][camera])
     if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:raise ValueError('Expected RGB uint8 image')
     rgb.append(np.asarray(Image.fromarray(image).resize((224,224),Image.Resampling.BILINEAR)))
    x=torch.tensor(np.stack(rgb),device='cuda',dtype=torch.float32).permute(0,3,1,2)/255.
    f=torch.tensor(np.stack(rgb),device='cuda')[None] if self.train_vision else self.encoder((x-self.rgb_mean)/self.rgb_std).half().float()[None]
  # Same deterministic draw per request as an explicitly fixed inference seed.
  out=predict(self.model,self.method,f,s,self.sampler,seed=100).cpu().numpy()[0]*self.std+self.mean
  out[:,~self.norm['active']]=self.norm['action_mean'][~self.norm['active']]
  if out.shape!=(16,18) or not np.isfinite(out).all():raise ValueError('Invalid policy action')
  return {'actions':out.astype('float32')}

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--port',type=int,default=8001);args=ap.parse_args()
 sys.path.insert(0,str(ROOT/'interface'))
 from serve_policy import make_server
 import os
 with make_server(Policy(args.checkpoint),'127.0.0.1',args.port,api_key=os.environ.get('TOWER_API_KEY'),metadata={'scope':'Task3-2 offline candidate'}) as server:server.serve_forever()
