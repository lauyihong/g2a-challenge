"""Fixed validation-only input sensitivity probe, identical perturbations and window IDs."""
import argparse,hashlib,json,os,time
from pathlib import Path
os.environ.update(WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
import numpy as np
import torch
from comparison_metrics import metrics
R=Path('/nvme4/tower-challenge-training/comparison')
CONDITIONS=['clean','brightness_0.7','brightness_1.3','external_black','joint_noise_0.01']

class Inputs:
 def __init__(self):
  self.protocol=json.loads((R/'data_protocol.json').read_text());self.norm=dict(np.load(R/'norms.npz'))
  self.items={e:{k:np.load(R/'prepared'/e/(k+'.npy'),mmap_mode='r') for k in ['images','state','actions']} for e in self.protocol['split']['validation']}
  self.ids=[(e,int(i)) for e in self.protocol['split']['validation'] for i in np.linspace(0,len(self.items[e]['state'])-16,16,dtype=int)]
  self.images=np.stack([self.items[e]['images'][i] for e,i in self.ids]);self.state=np.stack([self.items[e]['state'][i] for e,i in self.ids])
  self.target=np.stack([self.items[e]['actions'][i:i+16] for e,i in self.ids])
  self.noise=np.zeros_like(self.state);self.noise[:,8:15]=np.random.default_rng(20261012).normal(0,.01,(len(self.ids),7))
 def perturb(self,condition):
  images=self.images.copy();state=self.state.copy()
  if condition.startswith('brightness_'):images=np.clip(images.astype('float32')*float(condition.split('_')[1]),0,255).astype('uint8')
  if condition=='external_black':images[:,0]=0
  if condition=='joint_noise_0.01':state+=self.noise
  return images,state

class TorchPredictor:
 def __init__(self,name):
  from comparison_policy import Policy
  self.policy=Policy(R/'runs'/name/'best.pt')
 @torch.inference_mode()
 def __call__(self,images,state,offset):
  from comparison_run import predict
  p=self.policy
  s=torch.tensor((state-p.norm['state_mean'])/p.norm['state_std'],device='cuda')
  if p.train_vision:f=torch.tensor(images,device='cuda')
  else:
   x=torch.tensor(images,device='cuda').flatten(0,1).permute(0,3,1,2).float()/255
   f=p.encoder((x-p.rgb_mean)/p.rgb_std).half().float().reshape(len(state),3,512,7,7)
  raw=predict(p.model,p.method,f,s,p.sampler,seed=100+offset).cpu().numpy()*p.std+p.mean
  raw[:,:,~p.norm['active']]=p.norm['action_mean'][~p.norm['active']]
  return raw

class PiPredictor:
 def __init__(self,name):
  from comparison_pi05 import Data,C,pi0_config,optimizer,sharding,checkpoints,official_train,jax,nnx,tokenizer
  self.jax=jax;self.nnx=nnx;self.data=Data();self.tok=tokenizer.PaligemmaTokenizer(max_len=128)
  self.q=dict(np.load(R/'runs'/name/'pi_normalization.npz'))
  assert all(np.array_equal(self.q[k],self.data.q[k]) for k in self.q),'Normalization changed since training'
  cfg=json.loads((R/'runs'/name/'config.json').read_text())
  mc=pi0_config.Pi0Config(pi05=True,action_horizon=16,action_dim=32,max_token_len=128,discrete_state_input=True,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora')
  conf=C.TrainConfig(name='tower_task3_2',exp_name=name,model=mc,freeze_filter=mc.get_freeze_filter(),ema_decay=None,seed=cfg['seed'],batch_size=8,num_train_steps=cfg['steps'],wandb_enabled=False,fsdp_devices=1)
  jax.config.update('jax_compilation_cache_dir',str(R/'jax-cache'));mesh=sharding.make_mesh(1)
  self.ds=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
  manager,_=checkpoints.initialize_checkpoint_dir(R/'runs'/name/'checkpoints',keep_period=None,overwrite=False,resume=True)
  state,_=official_train.init_train_state(conf,jax.random.key(cfg['seed']),mesh,resume=True)
  self.state=checkpoints.restore_state(manager,state,self.data);jax.block_until_ready(self.state);manager.close()
  assert int(self.state.step)==json.loads((R/'runs'/name/'best_metrics.json').read_text())['step']
  @jax.jit
  def sample(params,rng,ob):
   model=nnx.merge(self.state.model_def,params);model.eval()
   return model.sample_actions(rng,ob,num_steps=10)
  self.sample=sample
 def observation(self,images,state):
  from comparison_pi05 import M,PROMPT
  st=np.clip((state-self.q['state_center'])/self.q['state_scale'],-1,1)
  tokens,masks=zip(*(self.tok.tokenize(PROMPT,s) for s in st))
  ob=M.Observation.from_dict({'image':{k:images[:,i] for i,k in enumerate(M.IMAGE_KEYS)},'image_mask':{k:np.ones(len(state),bool) for k in M.IMAGE_KEYS},
   'state':np.pad(st,((0,0),(0,14))),'tokenized_prompt':np.array(tokens,dtype='int32'),'tokenized_prompt_mask':np.array(masks,dtype=bool)})
  return ob
 def __call__(self,images,state,offset):
  ob=self.observation(images,state)
  out=np.asarray(self.sample(self.state.params,self.jax.random.key(100+offset),self.jax.device_put(ob,self.ds)))[:,:,:18]
  raw=out*self.q['action_scale']+self.q['action_center'];raw[:,:,~self.data.norm['active']]=self.data.norm['action_mean'][~self.data.norm['active']]
  return raw

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--backend',choices=['torch','pi'],required=True);args=ap.parse_args()
 torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=True
 dest=R/'overnight/robustness'/args.run;dest.mkdir(parents=True,exist_ok=False)
 data=Inputs();predictor=(TorchPredictor if args.backend=='torch' else PiPredictor)(args.run)
 result={'run':args.run,'scope':'validation input sensitivity, not closed-loop robustness','windows':len(data.ids),'conditions':{},'noise_seed':20261012,'batch_size':8,'source_indices':data.ids,
 'target_sha256':hashlib.sha256(data.target.tobytes()).hexdigest(),'noise_sha256':hashlib.sha256(data.noise.tobytes()).hexdigest(),
 'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 clean=None
 for condition in CONDITIONS:
  images,state=data.perturb(condition);start=time.monotonic();parts=[]
  for off in range(0,len(state),8):parts.append(predictor(images[off:off+8],state[off:off+8],off))
  pred=np.concatenate(parts);assert np.isfinite(pred).all() and pred.shape==data.target.shape
  if clean is None:clean=pred
  by={}
  for e in data.protocol['split']['validation']:
   mask=np.array([ee==e for ee,i in data.ids]);by[e]=metrics(pred[mask],data.target[mask],data.state[mask],data.norm)
  result['conditions'][condition]={'aggregate':metrics(pred,data.target,data.state,data.norm),'per_episode':by,
   'joint_prediction_change_rms_rad':float(np.sqrt(np.mean((pred[:,:,8:15]-clean[:,:,8:15])**2))),
   'seconds':time.monotonic()-start,'input_image_sha256':hashlib.sha256(images.tobytes()).hexdigest(),'input_state_sha256':hashlib.sha256(state.tobytes()).hexdigest()}
  np.savez(dest/(condition+'.npz'),pred=pred,target=data.target,state=data.state,episode=np.array([e for e,i in data.ids]),frame=np.array([i for e,i in data.ids]))
  (dest/'result.json').write_text(json.dumps(result,indent=2));print(condition,result['conditions'][condition]['aggregate'],flush=True)
 (dest/'complete.json').write_text(json.dumps({'status':'complete','conditions':CONDITIONS}))
if __name__=='__main__':main()
