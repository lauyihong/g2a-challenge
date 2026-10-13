"""Task3-2 native OpenPI JAX fine-tuning; local-only data, logs and checkpoints."""
import os
os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('DO_NOT_TRACK','1')
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION','.80')
os.environ.setdefault('OPENPI_DATA_HOME','/nvme4/tower-challenge-training/comparison/openpi-cache')
import argparse,dataclasses,functools,hashlib,json,sys,time
import faulthandler
faulthandler.enable(all_threads=True)
from pathlib import Path
from datetime import datetime
import numpy as np
import requests
R=Path('/nvme4/tower-challenge-training/comparison')
sys.path.insert(0,str(R/'vendor/openpi/scripts'))
import jax
import flax.nnx as nnx
import torch  # Initialize CUDA-linked PyTorch libraries before transitive training imports.
from openpi.models import model as M,pi0_config,tokenizer
from openpi.training import config as C,optimizer,sharding,weight_loaders,checkpoints
import train as official_train
from comparison_metrics import metrics

PROMPT='Transfer 2 aligned single blocks onto the destination foundation, keeping their centers vertically aligned.'
DEADLINE=datetime.fromisoformat(os.environ.get('TOWER_DEADLINE','2026-10-12T09:43:54+00:00')).timestamp()

class Data:
 def __init__(self):
  self.protocol=json.loads((R/'data_protocol.json').read_text());self.norm=dict(np.load(R/'norms.npz'))
  self.items={e:{k:np.load(R/'prepared'/e/(k+'.npy'),mmap_mode='r') for k in ['images','state','actions','phase']} for e in sum(self.protocol['split'].values(),[])}
  self.ids={s:[(e,i) for e in es for i in range(len(self.items[e]['state'])-15)] for s,es in self.protocol['split'].items()}
  st=np.concatenate([self.items[e]['state'] for e in self.protocol['split']['train']])
  ac=np.concatenate([self.items[e]['actions'] for e in self.protocol['split']['train']])
  self.q={}
  for name,arr in [('state',st),('action',ac)]:
   lo,hi=np.quantile(arr,[.01,.99],axis=0).astype('float32')
   self.q[name+'_center']=(lo+hi)/2
   self.q[name+'_scale']=np.maximum((hi-lo)/2,1e-3)
  tokpath=Path(os.environ['OPENPI_DATA_HOME'])/'big_vision/paligemma_tokenizer.model'
  if not tokpath.exists():
   tokpath.parent.mkdir(parents=True,exist_ok=True)
   res=requests.get('https://storage.googleapis.com/big_vision/paligemma_tokenizer.model',timeout=180);res.raise_for_status()
   tokpath.write_bytes(res.content)
  self.tokenizer_sha=hashlib.sha256(tokpath.read_bytes()).hexdigest()
  tok=tokenizer.PaligemmaTokenizer(max_len=128)
  maxlen=0
  for e,item in self.items.items():
   states=np.clip((item['state']-self.q['state_center'])/self.q['state_scale'],-1,1)
   tokens,masks=zip(*(tok.tokenize(PROMPT,s) for s in states))
   item['tokens']=np.array(tokens,dtype=np.int32);item['masks']=np.array(masks,dtype=bool)
   maxlen=max(maxlen,int(item['masks'].sum(1).max()))
  assert maxlen<128, 'Prompt/state truncation; increase max_token_len before training'
  print('DATA_READY_MAX_TOKENS',maxlen,flush=True)
 def batch(self,ids):
  images=np.stack([self.items[e]['images'][i] for e,i in ids])
  state=np.stack([self.items[e]['state'][i] for e,i in ids]);actions=np.stack([self.items[e]['actions'][i:i+16] for e,i in ids])
  st=np.clip((state-self.q['state_center'])/self.q['state_scale'],-1,1)
  ac=(actions-self.q['action_center'])/self.q['action_scale']
  ac[:,:,~self.norm['active']]=0
  ob=M.Observation.from_dict({'image':{k:images[:,i] for i,k in enumerate(M.IMAGE_KEYS)},
   'image_mask':{k:np.ones(len(ids),bool) for k in M.IMAGE_KEYS},'state':np.pad(st,((0,0),(0,14))),
   'tokenized_prompt':np.stack([self.items[e]['tokens'][i] for e,i in ids]),
   'tokenized_prompt_mask':np.stack([self.items[e]['masks'][i] for e,i in ids])})
  return ob,np.pad(ac,((0,0),(0,0),(0,14))).astype('float32')
 def eval_ids(self,split,n=16):
  return [(e,int(i)) for e in self.protocol['split'][split] for i in np.linspace(0,len(self.items[e]['state'])-16,n,dtype=int)]
 def data_config(self):
  return C.DataConfig(norm_stats=None,asset_id=None)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--name',default='pi05_lora_s42');ap.add_argument('--steps',type=int,default=1000)
 ap.add_argument('--batch-size',type=int,default=8);ap.add_argument('--seed',type=int,default=42)
 ap.add_argument('--eval-only',action='store_true');ap.add_argument('--split',default='validation');ap.add_argument('--zero-vision',action='store_true')
 ap.add_argument('--resume-from',help='Existing run with optimizer checkpoint; new --name required')
 args=ap.parse_args();np_rng=np.random.default_rng(args.seed)
 assert time.time()<DEADLINE,'Budget deadline already passed'
 print('CHECKING_SINGLE_GPU',flush=True)
 assert jax.device_count()==1, 'Independent single-GPU experiment only'
 run=R/'runs'/args.name
 if not args.eval_only:run.mkdir(parents=True,exist_ok=False)
 data=Data()
 mc=pi0_config.Pi0Config(pi05=True,action_horizon=16,action_dim=32,max_token_len=128,
  discrete_state_input=True,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora')
 conf=C.TrainConfig(name='tower_task3_2',exp_name=args.name,model=mc,
  weight_loader=weight_loaders.CheckpointWeightLoader(str(R/'pi05_base/params')),
  lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=50,peak_lr=5e-5,decay_steps=args.steps,decay_lr=5e-6),
  freeze_filter=mc.get_freeze_filter(),ema_decay=None,seed=args.seed,batch_size=args.batch_size,
  num_train_steps=args.steps,wandb_enabled=False,fsdp_devices=1)
 jax.config.update('jax_compilation_cache_dir',str(R/'jax-cache'))
 mesh=sharding.make_mesh(1);rep=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec())
 ds=jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec(sharding.DATA_AXIS))
 rng,init_rng=jax.random.split(jax.random.key(args.seed));start=time.monotonic()
 manager,resuming=checkpoints.initialize_checkpoint_dir(run/'checkpoints',keep_period=None,overwrite=False,resume=args.eval_only)
 print('INITIALIZING_NATIVE_PI05',flush=True)
 state,state_sh=official_train.init_train_state(conf,init_rng,mesh,resume=args.eval_only or bool(args.resume_from))
 if args.eval_only:state=checkpoints.restore_state(manager,state,data)
 parent_seconds=0
 if args.resume_from and not args.eval_only:
  parent=R/'runs'/args.resume_from
  assert parent!=run and (parent/'complete.json').exists()
  parent_manager,_=checkpoints.initialize_checkpoint_dir(parent/'checkpoints',keep_period=None,overwrite=False,resume=True)
  state=checkpoints.restore_state(parent_manager,state,data);parent_manager.close()
  parent_seconds=json.loads((parent/'complete.json').read_text())['seconds']
  saved_norm=dict(np.load(parent/'pi_normalization.npz'))
  assert all(np.array_equal(data.q[k],saved_norm[k]) for k in data.q)
 jax.block_until_ready(state)
 count=lambda tree:sum(x.size for x in jax.tree.leaves(tree))
 trainable=count(state.params.filter(conf.trainable_filter))
 print('MODEL_READY',json.dumps({'params':count(state.params),'trainable':trainable,'seconds':time.monotonic()-start}),flush=True)
 if not args.eval_only:
  np.savez(run/'pi_normalization.npz',**data.q)
  (run/'config.json').write_text(json.dumps({**vars(args),'native_config':repr(conf),'prompt':PROMPT,
   'sources':json.loads((R/'sources.json').read_text()),'protocol_sha':(R/'data_protocol.sha256').read_text(),
   'trainable':trainable,'params':count(state.params),'jax':jax.__version__,'tokenizer_sha256':data.tokenizer_sha,'deadline_utc':datetime.fromtimestamp(DEADLINE).isoformat(),
   'normalization':'train-only q01/q99; state clipped, absolute actions unbounded; static actions zero before padding',
   'cameras':dict(zip(M.IMAGE_KEYS,data.protocol['cameras'])),'image_transform':'same cached 224x224 RGB as ACT/DP; native OpenPI training augmentation',
   'start_step':int(state.step),'continuation':'optimizer restored, cosine decay horizon extended' if args.resume_from else None,
   'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
   'selection':'lowest validation normalized active MSE; same 16 windows/episode'},indent=2))
 @jax.jit
 def sample(params,rng,ob):
  model=nnx.merge(state.model_def,params);model.eval()
  return model.sample_actions(rng,ob,num_steps=10)
 def evaluate(ids):
  pp=[];aa=[];ss=[];lat=[]
  for off in range(0,len(ids),8):
   sub=ids[off:off+8];obs,_=data.batch(sub)
   if args.zero_vision:obs=dataclasses.replace(obs,images={k:np.zeros_like(v) for k,v in obs.images.items()})
   obs=jax.device_put(obs,ds);t=time.monotonic()
   out=np.asarray(sample(state.params,jax.random.key(100+off),obs))[:,:,:18]
   lat.append(time.monotonic()-t)
   raw=out*data.q['action_scale']+data.q['action_center'];raw[:,:,~data.norm['active']]=data.norm['action_mean'][~data.norm['active']]
   pp.append(raw);aa.extend([data.items[e]['actions'][i:i+16] for e,i in sub]);ss.extend([data.items[e]['state'][i] for e,i in sub])
  pred=np.concatenate(pp);act=np.array(aa);st=np.array(ss)
  assert np.isfinite(pred).all()
  result=metrics(pred,act,st,data.norm);result['eval_batch_latency_seconds_excluding_first']=float(np.mean(lat[1:]))
  return result,pred,act,st
 if args.eval_only:
  destination=run/f'eval_{args.split}_zero{int(args.zero_vision)}.json'
  assert not destination.exists(),f'Already evaluated: {destination}'
  ids=data.eval_ids(args.split,64);m,p,a,s=evaluate(ids)
  by={}
  for e in data.protocol['split'][args.split]:
   mask=np.array([x[0]==e for x in ids]);by[e]=metrics(p[mask],a[mask],s[mask],data.norm)
  phases=np.array([str(data.items[e]['phase'][i]) for e,i in ids]);stage={}
  for ph in np.unique(phases):
   mask=phases==ph;stage[ph]={'windows':int(mask.sum()),**metrics(p[mask],a[mask],s[mask],data.norm)}
  latency=[]
  for j in range(35):
   t=time.perf_counter();ob,_=data.batch([ids[j%len(ids)]])
   raw=np.asarray(sample(state.params,jax.random.key(100),jax.device_put(ob,ds)))[:,:,:18]*data.q['action_scale']+data.q['action_center']
   assert np.isfinite(raw).all()
   if j>=5:latency.append(time.perf_counter()-t)
  timing={'batch_size':1,'warmups':5,'measured':len(latency),'p50_ms':float(np.median(latency)*1000),'p95_ms':float(np.percentile(latency,95)*1000),
   'scope':'cached 224x224 RGB + normalization + H2D + full native pi0.5 model 10 flow steps + D2H + denormalization; tokens precomputed; excludes JPEG/network/resize',
   'encoder_included':True}
  out={'aggregate':m,'per_episode':by,'by_start_phase':stage,'latency':timing,'split':args.split,'windows':len(ids),'checkpoint_step':int(state.step),'zero_vision':args.zero_vision}
  destination.write_text(json.dumps(out,indent=2))
  np.savez(run/f'predictions_{args.split}_zero{int(args.zero_vision)}.npz',pred=p,target=a,state=s,episode=np.array([e for e,i in ids]),frame=np.array([i for e,i in ids]))
  print(json.dumps(out),flush=True);manager.close();return
 train_step=jax.jit(functools.partial(official_train.train_step,conf),in_shardings=(rep,state_sh,ds),out_shardings=(state_sh,rep),donate_argnums=(1,))
 best=float('inf');losses=[];val_ids=data.eval_ids('validation')
 start_step=int(state.step)
 assert start_step<args.steps
 if start_step:np_rng.integers(len(data.ids['train']),size=start_step*args.batch_size)
 for step in range(start_step,args.steps+1):
  if step>start_step:
   ids=[data.ids['train'][i] for i in np_rng.integers(len(data.ids['train']),size=args.batch_size)]
   batch=jax.device_put(data.batch(ids),ds)
   with sharding.set_mesh(mesh):state,info=train_step(rng,state,batch)
   loss=float(info['loss']);assert np.isfinite(loss)
   losses.append(loss)
   if step==1 or step%25==0:print('TRAIN',step,loss,'seconds',round(time.monotonic()-start,2),flush=True)
  if step in [start_step,1,100] or step%250==0 or step==args.steps:
   m,_,_,_=evaluate(val_ids)
   row={'step':step,'train_loss':float(np.mean(losses)) if losses else None,**m,
    'elapsed_seconds':parent_seconds+time.monotonic()-start,'stage_elapsed_seconds':time.monotonic()-start,'device_memory':jax.devices()[0].memory_stats()}
   with (run/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print('VALIDATION',json.dumps(row),flush=True);losses=[]
   if step>0 and m['normalized_active_mse']<best:
    best=m['normalized_active_mse'];checkpoints.save_state(manager,state,data,step);manager.wait_until_finished()
    (run/'best_metrics.json').write_text(json.dumps(row,indent=2))
  if time.time()>DEADLINE:print('DEADLINE_REACHED',flush=True);break
 manager.wait_until_finished();manager.close()
 (run/'complete.json').write_text(json.dumps({'steps':step,'start_step':start_step,'seconds':parent_seconds+time.monotonic()-start,'stage_seconds':time.monotonic()-start,'best_validation':best}))
 print('PI05_TRAINING_COMPLETE',flush=True)

if __name__=='__main__':main()
