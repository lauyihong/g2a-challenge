import argparse, copy, hashlib, json, os, random, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from diffusers import DDPMScheduler, DDIMScheduler
from comparison_models import ACT,DP,StateMLP
from comparison_metrics import metrics

ROOT=Path('/nvme4/tower-challenge-training/comparison')

class Data:
    def __init__(self,normalization='zscore',raw_images=False):
        self.protocol=json.loads((ROOT/'data_protocol.json').read_text())
        self.norm=dict(np.load(ROOT/'norms.npz'))
        self.set_model_normalization(normalization)
        self.items={}
        for e in sum(self.protocol['split'].values(),[]):
            p=ROOT/'prepared'/e
            self.items[e]={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ['state','actions','features','phase']}
        self.indices={s:[(e,i) for e in es for i in range(len(self.items[e]['state'])-15)] for s,es in self.protocol['split'].items()}
        self.set_raw_images(raw_images)
    def set_raw_images(self,enabled):
        self.raw_images=enabled
        if enabled:
            for e,item in self.items.items():
                if 'images' not in item:item['images']=np.load(ROOT/'prepared'/e/'images.npy',mmap_mode='r')
    def set_model_normalization(self,style):
        self.model_norm=dict(self.norm)
        if style=='minmax':
            self.model_norm['action_mean']=(self.norm['action_max']+self.norm['action_min'])/2
            self.model_norm['action_std']=np.maximum((self.norm['action_max']-self.norm['action_min'])/2,1e-3)
    def batch(self,ids,features=True):
        n=self.model_norm
        states=np.stack([self.items[e]['state'][i] for e,i in ids])
        acts=np.stack([self.items[e]['actions'][i:i+16] for e,i in ids])
        x=torch.tensor((states-n['state_mean'])/n['state_std'],device='cuda')
        y=torch.tensor((acts-n['action_mean'])/n['action_std'],device='cuda')
        f=None
        if features: f=torch.tensor(np.stack([self.items[e]['images' if self.raw_images else 'features'][i] for e,i in ids]),device='cuda',dtype=torch.float32)
        return f,x,y
    def eval_ids(self,split,per_episode=16):
        return [(e,int(i)) for e in self.protocol['split'][split] for i in np.linspace(0,len(self.items[e]['state'])-16,per_episode,dtype=int)]

@torch.no_grad()
def predict(model,method,features,state,scheduler,seed=100,zero_vision=False):
    if zero_vision and features is not None: features=torch.zeros_like(features)
    if method=='state': return model(state)
    if method=='act': return model(features,state)[0]
    cond=model.encode(features,state)
    g=torch.Generator(device='cuda').manual_seed(seed)
    sample=torch.randn((len(state),16,18),device='cuda',generator=g)
    scheduler.set_timesteps(20,device='cuda')
    for t in scheduler.timesteps:
        sample=scheduler.step(model(sample,t,cond),t,sample).prev_sample
    return sample

@torch.no_grad()
def evaluate(model,method,data,ids,scheduler,batch_size=32,zero_vision=False):
    model.eval();preds=[];targets=[];states=[];latencies=[]
    for start in range(0,len(ids),batch_size):
        f,s,a=data.batch(ids[start:start+batch_size],features=method!='state')
        torch.cuda.synchronize();t=time.monotonic()
        p=predict(model,method,f,s,scheduler,seed=100+start,zero_vision=zero_vision)
        torch.cuda.synchronize();latencies.append(time.monotonic()-t)
        n=data.model_norm
        raw=p.cpu().numpy()*n['action_std']+n['action_mean']
        raw[:,:,~n['active']]=data.norm['action_mean'][~n['active']]
        preds.append(raw);targets.append(a.cpu().numpy()*n['action_std']+n['action_mean'])
        states.append(s.cpu().numpy()*n['state_std']+n['state_mean'])
    p=np.concatenate(preds);a=np.concatenate(targets);s=np.concatenate(states)
    assert np.isfinite(p).all()
    m=metrics(p,a,s,data.norm)
    m['eval_batch_latency_seconds']=float(np.mean(latencies))
    return m,p,a,s

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['state','act','dp'],required=True)
    ap.add_argument('--steps',type=int,default=4000);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--batch-size',type=int,default=32);ap.add_argument('--name',required=True)
    ap.add_argument('--lr',type=float,default=1e-4);ap.add_argument('--eval-only',action='store_true')
    ap.add_argument('--split',default='validation');ap.add_argument('--zero-vision',action='store_true')
    ap.add_argument('--checkpoint');ap.add_argument('--normalization',choices=['zscore','minmax'],default='zscore')
    ap.add_argument('--patience',type=int,default=0);ap.add_argument('--train-vision',action='store_true');args=ap.parse_args()
    deadline=os.environ.get('TOWER_DEADLINE','2026-10-12T09:43:54+00:00')
    assert time.time()<datetime.fromisoformat(deadline).timestamp(),'Budget deadline already passed'
    assert not args.train_vision or args.method=='act'
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=True
    data=Data(args.normalization,raw_images=args.train_vision);active=torch.tensor(data.norm['active'],device='cuda')
    model=(ACT(train_vision=args.train_vision) if args.method=='act' else {'state':StateMLP,'dp':DP}[args.method]()).cuda()
    schedule=DDPMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=args.normalization=='minmax')
    sampler=DDIMScheduler.from_config(schedule.config)
    run=ROOT/'runs'/args.name
    if args.eval_only:
        ck=torch.load(args.checkpoint,map_location='cuda',weights_only=False);model.load_state_dict(ck['model'])
        data.set_model_normalization(ck['config'].get('normalization','zscore'))
        sampler=DDIMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=ck['config'].get('normalization')=='minmax')
        args.zero_vision=args.zero_vision or ck['config'].get('zero_vision',False)
        ids=data.eval_ids(args.split,64)
        m,p,a,s=evaluate(model,args.method,data,ids,sampler,zero_vision=args.zero_vision)
        by={}
        for e in data.protocol['split'][args.split]:
            mask=np.array([x[0]==e for x in ids]);by[e]=metrics(p[mask],a[mask],s[mask],data.norm)
        out={'aggregate':m,'per_episode':by,'split':args.split,'zero_vision':args.zero_vision,'checkpoint':args.checkpoint,'windows':len(ids)}
        (run/f'eval_{args.split}_zero{int(args.zero_vision)}.json').write_text(json.dumps(out,indent=2))
        np.savez(run/f'predictions_{args.split}_zero{int(args.zero_vision)}.npz',pred=p,target=a,state=s)
        print(json.dumps(out),flush=True);return
    run.mkdir(parents=True,exist_ok=False)
    conf={**vars(args),'sources':json.loads((ROOT/'sources.json').read_text()),
          'protocol_sha':(ROOT/'data_protocol.sha256').read_text(),'feature_encoder':'ImageNet ResNet18 fine-tuned, BN statistics fixed' if args.train_vision else 'ImageNet ResNet18 frozen 3x512x7x7',
          'deadline_utc':deadline,'encoder_lr':1e-5 if args.train_vision else None,
          'params':sum(p.numel() for p in model.parameters()),'selection':'lowest validation normalized active MSE, 16 windows/episode',
          'torch':torch.__version__,'optimizer':'AdamW, weight_decay=1e-6, grad_clip=1',
          'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('comparison_models.py'),Path(__file__).with_name('comparison_metrics.py')]}}
    (run/'config.json').write_text(json.dumps(conf,indent=2))
    writer=SummaryWriter(str(ROOT.parent/'runs'/args.name/'tensorboard'))
    groups=[{'params':model.net.parameters(),'lr':args.lr},{'params':model.encoder.parameters(),'lr':1e-5}] if args.train_vision else model.parameters()
    opt=torch.optim.AdamW(groups,lr=args.lr,weight_decay=1e-6)
    ema=copy.deepcopy(model).eval() if args.method=='dp' else None
    best=float('inf');losses=[];start=time.monotonic();ids=data.eval_ids('validation');stale=0
    base_done=False
    for step in range(1,args.steps+1):
        model.train();f,s,a=data.batch(random.choices(data.indices['train'],k=args.batch_size),features=args.method!='state')
        if args.zero_vision and f is not None:f=torch.zeros_like(f)
        if args.method=='state': loss=((model(s)-a)[:,:,active]**2).mean()
        elif args.method=='act':
            pred,(mu,lv)=model(f,s,a)
            recon=(pred-a).abs()[:,:,active].mean()
            kl=(-.5*(1+lv-mu.square()-lv.exp())).sum(1).mean()
            loss=recon+10.*kl
        else:
            noise=torch.randn_like(a);t=torch.randint(0,100,(len(a),),device='cuda')
            pred=model(schedule.add_noise(a,noise,t),t,model.encode(f,s))
            loss=((pred-noise)**2).mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();grad=nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(grad);opt.step();losses.append(float(loss.detach()))
        if ema is not None:
            with torch.no_grad():
                for ep,p in zip(ema.parameters(),model.parameters()):ep.lerp_(p,.01)
        if step==1 or step%500==0 or step==args.steps:
            m,p,a,s=evaluate(ema if ema is not None else model,args.method,data,ids,sampler,zero_vision=args.zero_vision)
            if not base_done:
                hold=np.repeat(s[:,None],16,axis=1)
                (run/'hold_validation.json').write_text(json.dumps(metrics(hold,a,s,data.norm),indent=2));base_done=True
            row={'step':step,'train_loss':float(np.mean(losses)),**m,'elapsed_seconds':time.monotonic()-start,
                 'peak_gpu_mib':torch.cuda.max_memory_allocated()/1024**2}
            with (run/'metrics.jsonl').open('a') as output:output.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            for k,v in row.items():
                if k!='step':writer.add_scalar(k,v,step)
            writer.flush();losses=[]
            if m['normalized_active_mse']<best:
                best=m['normalized_active_mse'];stale=0
                torch.save({'model':(ema or model).state_dict(),'config':conf,'norms':data.norm,'step':step,'optimizer':opt.state_dict(),'online_model':model.state_dict()},run/'best.pt')
                (run/'best_metrics.json').write_text(json.dumps(row,indent=2))
            else:stale+=1
            if args.patience and step>=4000 and stale>=args.patience:
                print('VALIDATION_PLATEAU_STOP',step,flush=True);break
        if time.time()>datetime.fromisoformat(deadline).timestamp():
            print('DEADLINE_REACHED',flush=True);break
    torch.save({'model':(ema or model).state_dict(),'config':conf,'norms':data.norm,'step':step,'optimizer':opt.state_dict(),'online_model':model.state_dict()},run/'last.pt')
    (run/'complete.json').write_text(json.dumps({'steps':step,'seconds':time.monotonic()-start,'best_validation':best}))
    writer.close();print('TRAINING_COMPLETE',args.name,flush=True)

if __name__=='__main__':main()
