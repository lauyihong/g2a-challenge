"""Small four-view conditional action diffusion experiment, not the official DP implementation."""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from diffusers import DDPMScheduler, DDIMScheduler
from torch.utils.tensorboard import SummaryWriter

ROOT = Path('/nvme4/tower-challenge-training')

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(nn.Conv2d(3,32,5,2,2),nn.GroupNorm(8,32),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.GroupNorm(8,64),nn.SiLU(),
            nn.Conv2d(64,128,3,2,1),nn.GroupNorm(8,128),nn.SiLU(),
            nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(512,128))
        self.condition = nn.Sequential(nn.Linear(4*128+18,256), nn.SiLU(), nn.Linear(256,128))
        self.action_in = nn.Linear(18,128)
        self.position = nn.Parameter(torch.randn(1,16,128)*.02)
        self.time_mlp = nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,128))
        layer = nn.TransformerEncoderLayer(128,4,512,dropout=0.,batch_first=True,norm_first=True)
        self.decoder = nn.TransformerEncoder(layer,4,enable_nested_tensor=False)
        self.output = nn.Linear(128,18)

    def encode(self, images, state):
        b = images.shape[0]
        visual = self.vision(images.reshape(b*4,3,128,128)).reshape(b,-1)
        return self.condition(torch.cat([visual,state],dim=-1))

    def denoise(self, noisy, timestep, condition):
        freq = torch.exp(-math.log(10000)*torch.arange(64,device=noisy.device)/63)
        angle = timestep.float()[:,None]*freq[None]
        time_embedding = self.time_mlp(torch.cat([angle.sin(),angle.cos()],-1))
        x = self.action_in(noisy)+self.position+condition[:,None]+time_embedding[:,None]
        return self.output(self.decoder(x))

def load_data():
    episodes=[]
    for i in range(1,4):
        with np.load(ROOT/'prepared'/f'episode_{i}.npz') as f:
            episodes.append({k:f[k] for k in ['images','state','actions']})
    train = episodes[:2]
    def stats(key):
        x=np.concatenate([e[key] for e in train])
        return x.mean(0),np.maximum(x.std(0),1e-3)
    sm,ss=stats('state'); am,astd=stats('actions')
    norms={'state_mean':sm,'state_std':ss,'action_mean':am,'action_std':astd}
    for e in episodes:
        e['state']=(e['state']-sm)/ss
        e['actions']=(e['actions']-am)/astd
    return episodes,norms

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    seed=42
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(8)
    assert torch.cuda.is_available(), 'GPU required'
    device=torch.device('cuda')
    episodes,norms=load_data()
    train_ids=[(e,i) for e in range(2) for i in range(len(episodes[e]['state'])-15)]
    val_ids=[(2,i) for i in range(len(episodes[2]['state'])-15)]
    assert train_ids and val_ids
    run=ROOT/'runs'/'first_batch_dp_v0'
    run.mkdir(parents=True,exist_ok=False)
    config={'experiment':'small-data pipeline validation','model':'scratch CNN + conditional diffusion Transformer',
            'seed':seed,'steps':args.steps,'batch_size':args.batch_size,'image_size':128,'horizon':16,
            'action_dim':18,'frequency_hz':10,'train_episodes':[1,2],'validation_episodes':[3],
            'camera_order':['left_back_camera','right_front_camera','left_wrist_camera','back_wrist_camera'],
            'train_samples':len(train_ids),'validation_samples':len(val_ids),
            'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
            'dataset':json.loads((ROOT/'first_batch.json').read_text()),'learning_rate':1e-4}
    (run/'config.json').write_text(json.dumps(config,indent=2))
    writer=SummaryWriter(str(run/'tensorboard'))
    writer.add_text('experiment/config',json.dumps(config,indent=2),0)
    model=Policy().to(device); ema=copy.deepcopy(model).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-6)
    noise_schedule=DDPMScheduler(num_train_timesteps=100,beta_schedule='squaredcos_cap_v2',prediction_type='epsilon',clip_sample=False)
    sampler=DDIMScheduler.from_config(noise_schedule.config)
    print(json.dumps(config),flush=True)

    def batch(ids):
        image=np.stack([episodes[e]['images'][i] for e,i in ids])
        state=np.stack([episodes[e]['state'][i] for e,i in ids])
        actions=np.stack([episodes[e]['actions'][i:i+16] for e,i in ids])
        return (torch.tensor(image,device=device).permute(0,1,4,2,3).float()/127.5-1,
                torch.tensor(state,device=device),torch.tensor(actions,device=device))

    val_batch=batch([val_ids[i] for i in np.linspace(0,len(val_ids)-1,16,dtype=int)])
    generator=torch.Generator(device=device).manual_seed(123)
    fixed_noise=torch.randn(val_batch[2].shape,device=device,generator=generator)
    fixed_t=torch.arange(16,device=device)*6
    start=time.time(); losses=[]; best=float('inf')
    for step in range(1,args.steps+1):
        model.train()
        images,state,target=batch(random.choices(train_ids,k=args.batch_size))
        noise=torch.randn_like(target)
        t=torch.randint(0,100,(args.batch_size,),device=device)
        prediction=model.denoise(noise_schedule.add_noise(target,noise,t),t,model.encode(images,state))
        loss=nn.functional.mse_loss(prediction,noise)
        assert torch.isfinite(loss), 'Non-finite training loss'
        optimizer.zero_grad(set_to_none=True); loss.backward()
        gradient=nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(gradient)
        optimizer.step()
        with torch.no_grad():
            for ep,p in zip(ema.parameters(),model.parameters()): ep.lerp_(p,.01)
        losses.append(loss.item())
        if step==1 or step%100==0 or step==args.steps:
            with torch.no_grad():
                vi,vs,va=val_batch
                cond=ema.encode(vi,vs)
                vl=nn.functional.mse_loss(ema.denoise(noise_schedule.add_noise(va,fixed_noise,fixed_t),fixed_t,cond),fixed_noise).item()
                sampler.set_timesteps(20,device=device)
                sample=torch.randn(va.shape,device=device,generator=torch.Generator(device=device).manual_seed(321))
                for dt in sampler.timesteps:
                    eps=ema.denoise(sample,dt.expand(len(sample)),cond)
                    sample=sampler.step(eps,dt,sample).prev_sample
                assert torch.isfinite(sample).all(), 'Non-finite sampled action'
                mse=((sample-va)**2).mean().item()
            row={'step':step,'train_noise_mse':float(np.mean(losses)), 'validation_noise_mse':vl,
                 'validation_sample_normalized_mse':mse,'elapsed_seconds':time.time()-start}
            losses=[]
            with (run/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
            for key in ['train_noise_mse','validation_noise_mse','validation_sample_normalized_mse']:
                writer.add_scalar('loss/'+key,row[key],step)
            writer.add_scalar('system/gpu_memory_allocated_mib',torch.cuda.memory_allocated()/1024**2,step)
            writer.add_scalar('system/elapsed_seconds',row['elapsed_seconds'],step)
            writer.flush()
            checkpoint={'model':model.state_dict(),'ema':ema.state_dict(),'optimizer':optimizer.state_dict(),
                        'step':step,'norms':norms,'config':config,'scheduler':dict(noise_schedule.config)}
            torch.save(checkpoint,run/'latest.tmp')
            (run/'latest.tmp').replace(run/'latest.pt')
            if vl<best:
                best=vl; torch.save(checkpoint,run/'best.pt')
            np.savez(run/'validation_predictions.npz',predicted=sample.cpu().numpy()*norms['action_std']+norms['action_mean'],
                     target=va.cpu().numpy()*norms['action_std']+norms['action_mean'])
    (run/'complete.json').write_text(json.dumps({'steps':args.steps,'best_validation_noise_mse':best,'seconds':time.time()-start}))
    print('FIRST_BATCH_TRAINING_COMPLETE',flush=True)
    writer.close()

if __name__=='__main__':
    main()
