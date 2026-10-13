"""Meaningful preflight: cached parity, encoder gradients/updates, frozen BN and split hash."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from comparison_models import ACT
from comparison_run import Data
R=Path('/nvme4/tower-challenge-training/comparison')
torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=True
assert hashlib.sha256((R/'data_protocol.json').read_bytes()).hexdigest()=='496fe9cf2c535e0676b082da7c0ab95a6fe3f3e73b42bf4ab9346d6ed5d76841'
data=Data();ids=data.indices['train'][100:108];f,s,a=data.batch(ids)
torch.manual_seed(42);cached=ACT().cuda().eval()
torch.manual_seed(42);visual=ACT(train_vision=True).cuda().eval()
data.set_raw_images(True);images,_,_=data.batch(ids)
with torch.no_grad():
 p=cached(f,s)[0];q=visual(images,s)[0]
 parity=float((p-q).abs().max());assert parity<.003,parity
 del cached
 active=torch.tensor(data.norm['active'],device='cuda')
 initial=visual.encoder[0].weight.detach().clone()
 bn={k:v.clone() for k,v in visual.encoder.named_buffers()}
opt=torch.optim.AdamW([{'params':visual.net.parameters(),'lr':1e-4},{'params':visual.encoder.parameters(),'lr':1e-5}],weight_decay=1e-6)
start=time.monotonic();losses=[];grads=[]
for step in range(32):
 visual.train();pred,(mu,lv)=visual(images,s,a)
 loss=(pred-a).abs()[:,:,active].mean()+10*(-.5*(1+lv-mu.square()-lv.exp())).sum(1).mean()
 assert torch.isfinite(loss)
 opt.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(visual.parameters(),1)
 assert torch.isfinite(grad)
 grads.append(float(visual.encoder[0].weight.grad.abs().max()));opt.step();losses.append(float(loss.detach()))
delta=float((visual.encoder[0].weight-initial).abs().max())
assert delta>0 and max(grads)>0
assert all(torch.equal(bn[k],v) for k,v in visual.encoder.named_buffers())
visual.eval()
with torch.no_grad():assert torch.isfinite(visual(images,s)[0]).all()
out={'status':'passed','steps':32,'batch_size':8,'cached_vs_raw_max_abs_normalized_prediction_difference':parity,
 'encoder_max_abs_weight_update':delta,'max_encoder_gradient':max(grads),'bn_statistics_unchanged':True,
 'seconds':time.monotonic()-start,'first_loss':losses[0],'last_loss':losses[-1],'peak_gpu_mib':torch.cuda.max_memory_allocated()/1024**2,
 'note':'Smoke uses training observations only; discarded model, no checkpoint selection or reported task score'}
(R/'overnight').mkdir(exist_ok=True)
(R/'overnight/preflight.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
