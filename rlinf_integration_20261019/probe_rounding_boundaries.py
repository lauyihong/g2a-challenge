"""Synthetic arithmetic diagnosis only; never policy outputs or validation grades."""
from common import *
import numpy as np
import jax
import jax.numpy as jnp
import torch
from safetensors import safe_open
torch.set_num_threads(4)
rng=np.random.default_rng(901)
x=rng.normal(size=(4096,72)).astype('float32')
a=jnp.asarray(x,jnp.bfloat16);b=torch.from_numpy(x).bfloat16()
def metric(a,b):
    d=np.asarray(a,dtype='float32')-np.asarray(b,dtype='float32')
    return {'max_abs':float(abs(d).max()),'different':int(np.count_nonzero(d)),'size':int(d.size)}
report={}
target=jax.jit(lambda a:a/jnp.sqrt(72).astype(a.dtype))(a)
report['divide']=metric(target,b.div(torch.tensor(np.sqrt(72),dtype=b.dtype)).float().numpy())
report['reciprocal_mul']=metric(target,(b*torch.tensor(1/8.5,dtype=b.dtype)).float().numpy())
y=jnp.asarray(rng.normal(size=x.shape),jnp.bfloat16);z=jnp.asarray(rng.normal(size=x.shape),jnp.bfloat16)
target=jax.jit(lambda a,y,z:a+y*z)(a,y,z)
yt=torch.tensor(np.asarray(y,dtype='float32')).bfloat16();zt=torch.tensor(np.asarray(z,dtype='float32')).bfloat16()
report['residual_separate']=metric(target,(b+yt*zt).float().numpy())
report['residual_fused']=metric(target,(b.float()+yt.float()*zt.float()).bfloat16().float().numpy())
with safe_open(str(HERE/'models/mt30000/model.safetensors'),framework='pt') as f:
    w=f.get_tensor('img.stem.weight');bias=f.get_tensor('img.stem.bias');pos=f.get_tensor('img.pos_embedding')
im=torch.tensor(np.load(HERE/'fixtures/case0.npz')['images'][:,0])
ref=np.load(HERE/'fixtures/v2/vision_jax.npz');target=ref['stem']
patch=im.reshape(1,16,14,16,14,3).permute(0,1,3,2,4,5).reshape(1,256,-1)
kernel=w.permute(0,2,3,1).reshape(1152,-1)
variants={'linear':torch.nn.functional.linear(patch,kernel,bias),'matmul_bias':patch@kernel.T+bias,
    'double':(patch.double()@kernel.double().T+bias.double()).float()}
for name,out in variants.items():
    report['stem_'+name]=metric(target.reshape(1,256,1152),out.numpy())
    report['encoder_'+name]=metric(torch.tensor(ref['with_posemb']).bfloat16().float().numpy(),(out+pos).bfloat16().float().numpy())
write_report('v2/rounding_boundaries.json',report);print(json.dumps(report),flush=True)
