"""Disambiguate adaptive normalization with actual captured inputs/modulation."""
from common import *
import numpy as np
import torch
import jax
import jax.numpy as jnp
torch.set_num_threads(4)
r=dict(np.load(HERE/'fixtures/v3/gemma_jax_suffix_inputs.npz'))
report={}
def metric(a,b):
    d=np.asarray(a,dtype=np.float32).astype('float64')-np.asarray(b,dtype=np.float32).astype('float64')
    return {'max_abs':float(abs(d).max()),'rmse':float(np.sqrt((d*d).mean())),'different':int(np.count_nonzero(d)),'size':int(d.size)}
for kind in ['pre_attention_norm_1','pre_ffw_norm_1']:
    x=torch.tensor(r['/inputs/'+kind]).bfloat16();xf=x.float()
    mod=torch.tensor(r['/intermediates/'+kind+'/Dense_0/__call__/0']).bfloat16()
    scale,shift,gate=mod[:,None,:].chunk(3,-1)
    ref=r['/intermediates/'+kind+'/__call__/0/0']
    var=(xf*xf).mean(-1,keepdim=True)
    rs=torch.rsqrt(var+1e-6);rec=1/torch.sqrt(var+1e-6)
    variants={}
    for invname,inv in [('rsqrt',rs),('reciprocal_sqrt',rec)]:
        n=xf*inv
        variants[invname+'_bf16_scale']=((n*(1+scale).float())+shift.float()).bfloat16()
        variants[invname+'_fp32_scale']=((n*(1+scale.float()))+shift.float()).bfloat16()
        variants[invname+'_bf16_norm']=((n.bfloat16()*(1+scale))+shift).bfloat16()
    @jax.jit
    def fn(x,mod):
        dtype=x.dtype;v=jnp.mean(jnp.square(x.astype(jnp.float32)),axis=-1,keepdims=True)
        n=x*jnp.reciprocal(jnp.sqrt(v+1e-6))
        s,sh,g=jnp.split(mod[:,None,:],3,axis=-1)
        return (n*(1+s)+sh).astype(dtype)
    j=fn(jnp.array(x.float().numpy(),jnp.bfloat16),jnp.array(mod.float().numpy(),jnp.bfloat16))
    report[kind]={k:metric(v.float().numpy(),ref) for k,v in variants.items()}
    report[kind]['jax_reconstructed']=metric(j,ref)
write_report('v3/adaptive_norm_semantics.json',report);print(json.dumps(report),flush=True)
