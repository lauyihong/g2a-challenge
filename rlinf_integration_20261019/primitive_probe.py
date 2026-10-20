"""Isolate CPU BF16 arithmetic, using same inputs and no model/environment changes."""
from common import *
import inspect
import numpy as np
import torch
import torch.nn.functional as F
import jax
import jax.numpy as jnp
from flax import linen as nn

torch.set_num_threads(4)
rng=np.random.default_rng(381)
def diff(a,b):
    a,b=np.asarray(a,dtype=np.float32),np.asarray(b,dtype=np.float32)
    d=a-b
    return dict(max_abs=float(np.abs(d).max()),rmse=float(np.sqrt(np.mean(d*d))),
                unequal=int(np.count_nonzero(d)),elements=int(d.size))
def nt(x): return x.detach().float().numpy()
def manual_gelu(x):
    return (0.5*x)*(1+torch.tanh(0.7978845608028654*(x+0.044715*x*x*x)))
x=np.linspace(-8,8,65536,dtype=np.float32)
jx=jnp.array(x,dtype=jnp.bfloat16)
tx=torch.from_numpy(x).to(torch.bfloat16)
jg=jax.jit(jax.nn.gelu)(jx)
report={'utc':now(),'gelu_tanh':diff(jg,nt(F.gelu(tx,approximate='tanh'))),
    'gelu_stepwise':diff(jg,nt(manual_gelu(tx))),
    'gelu_jax_eager_vs_jit':diff(jax.nn.gelu(jx),jg),
    'jax_gelu_source':inspect.getsource(jax.nn.gelu)}
x=rng.standard_normal((2,16,256)).astype(np.float32)
w=rng.standard_normal((256,768)).astype(np.float32)*.1
b=rng.standard_normal(768).astype(np.float32)*.1
jx,jw,jb=[jnp.array(v,dtype=jnp.bfloat16) for v in [x,w,b]]
tx,tw,tb=[torch.from_numpy(v).to(torch.bfloat16) for v in [x,w,b]]
ref=jax.jit(lambda a,w,b:a@w+b)(jx,jw,jb)
report['dense_fused_bias']=diff(ref,nt(F.linear(tx,tw.T,tb)))
report['dense_separate_bias']=diff(ref,nt(F.linear(tx,tw.T)+tb))
ref=jax.jit(lambda a:jax.nn.softmax(a,axis=-1))(jx)
report['softmax_bf16']=diff(ref,nt(F.softmax(tx,dim=-1)))
report['softmax_fp32_then_cast']=diff(ref,nt(F.softmax(tx.float(),dim=-1).to(torch.bfloat16)))
write_report('v2/primitives.json',report)
print(json.dumps(report,indent=2))
