from common import *
import numpy as np
import torch
import jax
import jax.numpy as jnp
from bf16_ops import gelu,softmax
torch.set_num_threads(4)
def diff(a,b):
    d=np.asarray(a,dtype=np.float32)-b.float().numpy()
    return dict(max_abs=float(abs(d).max()),rmse=float(np.sqrt((d*d).mean())),unequal=int(np.count_nonzero(d)))
x=np.linspace(-8,8,65536,dtype=np.float32)
jx=jnp.array(x,dtype=jnp.bfloat16);tx=torch.tensor(x).bfloat16()
out={'utc':now(),'gelu':diff(jax.jit(jax.nn.gelu)(jx),gelu(tx))}
x=np.random.default_rng(381).standard_normal((2,16,256)).astype(np.float32)
jx=jnp.array(x,dtype=jnp.bfloat16);tx=torch.tensor(x).bfloat16()
out['softmax']=diff(jax.jit(lambda x:jax.nn.softmax(x,axis=-1))(jx),softmax(tx))
write_report('v2/primitives_explicit_rounding.json',out)
print(json.dumps(out))
