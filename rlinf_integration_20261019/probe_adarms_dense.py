"""Check captured Dense precision before changing normalization semantics."""
from common import *
import numpy as np
import torch
import jax
import jax.numpy as jnp
from safetensors import safe_open
from openpi.models import gemma as G
torch.set_num_threads(4)
r=dict(np.load(HERE/'fixtures/v3/gemma_jax_suffix_inputs.npz'))
c=dict(np.load(HERE/'fixtures/v3/gemma_context.npz'))
def metric(a,b):
    d=np.asarray(a,dtype=np.float32).astype('float64')-np.asarray(b,dtype=np.float32).astype('float64')
    return {'max_abs':float(abs(d).max()),'rmse':float(np.sqrt((d*d).mean())),'different':int(np.count_nonzero(d)),'size':int(d.size)}
report={}
with safe_open(str(HERE/'models/mt30000/model.safetensors'),framework='pt') as f:
    for kind in ['pre_attention_norm','pre_ffw_norm']:
        name=kind+'_1';prefix='llm.layers.0.'+kind+'s.1.ada_modulation.'
        w=f.get_tensor(prefix+'weight');bias=f.get_tensor(prefix+'bias')
        mod=torch.nn.functional.linear(torch.tensor(c['cond']).bfloat16(),w.bfloat16(),None)+bias.bfloat16()
        target=r['/intermediates/'+name+'/Dense_0/__call__/0']
        entry={'modulation':metric(mod.float().numpy(),target)}
        for i,k in enumerate(['scale','shift','gate']):entry[k]=metric(mod[:,i*1024:(i+1)*1024].float().numpy(),target[:,i*1024:(i+1)*1024])
        for k in ['/inputs/'+name,'/intermediates/'+name+'/Dense_0/__call__/0','/intermediates/'+name+'/__call__/0/0']:
            entry[k+'_bf16_roundtrip']=metric(torch.tensor(r[k]).bfloat16().float().numpy(),r[k])
        norm=G.RMSNorm()
        p={'Dense_0':{'kernel':jnp.array(w.numpy().T),'bias':jnp.array(bias.numpy())}}
        fn=jax.jit(lambda p,x,c:norm.apply({'params':p},x,c))
        args=(p,jnp.array(r['/inputs/'+name],jnp.bfloat16),jnp.array(c['cond']))
        result=fn(*args)[0]
        entry['standalone_original_jax_norm']=metric(result,r['/intermediates/'+name+'/__call__/0/0'])
        (HERE/'reports/v3').mkdir(exist_ok=True)
        (HERE/f'reports/v3/{name}_optimized_hlo.txt').write_text(fn.lower(*args).compile().as_text())
        report[name]=entry
write_report('v3/adaptive_dense.json',report);print(json.dumps(report),flush=True)
