"""First Gemma layer isolation on a shared train-case prefix and suffix.

Reference activations are diagnostics, not deployable policy inputs or parity evidence.
"""
from common import *
import argparse
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('backend',choices=['jax','torch']);args=ap.parse_args()
outdir=HERE/'fixtures/v3';outdir.mkdir(exist_ok=True)
f=dict(np.load(HERE/'fixtures/case0.npz'))
prefix=np.load(HERE/'fixtures/jax_bfloat16_case0.npz')['prefix']
pm=np.concatenate([np.repeat(f['image_masks'],256,axis=1),f['token_masks']],axis=1)
pp=np.cumsum(pm,axis=1)-1
pa=pm[:,None,:,None]&pm[:,None,None,:]
sp=pm.sum(axis=-1)[:,None]+np.arange(16)[None]
sa=np.concatenate([np.broadcast_to(pm[:,None,None,:],(1,1,16,pm.shape[1])),np.ones((1,1,16,16),bool)],axis=-1)

def flatten(tree,path='',out=None):
    if out is None:out={}
    if isinstance(tree,dict):
        for k,v in tree.items():flatten(v,path+'/'+k,out)
    elif isinstance(tree,(list,tuple)):
        for i,v in enumerate(tree):flatten(v,path+'/'+str(i),out)
    elif tree is not None:out[path]=np.asarray(tree,dtype=np.float32)
    return out

if args.backend=='jax':
    import jax
    import jax.numpy as jnp
    import flax.linen as nn
    from flax import nnx
    from openpi.models import gemma as G,model as M,pi0_config
    from tower_adapter import IMAGE_KEYS
    from rlinf.utils.ckpt_convertor.openpi.jax_to_openpi import _load_jax_params
    print('RESTORE',flush=True)
    raw=_load_jax_params(CHECKPOINT)
    lp=jax.tree.map(lambda x:jnp.asarray(x[0]),raw['PaliGemma']['llm']['layers'])
    mc=pi0_config.Pi0Config(dtype='bfloat16',pi05=True,action_horizon=16,action_dim=32,max_token_len=128,discrete_state_input=True)
    m=mc.load(raw,remove_extra_params=False);m.eval();del raw
    graph,params=nnx.split(m);del m
    obs=M.Observation(images={k:jnp.array(f['images'][:,i]) for i,k in enumerate(IMAGE_KEYS)},image_masks={k:jnp.array(f['image_masks'][:,i]) for i,k in enumerate(IMAGE_KEYS)},state=jnp.array(f['state']),tokenized_prompt=jnp.array(f['tokens']),tokenized_prompt_mask=jnp.array(f['token_masks']))
    @jax.jit
    def suffix(p):return nnx.merge(graph,p).embed_suffix(obs,jnp.array(f['noise']),jnp.ones((1,),jnp.float32))
    sx,_,_,cond=suffix(params)
    np.savez(outdir/'gemma_context.npz',prefix=prefix,suffix=np.asarray(sx),cond=np.asarray(cond),pm=pm,pp=pp,pa=pa,sp=sp,sa=sa)
    block=G.Block(configs=(G.get_config('gemma_2b'),G.get_config('gemma_300m')))
    def intercepted(*args):
        inputs={}
        def intercept(next_fun,call_args,kwargs,context):
            if context.method_name=='__call__' and context.module.name:
                name=context.module.name
                if name.startswith(('pre_attention_norm','pre_ffw_norm','mlp')):inputs[name]=call_args[0]
            return next_fun(*call_args,**kwargs)
        with nn.intercept_methods(intercept):
            result,inter=block.apply(*args,capture_intermediates=True,mutable=['intermediates'])
        inter['inputs']=inputs
        return result,inter
    @jax.jit
    def pre(p,x):return intercepted({'params':p},[x,None],None,jnp.array(pp),jnp.array(pa),[None,None])
    (px,cache),inter=pre(lp,jnp.asarray(prefix,jnp.bfloat16))
    out=flatten(inter);out.update(flatten(px,'/result'));out.update(flatten(cache,'/cache'))
    np.savez(outdir/'gemma_jax_prefix_inputs.npz',**out)
    @jax.jit
    def suf(p,x,c,kv):return intercepted({'params':p},[None,x],kv,jnp.array(sp),jnp.array(sa),[None,c])
    (xx,kv),inter=suf(lp,sx.astype(jnp.bfloat16),cond,cache)
    (HERE/'reports/v3').mkdir(exist_ok=True)
    (HERE/'reports/v3/gemma_suffix_optimized_hlo.txt').write_text(suf.lower(lp,sx.astype(jnp.bfloat16),cond,cache).compile().as_text())
    out=flatten(inter);out.update(flatten(xx,'/result'));out.update(flatten(kv,'/cache'))
    np.savez(outdir/'gemma_jax_suffix_inputs.npz',**out)
    print('JAX_KEYS',list(out),flush=True)
else:
    import torch
    from safetensors.torch import load_file
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from bf16_restored_compat import apply
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    cfg=json.loads((HERE/'models/mt30000/config.json').read_text());cfg['dtype']='bfloat16'
    with torch.device('meta'):m=Pi0(Pi0Config(**cfg),action_env_dim=16,action_chunk=16)
    wp=HERE/'models/mt30000/model.safetensors';m.load_state_dict(load_file(str(wp)),strict=True,assign=True)
    m.to_bfloat16_for_selected_params('bfloat16');apply(m,wp);m.eval()
    c=dict(np.load(outdir/'gemma_context.npz'));layer=m.llm.layers[0];record={}
    def hook(name):
        def capture(module,inputs,value):
            def cv(v):
                if isinstance(v,(tuple,list)):return [cv(t) for t in v]
                return None if v is None else v.float().numpy()
            record.update(flatten(cv(value),name))
        return capture
    for i in [0,1]:
        tail='' if i==0 else '_1'
        for kind,mod in [('pre_attention_norm',layer.pre_attention_norms[i]),('pre_ffw_norm',layer.pre_ffw_norms[i]),('mlp',layer.mlps[i])]:
            mod.register_forward_hook(hook('/intermediates/'+kind+tail+'/__call__/0'))
            mod.register_forward_pre_hook(lambda mod,inputs,name=kind+tail:record.update({'/inputs/'+name:inputs[0].float().numpy()}))
    layer.attn.register_forward_hook(hook('/intermediates/attn/__call__/0'))
    reports={}
    with torch.inference_mode():
        for mode in ['prefix','suffix']:
            record.clear()
            if mode=='prefix':
                xs=[torch.tensor(c['prefix']).bfloat16(),None];cache=None;pos=c['pp'];mask=c['pa'];conds=[None,None]
            else:
                refp=np.load(outdir/'gemma_jax_prefix.npz')
                cache=tuple(torch.tensor(refp[f'/cache/{i}']).bfloat16() for i in [0,1])
                xs=[None,torch.tensor(c['suffix']).bfloat16()];pos=c['sp'];mask=c['sa'];conds=[None,torch.tensor(c['cond'])]
            result,kv=layer(xs,cache,torch.tensor(pos),torch.tensor(mask),conds)
            hook('/result')(None,None,result);hook('/cache')(None,None,kv)
            ref=dict(np.load(outdir/f'gemma_jax_{mode}_inputs.npz'));metrics={}
            for k,v in record.items():
                if k not in ref:continue
                d=v.astype(np.float64)-ref[k].astype(np.float64)
                metrics[k]={'max_abs':float(abs(d).max()),'rmse':float(np.sqrt((d*d).mean())),'different':int(np.count_nonzero(d)),'size':int(d.size)}
            reports[mode]=metrics
            np.savez(outdir/f'gemma_torch_{mode}_inputs.npz',**record)
    write_report('v3/gemma_layer0_inputs.json',{'utc':now(),'diagnostic_only':True,'metrics':reports})
    print(json.dumps(reports),flush=True)
