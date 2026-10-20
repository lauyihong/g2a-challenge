"""Compare existing BF16 implementations at vision layer boundaries, train case 0."""
from common import *
import argparse
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('backend',choices=['jax','torch']);args=ap.parse_args()
f=dict(np.load(HERE/'fixtures/case0.npz'));image=f['images'][:,0]
dest=HERE/'fixtures/v2';dest.mkdir(exist_ok=True)
if args.backend=='jax':
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from openpi.models import model as M,pi0_config
    mc=pi0_config.Pi0Config(dtype='bfloat16',pi05=True,action_horizon=16,action_dim=32,max_token_len=128,discrete_state_input=True)
    m=mc.load(M.restore_params(CHECKPOINT/'params'),remove_extra_params=False);m.eval()
    graph,params=nnx.split(m);del m
    @jax.jit
    def trace(p,x):return nnx.merge(graph,p).PaliGemma.img(x,train=False)
    result,tree=trace(params,jnp.array(image))
    (HERE/'reports/v3').mkdir(exist_ok=True)
    (HERE/'reports/v3/vision_optimized_hlo.txt').write_text(trace.lower(params,jnp.array(image)).compile().as_text())
    out={}
    def flatten(d,p=''):
        for k,v in d.items():
            name=p+k
            if isinstance(v,dict):flatten(v,name+'/')
            else:out[name]=np.asarray(v,dtype=np.float32)
    flatten(tree);out['result']=np.asarray(result,dtype=np.float32)
    np.savez(dest/'vision_jax_hlo.npz',**out)
    print({k:list(v.shape) for k,v in out.items()},flush=True)
else:
    import torch
    from safetensors.torch import load_file
    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
    from bf16_rounding_compat import apply
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    config=json.loads((HERE/'models/mt30000/config.json').read_text());config['dtype']='bfloat16'
    with torch.device('meta'):m=Pi0(Pi0Config(**config),action_env_dim=16,action_chunk=16)
    wp=HERE/'models/mt30000/model.safetensors'
    m.load_state_dict(load_file(str(wp)),strict=True,assign=True);m.to_bfloat16_for_selected_params('bfloat16');apply(m,wp);m.eval()
    out={}
    def hook(name,tuple_out=False):
        def record(module,inputs,value):out[name]=(value[0] if tuple_out else value).float().numpy()
        return record
    m.img.stem.register_forward_hook(hook('stem_nchw'))
    m.img.encoder.register_forward_pre_hook(lambda module,inputs:out.update(encoder_input=inputs[0].float().numpy()))
    for i,layer in enumerate(m.img.encoder.layers):
        layer.attn.register_forward_hook(hook(f'encoder/block{i:02d}/sa',True))
        layer.mlp.register_forward_hook(hook(f'encoder/block{i:02d}/mlp'))
        layer.register_forward_hook(hook(f'encoder/block{i:02d}/+mlp'))
    m.img.encoder.register_forward_hook(hook('encoded'))
    with torch.inference_mode():out['result']=m.img(torch.from_numpy(image))[0].float().numpy()
    out['stem']=out.pop('stem_nchw').transpose(0,2,3,1)
    ref=dict(np.load(dest/'vision_jax.npz'))
    report={}
    for k,v in out.items():
        if k=='encoder_input':
            target=torch.from_numpy(ref['with_posemb']).bfloat16().float().numpy()
        else:target=ref[k]
        d=v.astype(np.float64)-target.astype(np.float64)
        report[k]={'max_abs':float(abs(d).max()),'rmse':float(np.sqrt((d*d).mean())),'different':int(np.count_nonzero(d)),'size':int(d.size)}
    np.savez(dest/'vision_torch.npz',**out)
    write_report('v2/vision_trace.json',report)
    print(json.dumps(report),flush=True)
