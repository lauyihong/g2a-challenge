"""Independent inverse tensor mappings; exact comparison of every source element."""
from common import *
import numpy as np
from safetensors import safe_open
from rlinf.utils.ckpt_convertor.openpi.jax_to_openpi import _load_jax_params

tree = _load_jax_params(CHECKPOINT)
def flatten(t,p=''):
    for k,v in t.items():
        name = f'{p}/{k}'.strip('/')
        if isinstance(v,dict):
            yield from flatten(v,name)
        else:
            yield name,np.asarray(v)
source = dict(flatten(tree))
covered = {k:0 for k in source}
keys = set()
weights = safe_open(str(HERE/'models/mt30000/model.safetensors'),framework='np')
def w(k):
    keys.add(k)
    return weights.get_tensor(k)
def check(path,value,index=None):
    ref = source[path] if index is None else source[path][index]
    assert ref.shape==value.shape and np.array_equal(ref,value), (path,index,ref.shape,value.shape)
    covered[path] += ref.size
check('PaliGemma/img/embedding/kernel',w('img.stem.weight').transpose(2,3,1,0))
check('PaliGemma/img/embedding/bias',w('img.stem.bias'))
check('PaliGemma/img/pos_embedding',w('img.pos_embedding'))
for kind,leaf in [('weight','scale'),('bias','bias')]:
    check(f'PaliGemma/img/Transformer/encoder_norm/{leaf}',w(f'img.encoder.norm.{kind}'))
check('PaliGemma/img/head/kernel',w('img.head.weight').T)
check('PaliGemma/img/head/bias',w('img.head.bias'))
for i in range(27):
    p=f'img.encoder.layers.{i}'
    s='PaliGemma/img/Transformer/encoderblock'
    for j in [0,1]:
        for kind,leaf in [('weight','scale'),('bias','bias')]:
            check(f'{s}/LayerNorm_{j}/{leaf}',w(f'{p}.norm{j+1}.{kind}'),i)
        check(f'{s}/MlpBlock_0/Dense_{j}/kernel',w(f'{p}.mlp.fc{j+1}.weight').T,i)
        check(f'{s}/MlpBlock_0/Dense_{j}/bias',w(f'{p}.mlp.fc{j+1}.bias'),i)
    qkv=w(f'{p}.attn.in_proj_weight')
    bias=w(f'{p}.attn.in_proj_bias')
    for j,name in enumerate(['query','key','value']):
        key=f'{s}/MultiHeadDotProductAttention_0/{name}'
        check(key+'/kernel',qkv[j*1152:(j+1)*1152].T.reshape(source[key+'/kernel'].shape[1:]),i)
        check(key+'/bias',bias[j*1152:(j+1)*1152].reshape(source[key+'/bias'].shape[1:]),i)
    key=f'{s}/MultiHeadDotProductAttention_0/out'
    check(key+'/kernel',w(f'{p}.attn.out_proj.weight').T.reshape(source[key+'/kernel'].shape[1:]),i)
    check(key+'/bias',w(f'{p}.attn.out_proj.bias'),i)
check('PaliGemma/llm/embedder/input_embedding',w('llm.embedder.embedding.weight'))
for i in range(18):
    for e,width in [(0,2048),(1,1024)]:
        suffix='' if e==0 else '_1'
        p=f'llm.layers.{i}'
        s='PaliGemma/llm/layers'
        check(f'{s}/attn/q_einsum{suffix}/w',w(f'{p}.attn.q_proj.{e}.weight').reshape(8,256,width).transpose(0,2,1),i)
        kv=np.stack([w(f'{p}.attn.k_proj.{e}.weight').T,w(f'{p}.attn.v_proj.{e}.weight').T])[:,None]
        check(f'{s}/attn/kv_einsum{suffix}/w',kv,i)
        check(f'{s}/attn/attn_vec_einsum{suffix}/w',w(f'{p}.attn.o_proj.{e}.weight').T.reshape(8,256,width),i)
        check(f'{s}/mlp{suffix}/gating_einsum',w(f'{p}.mlps.{e}.w_gating'),i)
        check(f'{s}/mlp{suffix}/linear',w(f'{p}.mlps.{e}.w_linear'),i)
        for name,pt in [('pre_attention_norm','pre_attention_norms'),('pre_ffw_norm','pre_ffw_norms')]:
            if e==0:
                check(f'{s}/{name}/scale',w(f'{p}.{pt}.0.scale'),i)
            else:
                check(f'{s}/{name}_1/Dense_0/kernel',w(f'{p}.{pt}.1.ada_modulation.weight').T,i)
                check(f'{s}/{name}_1/Dense_0/bias',w(f'{p}.{pt}.1.ada_modulation.bias'),i)
check('PaliGemma/llm/final_norm/scale',w('llm.final_norms.0.scale'))
check('PaliGemma/llm/final_norm_1/Dense_0/kernel',w('llm.final_norms.1.ada_modulation.weight').T)
check('PaliGemma/llm/final_norm_1/Dense_0/bias',w('llm.final_norms.1.ada_modulation.bias'))
for name in ['action_in_proj','action_out_proj','time_mlp_in','time_mlp_out']:
    for kind,leaf in [('weight','kernel'),('bias','bias')]:
        p=f'{name}/{leaf}'
        if p not in source:
            p+='/value'
        val=w(f'{name}.{kind}')
        check(p,val.T if kind=='weight' else val)
assert all(covered[k]==v.size for k,v in source.items()), 'Incomplete or repeated source coverage'
assert keys==set(weights.keys()), 'Unaccounted output tensors'
report={'utc':now(),'passed':True,'source_leaves':len(source),'converted_tensors':len(keys),
        'elements_exact':sum(covered.values()),'source_coverage':covered,
        'note':'Independent inverse reshape/transpose/stack compared to every original source element; all bit-exact'}
write_report('inverse_mapping.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='source_coverage'}),flush=True)
