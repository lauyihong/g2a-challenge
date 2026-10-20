"""v3: restore true FP32 values, not BF16 values merely cast back to FP32."""
from bf16_rounding_compat import apply as rounding_apply
from safetensors.torch import load_file

VERSION='jax_bf16_restore_fp32_v3'

def apply(model,weights_path):
    rounding_apply(model,weights_path)
    weights=load_file(str(weights_path))
    selectors=('img.stem.weight','img.stem.bias','img.pos_embedding',
        'pre_attention_norms','pre_ffw_norms','final_norms')
    for name,param in model.named_parameters():
        if name.startswith(('img.','llm.')) and any(s in name for s in selectors):
            param.data=weights[name]
