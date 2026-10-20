"""CPU candidate matching observed XLA residual-to-norm fusion boundaries.

Derived from the optimized first-layer HLO, not an assumed universal GPU rule.
Evaluation only until full numerical gates and gradient validation pass.
"""
import torch
import torch.nn.functional as F
from rlinf.models.embodiment.openpi.modules import gemma
from bf16_restored_compat import apply as restore_apply
VERSION='jax_cpu_bf16_residual_fusion_v4'

def apply(model,weights_path):
    restore_apply(model,weights_path)
    def rms(self,x,cond=None):
        dtype=torch.bfloat16;xf=x.float()
        normed=xf*torch.rsqrt((xf*xf).mean(-1,keepdim=True)+1e-6)
        if not self.adaptive:return (normed*(1+self.scale.float())).to(dtype),None
        mod=F.linear(cond.to(dtype),self.ada_modulation.weight.to(dtype),None)+self.ada_modulation.bias.to(dtype)
        scale,shift,gate=mod[:,None,:].chunk(3,-1)
        # CPU HLO removes the BF16 cast after 1+scale before FP32 modulation.
        return (normed*(1+scale.float())+shift.float()).to(dtype),gate
    def block(self,xs,kv_cache,positions,attn_mask,adarms_cond,skip_prefix_ffn=False,prefix_requires_grad=True):
        if self.training:raise RuntimeError('CPU fusion compatibility is evaluation-only')
        pre=[];gates=[]
        for i,x in enumerate(xs):
            n,g=self.pre_attention_norms[i](x,adarms_cond[i]) if x is not None else (None,None)
            pre.append(n);gates.append(g)
        ys,kv_cache=self.attn(pre,positions,attn_mask,kv_cache)
        # Keep full sum for RMS variance/input. The residual branch is rounded
        # before the later FFN addition, as seen in the optimized XLA graph.
        middle=[None if x is None else x.float()+(y if g is None else y*g).float()
            for x,y,g in zip(xs,ys,gates)]
        if skip_prefix_ffn:middle[0]=None
        result=[]
        for i,x in enumerate(middle):
            if x is None:result.append(None);continue
            n,g=self.pre_ffw_norms[i](x,adarms_cond[i]);y=self.mlps[i](n)
            result.append(x.bfloat16()+(y if g is None else y*g))
        return result,kv_cache
    gemma.RMSNorm.forward=rms
    gemma.Block.forward=block
