"""v2 compatibility: reproduce observed JAX BF16 operation boundaries.

No vendor patch, no checkpoint changes. Implements differentiable torch ops.
CPU parity is a prerequisite, not evidence of GPU parity or RL training fitness.
"""
import math
import types
import torch
import torch.nn.functional as F
from rlinf.models.embodiment.openpi.modules import siglip,utils,model as M
from bf16_diagnostic_compat import apply as norms_apply
from bf16_ops import gelu,softmax

VERSION='jax_bf16_rounding_v2'

def apply(model,weights_path):
    norms_apply(model,weights_path)
    utils.set_torch_compile(False)
    utils._gelu_glu_eager=lambda gate,value:gelu(gate)*value
    def linear(self,x):
        result=F.linear(x,self.weight,None)
        return result if self.bias is None else result+self.bias
    for m in model.img.modules():
        if isinstance(m,torch.nn.Linear):
            m.forward=types.MethodType(linear,m)
    def mlp(self,x):
        return self.fc2(self.dropout(gelu(self.fc1(x))))
    siglip.MlpBlock.forward=mlp

    def attention(self,query,key,value,**kwargs):
        assert query is key and key is value, 'Expected unmasked vision self-attention'
        assert not kwargs.get('attn_mask') and not kwargs.get('key_padding_mask')
        b,t,d=query.shape
        h=self.num_heads
        hd=d//h
        wq,wk,wv=self.in_proj_weight.chunk(3,dim=0)
        bq,bk,bv=self.in_proj_bias.chunk(3,dim=0)
        q=(F.linear(query,wq)+bq).reshape(b,t,h,hd)
        k=(F.linear(key,wk)+bk).reshape(b,t,h,hd)
        v=(F.linear(value,wv)+bv).reshape(b,t,h,hd)
        q=q/torch.tensor(math.sqrt(hd),dtype=q.dtype,device=q.device)
        scores=torch.einsum('bqhd,bkhd->bhqk',q,k)
        probs=softmax(scores)
        out=torch.einsum('bhqk,bkhd->bqhd',probs,v).reshape(b,t,d)
        return self.out_proj(out),None
    for m in model.img.modules():
        if isinstance(m,torch.nn.MultiheadAttention):
            m.forward=types.MethodType(attention,m)

    def sample_actions(self,observation,*,num_steps=10,noise=None,rng=None):
        observation=M.preprocess_observation(observation,train=False)
        b=observation.state.shape[0]
        if noise is None:
            noise=torch.randn(b,self.action_horizon,self.action_dim,device=observation.state.device,generator=rng)
        _,mask,cache=self.build_prefix_cache(observation)
        x=noise
        dt=torch.tensor(-1.0/num_steps,dtype=torch.float32,device=x.device)
        t=torch.tensor(1.0,dtype=torch.float32,device=x.device)
        for _ in range(num_steps):
            suffix=self.run_suffix(observation,x,t.expand(b),cache,mask)
            x=x+dt*self.velocity_from_suffix(suffix)
            t=t+dt
        return x
    model.sample_actions=types.MethodType(sample_actions,model)
