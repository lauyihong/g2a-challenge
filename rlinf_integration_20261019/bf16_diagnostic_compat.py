"""Source-derived BF16 diagnostic: preserve JAX embedding/norm parameter precision.

Separate from the validated FP32 core. Must pass its own numerical gates before
being used. No vendor/source checkpoint mutation and no global F.linear patch.
"""
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from rlinf.models.embodiment.openpi.modules import gemma,siglip

VERSION='jax_bf16_norms_v1'

def apply(model,weights_path):
    weights=load_file(str(weights_path))
    # The original JAX token table is fp32. Scaling occurs before embed_dtype cast.
    model.llm.embedder.embedding.weight.data=weights['llm.embedder.embedding.weight']
    for name,param in model.img.named_parameters():
        if '.norm' in name or name.startswith('encoder.norm.'):
            param.data=weights['img.'+name]

    def layer_norm(norm,x):
        xf=x.float()
        mean=xf.mean(dim=-1,keepdim=True)
        var=torch.clamp((xf*xf).mean(dim=-1,keepdim=True)-mean*mean,min=0)
        mul=torch.rsqrt(var+norm.eps)*norm.weight.float()
        return ((xf-mean)*mul+norm.bias.float()).to(x.dtype)

    def vision_block(self,x):
        y=layer_norm(self.norm1,x)
        y,_=self.attn(y,y,y)
        x=x+self.dropout1(y)
        y=self.mlp(layer_norm(self.norm2,x))
        return x+self.dropout2(y)

    def vision_encoder(self,x):
        if self.training and self.gradient_checkpointing:
            raise RuntimeError('Diagnostic BF16 compatibility has not been approved for training')
        for layer in self.layers:
            x=layer(x)
        return layer_norm(self.norm,x)

    def rms_norm(self,x,cond=None):
        dtype=x.dtype
        xf=x.float()
        normed=xf*torch.rsqrt((xf*xf).mean(dim=-1,keepdim=True)+1e-6)
        if not self.adaptive:
            return (normed*(1+self.scale.float())).to(dtype),None
        # JAX nn.Dense(dtype=x.dtype): projection and modulation are low precision.
        mod=F.linear(cond.to(dtype),self.ada_modulation.weight.to(dtype),None)
        mod=mod+self.ada_modulation.bias.to(dtype)
        scale,shift,gate=mod.chunk(3,dim=-1)
        if x.ndim==3:
            scale,shift,gate=scale[:,None],shift[:,None],gate[:,None]
        return (normed*(1+scale).float()+shift.float()).to(dtype),gate

    siglip.Encoder1DBlock.forward=vision_block
    siglip.Encoder.forward=vision_encoder
    gemma.RMSNorm.forward=rms_norm
