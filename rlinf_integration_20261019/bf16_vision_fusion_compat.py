"""v5: include the CPU XLA vision residual-to-LayerNorm fusion boundary."""
import torch
from rlinf.models.embodiment.openpi.modules import siglip
from bf16_fusion_compat import apply as gemma_apply
VERSION='jax_cpu_bf16_vision_and_gemma_fusion_v5'
def apply(model,weights_path):
    gemma_apply(model,weights_path)
    def ln(norm,x):
        xf=x.float();mean=xf.mean(-1,keepdim=True)
        var=torch.clamp((xf*xf).mean(-1,keepdim=True)-mean*mean,min=0)
        return ((xf-mean)*(torch.rsqrt(var+norm.eps)*norm.weight.float())+norm.bias.float()).bfloat16()
    def block(self,x):
        if self.training:raise RuntimeError('CPU compatibility has not been verified for training')
        y=ln(self.norm1,x);y,_=self.attn(y,y,y)
        middle=x.float()+y.float()
        y=self.mlp(ln(self.norm2,middle))
        return middle.bfloat16()+y
    siglip.Encoder1DBlock.forward=block
