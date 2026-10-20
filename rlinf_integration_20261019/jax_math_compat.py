"""Named process-local FP32 compatibility patch for the frozen JAX checkpoint.

RLinf pin 196d40b uses exact GELU in SigLIP and Gemma, while this project's
Flax implementation uses tanh-approximate GELU. No weights or vendor files change.
BF16 equivalence must be checked independently; this is not a BF16 guarantee.
"""
import torch.nn.functional as F
from rlinf.models.embodiment.openpi.modules import utils, siglip

VERSION = 'jax_gelu_tanh_v1'

def apply():
    utils.set_torch_compile(False)
    def gelu_glu(gate,value):
        return F.gelu(gate,approximate='tanh')*value
    def vision_mlp(self,x):
        x=self.fc1(x)
        x=F.gelu(x,approximate='tanh')
        return self.fc2(self.dropout(x))
    utils._gelu_glu_eager=gelu_glu
    siglip.MlpBlock.forward=vision_mlp
