"""Explicit BF16 operation boundaries matching JAX 0.5.3 CPU arithmetic."""
import math
import torch

def gelu(x):
    if x.dtype!=torch.bfloat16:
        return torch.nn.functional.gelu(x,approximate='tanh')
    c=torch.tensor(math.sqrt(2/math.pi),dtype=x.dtype,device=x.device)
    k=torch.tensor(.044715,dtype=x.dtype,device=x.device)
    cube=(x*x)*x
    cdf=.5*(1+torch.tanh(c*(x+k*cube)))
    return x*cdf

def softmax(x):
    z=x-x.max(dim=-1,keepdim=True).values
    e=torch.exp(z)
    return e/e.sum(dim=-1,keepdim=True)
