import torch
from comparison_models import ACT,DP,StateMLP
torch.set_num_threads(4)
f=torch.randn(2,3,512,7,7);s=torch.randn(2,18);a=torch.randn(2,16,18)
act=ACT();out,(mu,lv)=act(f,s,a)
assert out.shape==a.shape and mu.shape==(2,32)
(out.square().mean()+mu.square().mean()+lv.square().mean()).backward()
assert act.net.transformer.decoder.layers[-1].linear1.weight.grad is not None
act.eval();out,_=act(f,s)
assert torch.isfinite(out).all()
dp=DP();out=dp(a,torch.tensor([0,99]),dp.encode(f,s))
assert out.shape==a.shape
out.square().mean().backward()
print('ACT_CVAE_AND_PRIOR_DP_UNET_FORWARD_BACKWARD_OK',flush=True)
