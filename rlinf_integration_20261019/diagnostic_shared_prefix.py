"""Localize errors after vision; reference activations make this NON-end-to-end."""
from bf16_restored_compat import apply as restored_apply
import numpy as np
import torch
import types
from common import HERE
VERSION='diagnostic_reference_prefix_only_NOT_end_to_end'
def apply(model,weights_path):
    restored_apply(model,weights_path)
    ref=torch.tensor(np.load(HERE/'fixtures/jax_bfloat16_case0.npz')['prefix'])
    original=model.embed_prefix
    def embed(self,obs):
        _,mask,ar=original(obs)
        return ref,mask,ar
    model.embed_prefix=types.MethodType(embed,model)
