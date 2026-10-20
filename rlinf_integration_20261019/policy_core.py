"""Isolated model-only candidate for subsequent v007 integration.

This is not a server and does not start an environment. Explicit noise is required
so callers cannot accidentally claim JAX/PyTorch seed-stream equivalence.
"""
from common import HERE
import json
import numpy as np
import torch
from safetensors.torch import load_file
from rlinf.models.embodiment.openpi.pi0 import Pi0
from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
from rlinf.models.embodiment.openpi.modules.model import Observation
from tower_adapter import TowerAdapter, IMAGE_KEYS, to_v007_actions
from jax_math_compat import apply, VERSION

class TowerPi05Core:
    def __init__(self, assets=None, tokenizer=None):
        assets=HERE/'models/mt30000' if assets is None else assets
        tokenizer=HERE/'cache/openpi/big_vision/paligemma_tokenizer.model' if tokenizer is None else tokenizer
        config=json.loads((assets/'config.json').read_text())
        config['dtype']='float32'
        apply()
        with torch.device('meta'):
            self.model=Pi0(Pi0Config(**config),action_env_dim=16,action_chunk=16)
        self.model.load_state_dict(load_file(str(assets/'model.safetensors')),strict=True,assign=True)
        self.model.eval()
        self.adapter=TowerAdapter(assets,tokenizer)
        self.math_variant=VERSION

    @torch.inference_mode()
    def predict_encoded(self, encoded, noise, num_steps=10):
        noise=np.asarray(noise)
        if noise.shape!=(len(encoded['state']),16,32) or noise.dtype!=np.float32 or not np.isfinite(noise).all():
            raise ValueError('Provide explicit finite float32 [B,16,32] noise')
        if num_steps not in [1,10]:
            raise ValueError('Only verified 1/10 step samplers supported at this stage')
        obs=Observation(images={k:torch.from_numpy(encoded['images'][:,i]) for i,k in enumerate(IMAGE_KEYS)},
            image_masks={k:torch.from_numpy(encoded['image_masks'][:,i]) for i,k in enumerate(IMAGE_KEYS)},
            state=torch.from_numpy(encoded['state']),tokenized_prompt=torch.from_numpy(encoded['tokens']).long(),
            tokenized_prompt_mask=torch.from_numpy(encoded['token_masks']))
        return self.model.sample_actions(obs,num_steps=num_steps,noise=torch.from_numpy(noise).clone()).float().numpy()

    def infer(self,observation,noise,track):
        encoded=self.adapter.from_official_observation(observation)
        out=self.predict_encoded(encoded,noise)
        raw=self.adapter.decode(out,[observation['task_variant']])[0]
        return to_v007_actions(raw,track)
