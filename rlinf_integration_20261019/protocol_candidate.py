"""CPU FP32 engineering candidate using the frozen protocol handler.

No public route, GPU, simulator, or deployment. BF16 remains unapproved.
Canonical JAX noise generation preserves the original sample_seed mapping;
the network and all learned tensors execute in PyTorch/RLinf.
"""
from common import *
import importlib.util
import numpy as np
import jax
import jax.numpy as jnp
from policy_core import TowerPi05Core
from tower_adapter import OBSERVATION_KEYS_READ

BASE=ROOT/'closed_loop_20261012/tower_current_adapter.py'
TRACK=ROOT/'closed_loop_20261012/task3-2_track_10hz.json'
spec=importlib.util.spec_from_file_location('rlinf_frozen_protocol',BASE)
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
A.PLUGIN='rlinf-mt30000-cpu-fp32-engineering';A.VERSION='1'

def noise_for_seed(seed):
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**64:
        raise ValueError('invalid_sample_seed')
    key=jax.random.fold_in(jax.random.key(seed & 0xffffffff),(seed>>32)&0xffffffff)
    return np.asarray(jax.random.normal(key,(1,16,32),dtype=jnp.float32))

class Candidate(A.Candidate):
    def __init__(self):
        self.kind='pi05';self.track=json.loads(TRACK.read_text())
        self.lo,self.hi=(np.asarray(self.track[k],dtype='<f4') for k in ['action_lower','action_upper'])
        self.core=TowerPi05Core()
        files=[BASE,TRACK,HERE/'models/mt30000/model.safetensors',HERE/'models/mt30000/norms_mt.npz',
            HERE/'models/mt30000/config.json',HERE/'cache/openpi/big_vision/paligemma_tokenizer.model',
            HERE/'common.py',HERE/'policy_core.py',HERE/'tower_adapter.py',HERE/'jax_math_compat.py',pathlib.Path(__file__)]
        identity={str(p):sha(p) for p in files}
        digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        self.manifest={'policy_id':'rlinf-mt30000-fp32-engineering-'+digest[:12],
            'artifact_identity':'sha256:'+digest,'track_sha256':sha(TRACK),'files':identity,
            'cpu_only':True,'rlinf_commit':PIN,'production_bf16_equivalence':False,'official_score':False,
            'observation_keys_read':list(OBSERVATION_KEYS_READ)+['schema','step_index','sim_time_s','images.right_front_camera (validation only)']}
    def raw(self,obs,seed):
        self.prepare(obs)
        encoded=self.core.adapter.from_official_observation(obs)
        actions=self.core.predict_encoded(encoded,noise_for_seed(seed),num_steps=10)
        return self.core.adapter.decode(actions,[obs['task_variant']])[0]
    def metadata(self):
        result=super().metadata()
        result['policy_metadata'].update(method='RLinf pi0.5 FP32 CPU engineering',production_bf16_equivalent=False)
        return result
