from common import *
import numpy as np
import torch
from policy_core import TowerPi05Core

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
policy=TowerPi05Core()
case=dict(np.load(HERE/'fixtures/case0.npz',allow_pickle=False))
reference=dict(np.load(HERE/'fixtures/torch_float32_gelu_tanh_case0.npz',allow_pickle=False))
out=policy.predict_encoded(case,case['noise'])
assert np.array_equal(out,reference['step10'])
write_report('policy_core.json',dict(utc=now(),passed=True,variant=policy.math_variant,
    max_abs=float(np.max(np.abs(out-reference['step10']))),
    scope='FP32 core packaging on one already-validated fixture; not websocket or simulator execution'))
print('POLICY_CORE_PASS',flush=True)
