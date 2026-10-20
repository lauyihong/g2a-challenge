"""Export only commands, not privileged simulator state, for chunk audit."""
import pathlib,json,hashlib
import numpy as np
here=pathlib.Path('/root/autodl-tmp/tower_sim/rlinf_integration_20261019')
p=here/'results/rlinf_fp32_smoke_train000001_s42/000001.npz'
h=hashlib.sha256(p.read_bytes()).hexdigest()
record=json.loads((here/'smoke_verification.json').read_text())
assert h==record['result_files'][str(p.relative_to(here))]
with np.load(p) as z:a=z['actions'];assert a.shape==(100,16)
(here/'executed_actions.json').write_text(json.dumps({'trajectory_sha256':h,'actions':a.tolist()}))
