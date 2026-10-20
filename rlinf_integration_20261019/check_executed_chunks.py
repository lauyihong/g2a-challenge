"""Check actual simulator commands against all captured policy chunks."""
from common import *
import numpy as np
from tower_adapter import TowerAdapter
track=json.loads((ROOT/'closed_loop_20261012/task3-2_track_10hz.json').read_text())
adapter=TowerAdapter(HERE/'models/mt30000',HERE/'cache/openpi/big_vision/paligemma_tokenizer.model')
chunks=[]
for i in range(7):
    f=dict(np.load(HERE/f'fixtures/v3/live_case{i}.npz'))
    raw=adapter.decode(f['step10'],[str(f['task'])])[0,:,:16]
    chunks.append(np.clip(raw,np.asarray(track['action_lower'],dtype='<f4'),np.asarray(track['action_upper'],dtype='<f4')).astype('<f4'))
data=json.loads((HERE/'reports/v3/executed_actions.json').read_text())
actual=np.array(data['actions'],dtype=np.float32);expected=np.concatenate(chunks)[:100]
assert actual.shape==expected.shape==(100,16)
passed=np.array_equal(actual,expected)
report={'utc':now(),'passed':passed,'commands':100,'values':1600,'bit_exact':passed,
    'max_abs':float(np.max(np.abs(actual-expected))),
    'trajectory_sha256':data['trajectory_sha256'],
    'scope':'100 executed commands equal concatenated bounded policy chunks, last chunk truncated to four commands'}
write_report('v3/executed_chunks.json',report);print(json.dumps(report),flush=True)
assert passed
