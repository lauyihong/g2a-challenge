"""Verify common test inputs/targets and candidate integrity after final evaluation."""
import hashlib,json
from pathlib import Path
import numpy as np
R=Path('/nvme4/tower-challenge-training/comparison')
frozen=json.loads((R/'FINAL_CANDIDATES.json').read_text());reference=None
for name,record in frozen['candidates'].items():
 run=R/'runs'/name
 assert hashlib.sha256((run/'config.json').read_bytes()).hexdigest()==record['config_sha256']
 path=run/'final_test_predictions.npz'
 if not path.exists():path=run/'predictions_test_zero0.npz'
 z=np.load(path)
 assert z['pred'].shape==(512,16,18) and np.isfinite(z['pred']).all()
 assert len(set(z['episode']))==8
 if reference is None:reference={k:z[k].copy() for k in ['target','state','episode','frame']}
 else:
  for key in ['target','state']:assert np.allclose(z[key],reference[key],atol=1e-6,rtol=1e-6),(name,key)
  for key in ['episode','frame']:assert np.array_equal(z[key],reference[key]),(name,key)
 conf=json.loads((run/'config.json').read_text());assert conf['protocol_sha']==frozen['protocol_sha256']
report={'status':'passed','models':len(frozen['candidates']),'episodes':8,'windows_per_model':512,
 'checks':['same observation indices','same raw targets and states within float32 roundoff','finite 16x18 predictions','frozen config hashes unchanged','same dataset protocol SHA']}
(R/'report/verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
