"""CPU-only completion and checkpoint-file audit; no model inference/training."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import urllib.request
import urllib.parse
import jax
import numpy as np
import orbax.checkpoint as ocp

root = Path('/nvme4/tower-challenge-training/comparison')
run = root / 'runs/pi05_full_s42_20261012'
completion = json.loads((run / 'complete.json').read_text())
best = json.loads((run / 'best_metrics.json').read_text())
rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
assert completion['steps'] == rows[-1]['step'] == 2000
assert best['step'] == 1750
assert best['normalized_active_mse'] == min(row['normalized_active_mse'] for row in rows)
assert best['normalized_active_mse'] == completion['best_validation']
assert all(np.isfinite(v) for row in rows for v in row.values() if isinstance(v, (int, float)))
checkpoint = run / 'checkpoints' / str(best['step'])
assert checkpoint.is_dir() and (checkpoint / '_CHECKPOINT_METADATA').exists()
checkpointer = ocp.PyTreeCheckpointer()
metadata = {}
for name in ('params', 'train_state'):
    tree = checkpointer.metadata(str(checkpoint / name))
    leaves = jax.tree_util.tree_leaves(tree)
    shape_leaves = [x for x in leaves if hasattr(x, 'shape')]
    metadata[name] = {'metadata_type': str(type(tree)), 'tree_leaves': len(leaves),
                      'array_leaves': len(shape_leaves),
                      'total_array_elements': int(sum(np.prod(x.shape) for x in shape_leaves))}
    assert len(shape_leaves) > 0
assert metadata['params']['total_array_elements'] == 3353433872
files = []
for path in sorted(checkpoint.rglob('*')):
    if not path.is_file():
        continue
    assert '.orbax-checkpoint-tmp' not in str(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(16 * 1024 * 1024):
            digest.update(block)
    files.append({'path': str(path.relative_to(checkpoint)), 'bytes': path.stat().st_size,
                  'sha256': digest.hexdigest()})
assert files and all(item['bytes'] > 0 for item in files)
tb_query = urllib.parse.urlencode({'run': 'pi05_full_s42_20261012/tensorboard',
                                  'tag': 'normalized_active_mse'})
with urllib.request.urlopen('http://127.0.0.1:6006/data/plugin/scalars/scalars?' + tb_query, timeout=20) as response:
    points = json.load(response)
assert points[-1][1] == 2000
services = subprocess.check_output(['systemctl', 'show', 'tower-pi05-full-train-20261012',
    'tower-pi05-full-tensorboard-20261012', '-p', 'ActiveState', '-p', 'Result', '-p', 'ExecMainStatus'], text=True)
assert services.count('Result=success') == 2 and services.count('ExecMainStatus=0') == 2
assert services.count('ActiveState=inactive') == 2
gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader'], text=True).strip()
report = {'passed': True, 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
    'scope': 'Completion metrics, CPU-only Orbax metadata load, full checkpoint-file SHA256 baseline, TensorBoard final point, service exit. No tensor restore or inference.',
    'best': best, 'last': rows[-1], 'completion': completion, 'metadata': metadata,
    'checkpoint_files': files, 'checkpoint_bytes': sum(item['bytes'] for item in files),
    'tensorboard_last_normalized_active_mse': points[-1], 'services': services,
    'gpu_compute_processes': gpu}
(run / 'completion_audit.json').write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k not in ('checkpoint_files', 'best', 'last')}, indent=2))
