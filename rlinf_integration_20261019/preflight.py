"""Read-only inventory. No model imports, credentials, CUDA calls, or endpoint probes."""
import hashlib
import importlib.metadata as md
import json
import pathlib
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path('/nvme4/tower-challenge-training')
RUN = ROOT / 'comparison_mt/runs/pi05mt_t123_s42_20261015'
cfg = json.loads((RUN / 'config.json').read_text())
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
packages = {}
for name in ['torch','jax','flax','orbax-checkpoint','safetensors','einops','omegaconf','timm','jaxtyping','sentencepiece','transformers','ray','numpy']:
    try:
        packages[name] = md.version(name)
    except md.PackageNotFoundError:
        packages[name] = None
print(json.dumps({
    'utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
    'packages': packages, 'source_run': str(RUN),
    'checkpoint': str(RUN / 'checkpoints/30000'),
    'params_bytes': sum(p.stat().st_size for p in (RUN/'checkpoints/30000/params').rglob('*') if p.is_file()),
    'assets_sha256': {str(p):sha(p) for p in [RUN/'config.json', RUN/'pi_normalization.npz',RUN/'norms_mt.npz', ROOT/'comparison_mt/data_protocol_mt.json']},
    'model_config': cfg['native_config'].split('weight_loader=')[0],
    'protocol_top_keys': list(json.loads((ROOT/'comparison_mt/data_protocol_mt.json').read_text())),
    'source_import_paths': sys.path,
}, indent=2))
