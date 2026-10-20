"""CPU-only, read-only dependency bootstrap for model-level migration checks.

Namespace packages bypass RLinf's distributed-runtime __init__ side effects only;
the converter and all neural-network implementations come from the pinned source.
This is not the full RLinf actor/rollout runtime.
"""
import os
import sys
import types
import pathlib
import hashlib
import json
from datetime import datetime, timezone

ROOT = pathlib.Path('/nvme4/tower-challenge-training')
HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / 'vendor/RLinf'
RUN = ROOT / 'comparison_mt/runs/pi05mt_t123_s42_20261015'
CHECKPOINT = RUN / 'checkpoints/30000'
PIN = '196d40b6dec6f7a4063edee31cfeaa6ca0ee435a'
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu',
    PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
    OPENBLAS_NUM_THREADS='4', XLA_PYTHON_CLIENT_PREALLOCATE='false',
    XDG_CACHE_HOME=str(HERE/'cache'), TMPDIR=str(HERE/'tmp'),
    JAX_COMPILATION_CACHE_DIR=str(HERE/'cache/jax'),
    TORCHINDUCTOR_CACHE_DIR=str(HERE/'cache/torch'),
    HF_HOME=str(HERE/'cache/hf'), HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
    OPENPI_DATA_HOME=str(HERE/'cache/openpi'))
sys.dont_write_bytecode = True
sys.path.insert(0, str(SRC))
for name in ['rlinf', 'rlinf.models', 'rlinf.models.embodiment',
             'rlinf.models.embodiment.openpi', 'rlinf.utils',
             'rlinf.utils.ckpt_convertor', 'rlinf.utils.ckpt_convertor.openpi']:
    mod = types.ModuleType(name)
    mod.__path__ = [str(SRC.joinpath(*name.split('.')))]
    mod.__package__ = name
    sys.modules[name] = mod
# Existing OpenPI uses numpydantic; its import-time stub regeneration writes to
# site-packages. Preserve the established project's no-write shim.
meta = types.ModuleType('numpydantic.meta')
meta.update_ndarray_stub = lambda *args, **kwargs: None
sys.modules['numpydantic.meta'] = meta

def sha(path):
    with pathlib.Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write_report(name, data):
    p = HERE / 'reports' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')

def now():
    return datetime.now(timezone.utc).isoformat()
