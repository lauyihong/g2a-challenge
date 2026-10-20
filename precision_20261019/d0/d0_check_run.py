"""D0: CPU-only static check that a run directory can be loaded by d0_swap.py (no JAX, no GPU).

usage: d0_check_run.py RUN [CHECKPOINT]        (openpi venv; CHECKPOINT = best | final | integer step, default final)

Checks exactly what d0_swap.load_predictor() asserts before it touches the GPU, so a future checkpoint (AUX at step
2500, E4-PC, ...) can be validated before a GPU slot is spent on it:
  config.json has 'params', protocol_sha == sha256(data_protocol.json), state_mode 'recorded', phase_input in
  {'none', 'events', ...} and, for 'events', phase_constants == pi05_v3_phase.constants();
  <best|final>_metrics.json names a step (or the integer step is given) and checkpoints/<step>/params exists;
  pi_normalization.npz exists. Lists any extra entries of checkpoints/<step>/ (an AUX head must live outside it).
Prints D0_RUN_OK or D0_RUN_BAD and exits non-zero on failure.
"""
import sys
import json
import hashlib
import pathlib

B = pathlib.Path('/nvme4/tower-challenge-training')
R = B / 'comparison'
sys.path.insert(0, str(B))
from pi05_v3_phase import COUNTERS, constants   # noqa: E402  (numpy only)

run = sys.argv[1]
ck = sys.argv[2] if len(sys.argv) > 2 else 'final'
d = pathlib.Path(run) if pathlib.Path(run).is_absolute() else R / 'runs' / run
problems = []
cfg = json.loads((d / 'config.json').read_text()) if (d / 'config.json').exists() else {}
if not cfg:
    problems.append('config.json missing')
proto = hashlib.sha256((R / 'data_protocol.json').read_bytes()).hexdigest()
if 'params' not in cfg:
    problems.append("config.json has no 'params' (parameter count)")
if cfg.get('protocol_sha') != proto:
    problems.append('protocol_sha != sha256(data_protocol.json)')
if cfg.get('state_mode', 'recorded') != 'recorded':
    problems.append(f"state_mode {cfg.get('state_mode')!r} (D0 feeds recorded state)")
ph = cfg.get('phase_input', 'none')
if not (ph == 'none' or ph in COUNTERS):
    problems.append(f'phase_input {ph!r} unknown to pi05_v3_phase')
if ph == 'events' and cfg.get('phase_constants') != constants():
    problems.append('phase_constants differ from pi05_v3_phase.constants()')
step = None
if ck in ('best', 'final'):
    mf = d / f'{ck}_metrics.json'
    if mf.exists():
        step = json.loads(mf.read_text()).get('step')
    else:
        problems.append(f'{mf.name} missing')
else:
    step = int(ck)
extra = []
if step is not None:
    sd = d / 'checkpoints' / str(step)
    if not (sd / 'params').is_dir():
        problems.append(f'checkpoints/{step}/params missing')
    else:
        extra = sorted(p.name for p in sd.iterdir() if p.name != 'params')
if not (d / 'pi_normalization.npz').exists():
    problems.append('pi_normalization.npz missing')
info = dict(run=str(d), checkpoint=ck, step=step, phase_input=ph, state_mode=cfg.get('state_mode', 'recorded'),
            params=cfg.get('params'), extra_checkpoint_entries=extra, problems=problems)
print('D0_RUN_OK' if not problems else 'D0_RUN_BAD', json.dumps(info))
sys.exit(1 if problems else 0)
