"""The two local evaluation environments, both used read-only.

frozen:     evaluation/simulation/env.py as pinned by policy_only_20261012/PROTOCOL.json (first environment).
calibrated: controller_debug_20261012/calibrated_env.py, mode 'fitted' (second environment, approved by the
            user on 2026-10-13 for evaluation only). Its parameters are never changed here.
"""
import os
os.environ.setdefault('MUJOCO_GL', 'osmesa')
import sys
import json
import hashlib
import pathlib

B = pathlib.Path('/nvme4/tower-challenge-training')
E = B / 'evaluation'
S = E / 'simulation'
CAL = S / 'controller_debug_20261012'
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
FROZEN_FILES = json.loads((E / 'policy_only_20261012/PROTOCOL.json').read_text())['environment_files']
CALIBRATED_FILES = [
    dict(path=str(CAL / 'calibrated_env.py'), sha256='2c0903383487e1a198c7a4d1e625917272360dfab8ee6cef3b10a74070323925'),
    dict(path=str(CAL / 'controller_fit.json'), sha256='3dbcff65c94dded20f56d68f3e13ab0bf87d09503bb0d0237576275aa3fe1517'),
]
sys.path.insert(0, str(S))
sys.path.insert(0, str(CAL))
from env import Env as FrozenEnv, CAMS
from calibrated_env import Env as CalibratedEnv


def check_sources(kind):
    for f in FROZEN_FILES + (CALIBRATED_FILES if kind == 'calibrated' else []):
        assert sha(f['path']) == f['sha256'], f['path']


def make(kind, render=True):
    check_sources(kind)
    return FrozenEnv(render) if kind == 'frozen' else CalibratedEnv(render, 'fitted')


def deny_demonstrations(event, args):
    """Audit hook for rollouts: no demonstration file may be opened while a policy is being evaluated."""
    if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path = os.fsdecode(args[0])
    if path.endswith(('.hdf5', '.h5')) or '/data/data/' in path or '/comparison/prepared/' in path:
        raise PermissionError('Evaluation forbids demonstration access: ' + path)
