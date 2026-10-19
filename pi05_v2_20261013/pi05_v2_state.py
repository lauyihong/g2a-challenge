"""State preprocessing shared by pi0.5 v2 training and inference (2026-10-13)."""
import numpy as np

MODES = ('recorded', 'robust', 'none')


def transform(st, mode, active, noise=None):
    """st: clipped, normalized state [..., 18]; active: dims that move in the training data.

    recorded: unchanged (the frozen recipe).
    robust:   dims that never move in training are fixed to 0; optional noise (training only) on the rest.
    none:     every dim fixed to 0, so the state tokens carry no information.
    """
    assert mode in MODES
    st = np.array(st, dtype=np.float32, copy=True)
    if mode == 'recorded':
        return st
    if mode == 'none':
        st[...] = 0
        return st
    st[..., ~active] = 0
    if noise is not None:
        st[..., active] = np.clip(st[..., active] + noise, -1, 1)
    return st
