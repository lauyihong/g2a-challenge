"""RAX-AM Task5 shared definitions (training and inference use THIS file): skill structure, feature vectors, numpy
forward pass of the learned models. numpy only.

Skills: per insertion target k (5-2: one target, left arm; 5-3: l2 with the back arm, then l1 with the left arm) the 13
phases the demonstration generator logs as 'phase' events, in order of occurrence. Global skill id g = k * 13 + p.
"""
import numpy as np

VARIANTS = ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3')
PHASES = ('approach', 'close', 'lift', 'transport', 'place', 'align', 'insert', 'release', 'retreat', 'push', 'retreat2',
          'settle', 'park')
NP = len(PHASES)
N_TARGETS = {VARIANTS[0]: 1, VARIANTS[1]: 2}
TARGET_ARM = {VARIANTS[0]: (0,), VARIANTS[1]: (1, 0)}  # 0 left, 1 back (official arm index)
ARM_COLS = {0: np.arange(0, 7), 1: np.arange(8, 15)}
GRIP_COL = {0: 7, 1: 15}
CHUNK = 16
N_FOURIER = 8
OFF_SCALE = np.array([0.02, 0.02, 0.2, 0.005, 0.005])  # src dx, dy (m), dyaw (rad); dst dx, dy (m)
SLOW_PHASES = ('place', 'align', 'insert')  # phases with the learned load-sag correction in training


def n_skills(variant):
    return NP * N_TARGETS[variant]


def skill_name(g):
    return f'k{g // NP}:{PHASES[g % NP]}'


def onehot(i, n):
    v = np.zeros(n)
    if 0 <= i < n:
        v[i] = 1.0
    return v


def tau_feats(ks, dur):
    tau = np.clip(ks / max(float(dur), 1.0), 0.0, 1.6)
    m = np.arange(1, N_FOURIER + 1)
    return np.r_[tau, np.sin(np.pi * m * tau / 1.6), np.cos(np.pi * m * tau / 1.6), min(ks, 900) / 300.0]


def obs_block(q16, gap16, ev3, off5):
    """Observation part shared by all models: measured joints + widths (16), own last command minus measured (16),
    events3 counters (3), perceived offsets (5, scaled)."""
    return np.r_[q16, gap16, ev3, np.asarray(off5, float) / OFF_SCALE]


def exec_features(variant, g, ks, dur_med, q16, gap16, ev3, off5):
    G = n_skills(variant)
    return np.r_[onehot(g, G), tau_feats(ks, dur_med[g]), obs_block(q16, gap16, ev3, off5)]


def cls_features(q16, gap16, ev3, off5, t_glob):
    return np.r_[obs_block(q16, gap16, ev3, off5), min(t_glob, 6000) / 3000.0]


def rem_features(variant, g, ks, dur_med, q16, gap16, ev3, off5, t_glob):
    G = n_skills(variant)
    return np.r_[onehot(g, G), tau_feats(ks, dur_med[g]), cls_features(q16, gap16, ev3, off5, t_glob)]


REM_CAP = 64  # the remaining-rows head predicts min(rows left in the current skill, REM_CAP)


# ------------------------------------------------------------------------------------------------ numpy MLP
def _ln(x, g, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * g + b


def _silu(x):
    return x / (1.0 + np.exp(-x))


class NumpyMLP:
    """Residual MLP: h = W_in x_n; per block h += W2 silu(W1 LN(h)); y = W_out silu(LN(h)) + W_skip x_n.
    x_n = (x - in_mu) / in_sd. Weights from an npz written by tools/train_t5.py (same layer names as the torch model)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.p = {k: z[k].astype(np.float64) for k in z.files}
        self.nb = int(self.p['n_blocks'][0])

    def __call__(self, x):
        p = self.p
        x = (np.atleast_2d(np.asarray(x, np.float64)) - p['in_mu']) / p['in_sd']
        h = x @ p['inp.weight'].T + p['inp.bias']
        for i in range(self.nb):
            u = _ln(h, p[f'blocks.{i}.ln.weight'], p[f'blocks.{i}.ln.bias'])
            u = _silu(u @ p[f'blocks.{i}.fc1.weight'].T + p[f'blocks.{i}.fc1.bias'])
            h = h + u @ p[f'blocks.{i}.fc2.weight'].T + p[f'blocks.{i}.fc2.bias']
        u = _silu(_ln(h, p['ln_out.weight'], p['ln_out.bias']))
        return u @ p['out.weight'].T + p['out.bias'] + x @ p['skip.weight'].T
