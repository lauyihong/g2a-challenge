"""RAX-AM Task4: shared feature definitions + numpy MLP forward (training and inference use THIS file, unchanged).

Skills (per push k): 1 approach, 2 push, 3 retreat, 4 settle; 0 prefix (before the first approach), 5 done (after the
last push; the policy holds its own last command). Labels come from the demos' events_json phase events (training-time
privileged labels, AGENTS exception 2); at inference the skill / progress / push index are the policy's own state,
advanced only by the learned selector.

Feature vector (both models), dim D_IN:
  q16 (measured joints 2x7 + gripper widths 2, layout [left j1-7, left w, back j1-7, back w]) standardised,
  skill one-hot (5: prefix..settle), push index one-hot (9), progress features (rows since skill start: linear + clipped
  + Fourier), target offset (dx, dy [m] / 0.02, dyaw [rad] / 0.2) of the current target relative to its reference pose.
"""
import numpy as np

SKILLS = ('prefix', 'approach', 'push', 'retreat', 'settle', 'done')
N_SKILL_IN = 5          # prefix..settle are executor/selector conditions; 'done' never is
MAX_PUSH = 9
CHUNK = 16
PERIODS = (24.0, 48.0, 96.0, 192.0, 384.0, 768.0)
D_IN = 16 + N_SKILL_IN + MAX_PUSH + 2 + 2 * len(PERIODS) + 3
N_BOUND = CHUNK + 1     # selector head 1: 0 = no skill change before the next chunk; i (1..16) = next skill starts at row t+i
N_NEXT = len(SKILLS)    # selector head 2: id of the skill that starts at that boundary


def progress_feats(p):
    p = np.asarray(p, np.float64)
    out = [p / 300.0, np.minimum(p, 120.0) / 120.0]
    for P in PERIODS:
        out += [np.sin(2 * np.pi * p / P), np.cos(2 * np.pi * p / P)]
    return np.stack(out, -1)


def features(q16, skill, k, progress, offset, q_mean, q_std):
    """Vectorised: q16 [N,16], skill [N] int (0..4), k [N] int, progress [N] rows, offset [N,3] (dx m, dy m, dyaw rad)."""
    q16 = np.atleast_2d(np.asarray(q16, np.float64))
    n = len(q16)
    skill = np.broadcast_to(np.asarray(skill), (n,))
    k = np.broadcast_to(np.asarray(k), (n,))
    progress = np.broadcast_to(np.asarray(progress, np.float64), (n,))
    offset = np.broadcast_to(np.asarray(offset, np.float64), (n, 3))
    S = np.zeros((n, N_SKILL_IN))
    S[np.arange(n), np.clip(skill, 0, N_SKILL_IN - 1)] = 1
    Kh = np.zeros((n, MAX_PUSH))
    Kh[np.arange(n), np.clip(k, 0, MAX_PUSH - 1)] = 1
    off = offset * np.array([1 / 0.02, 1 / 0.02, 1 / 0.2])
    x = np.concatenate([(q16 - q_mean) / q_std, S, Kh, progress_feats(progress), off], 1)
    assert x.shape[1] == D_IN
    return x.astype(np.float32)


class NumpyMLP:
    """Deterministic float64 forward of an exported torch MLP (Linear + SiLU stack). npz keys W0,b0,W1,b1,... plus
    any normalisation arrays (kept in self.extra)."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.W, self.b = [], []
        i = 0
        while f'W{i}' in z:
            self.W.append(z[f'W{i}'].astype(np.float64))
            self.b.append(z[f'b{i}'].astype(np.float64))
            i += 1
        self.extra = {k: z[k] for k in z.files if not (k[0] in 'Wb' and k[1:].isdigit())}

    def __call__(self, x):
        h = np.asarray(x, np.float64)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W.T + b
            if i < len(self.W) - 1:
                h = h / (1.0 + np.exp(-h))  # SiLU
        return h


def wrap_half_pi(a):
    """Yaw difference of a block (180-degree symmetric) wrapped to (-pi/2, pi/2]."""
    return (np.asarray(a) + np.pi / 2) % np.pi - np.pi / 2
