"""RAX-AM Task1-3 shared core (part of the delivered policy AND imported by the training code, so the features used at
training and at inference are computed by the same functions). numpy only.

Contents
  * skill vocabulary (the official demos' sim/task_phase codes -> skill ids),
  * batched forward kinematics of both arms (same chain JSON / maths as kin2.Arm.fk, vectorised),
  * selector features and executor features,
  * a numpy MLP (weights exported from the torch trainer; deterministic float64 inference).

Nothing here reads simulator state. Inputs are: the task variant id, the policy's own command history (last command,
command 16 rows ago, the skill state the policy itself decided), the official joint positions / gripper widths, and the
classical RGB perception results (source block offset, destination foundation shift).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VARIANTS = ('task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
            'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3')
SKILLS = ('approach', 'close', 'lift', 'transport', 'place', 'release', 'retreat', 'settle', 'park', 'done')
SK = {s: i for i, s in enumerate(SKILLS)}
N_SKILL = len(SKILLS)
N_EXEC_SKILL = 9  # 'done' is a hold, no network
PHASE2SKILL = {1: 'approach', 3: 'close', 5: 'lift', 6: 'transport', 7: 'place', 8: 'release', 9: 'retreat',
               10: 'settle', 12: 'park', 13: 'done'}
MAX_OPS = 6
H = 16  # rows per chunk (official max_chunk_actions)
WCOLS = {0: list(range(0, 8)), 1: list(range(8, 16))}  # working-arm columns (7 joints + gripper) of joint16
# allowed successors (the decoder only ever stays or moves one step forward in the cycle)
NEXT = {'approach': ('close',), 'close': ('lift',), 'lift': ('transport',), 'transport': ('place',), 'place': ('release',),
        'release': ('retreat',), 'retreat': ('settle',), 'settle': ('park', 'approach', 'done'), 'park': ('approach', 'done'),
        'done': ()}


# ------------------------------------------------------------------------------------------------ kinematics (batched)
def _qmat_wxyz(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class BatchFK:
    """Vectorised kin2.Arm.fk (same chain file, same tool point gc)."""
    def __init__(self, side):
        d = json.loads((HERE / f'nero_{side}_chain.json').read_text())
        assert d['meta']['side'] == side
        self.base_R = np.array(d['base_world']['R'])
        self.base_p = np.array(d['base_world']['p'])
        self.links = []
        for L in d['links']:
            ax = None if L.get('axis') is None else np.asarray(L['axis'], float) / np.linalg.norm(L['axis'])
            self.links.append(dict(pos=np.array(L['pos'], float), R=_qmat_wxyz(L['quat']), axis=ax,
                                   jp=None if ax is None else np.array(L['jnt_pos'], float),
                                   q0=None if ax is None else float(L['qpos0'])))
        self.gc = np.array(d['tool']['gc_in_gripper_base'])
        self.lo = np.array(d['limits']['lo'])
        self.hi = np.array(d['limits']['hi'])

    def __call__(self, q7):
        q7 = np.atleast_2d(np.asarray(q7, float))
        n = len(q7)
        R = np.repeat(self.base_R[None], n, 0)
        p = np.repeat(self.base_p[None], n, 0)
        j = 0
        for L in self.links:
            p = p + R @ L['pos']
            R = R @ L['R']
            if L['axis'] is not None:
                a = q7[:, j] - L['q0']
                k = L['axis']
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                Rj = np.eye(3)[None] + np.sin(a)[:, None, None] * K[None] + (1 - np.cos(a))[:, None, None] * (K @ K)[None]
                jp = L['jp']
                p = p + np.einsum('nij,nj->ni', R, jp[None] - Rj @ jp)
                R = R @ Rj
                j += 1
        assert j == 7
        return p + R @ self.gc, R


FK = {0: BatchFK('left'), 1: BatchFK('back')}


def tool_pose(arm, q7):
    """(p [n,3], yaw [n]) of the arm's tool point; yaw of the gripper-base x axis in the world xy plane."""
    p, R = FK[arm](q7)
    return p, np.arctan2(R[:, 1, 0], R[:, 0, 0])


def fk_both(arms, q7):
    """Tool pose for a batch with mixed arms."""
    arms = np.asarray(arms)
    p = np.zeros((len(arms), 3))
    yw = np.zeros(len(arms))
    for a in (0, 1):
        m = arms == a
        if m.any():
            p[m], yw[m] = tool_pose(a, q7[m])
    return p, yw


# ------------------------------------------------------------------------------------------------ features
def onehot(i, n):
    i = np.asarray(i, int)
    out = np.zeros((len(i), n))
    ok = (i >= 0) & (i < n)
    out[np.arange(len(i))[ok], i[ok]] = 1.0
    return out


def target_frames(ref, cond_src, goal, cond_dst):
    """Source block and destination goal pose implied by the conditioning.
    ref [n,4] = template source reference (x, y, z, yaw); cond_src [n,3] = (dx, dy, dyaw) vs ref (RAX perceive_source);
    goal [n,4] = template goal (x, y, z, yaw); cond_dst [n,2] = landing shift vs the template goal (at inference: the
    destination foundation shift measured by RAX perceive_dest)."""
    sp = np.c_[ref[:, :2] + cond_src[:, :2], ref[:, 2]]
    sy = ref[:, 3] + cond_src[:, 2]
    dp = np.c_[goal[:, :2] + cond_dst, goal[:, 2]]
    return sp, sy, dp, goal[:, 3]


def rel_feats(p, yw, sp, sy, dp, dy):
    """Tool point relative to the source block (in the block frame) and to the destination goal, at two scales."""
    d = p - sp
    c, s = np.cos(-sy), np.sin(-sy)
    rs = np.c_[c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]]
    rd = p - dp
    return np.c_[rs * 5, np.clip(rs * 100, -3, 3), rd * 5, np.clip(rd * 100, -3, 3),
                 np.sin(yw - sy), np.cos(yw - sy), np.sin(yw - dy), np.cos(yw - dy)]


def exec_features(var, k, arm, skill, ts, last8, cond_src, cond_dst, ref, goal, stats):
    """Executor input [n, 53]. last8 = the working arm's last command (7 joints + gripper)."""
    arm = np.asarray(arm)
    p, yw = fk_both(arm, last8[:, :7])
    sp, sy, dp, dyg = target_frames(ref, cond_src, goal, cond_dst)
    mu, sd = stats['last8_mu'][arm], stats['last8_sd'][arm]
    ts = np.asarray(ts, float)
    return np.c_[onehot(var, 6), onehot(k, MAX_OPS), arm[:, None].astype(float), onehot(skill, N_EXEC_SKILL),
                 ts / 300.0, np.minimum(ts, 60) / 60.0, (last8 - mu) / sd,
                 cond_src[:, :2] / 0.02, cond_src[:, 2:3] / 0.2, cond_dst / 0.01,
                 rel_feats(p, yw, sp, sy, dp, dyg)]


def selector_features(var, n_rel, prev_skill, ts, q16, last16, prev16, arm_cur, cond_src, cond_dst, ref, goal, stats):
    """Selector input [n, 103]. q16 = observed [left q7, left width, back q7, back width]; last16 / prev16 = the
    policy's own command at the last executed row and 16 rows earlier; arm_cur / cond / ref / goal of the current op."""
    arm_cur = np.asarray(arm_cur)
    jc = np.r_[0:7, 8:15]
    qa = np.where(arm_cur[:, None] == 0, q16[:, 0:7], q16[:, 8:15])
    p, yw = fk_both(arm_cur, qa)
    sp, sy, dp, dyg = target_frames(ref, cond_src, goal, cond_dst)
    ts = np.asarray(ts, float)
    return np.c_[onehot(var, 6), onehot(n_rel, MAX_OPS + 1), onehot(prev_skill, N_SKILL), arm_cur[:, None].astype(float),
                 ts / 300.0, np.minimum(ts, 60) / 60.0,
                 (q16[:, jc] - stats['q14_mu']) / stats['q14_sd'], (q16[:, [7, 15]] - 0.04) / 0.01,
                 (last16 - stats['c16_mu']) / stats['c16_sd'], (last16 - prev16) / 0.05,
                 (q16[:, jc] - last16[:, jc]) / 0.02, rel_feats(p, yw, sp, sy, dp, dyg)]


# ------------------------------------------------------------------------------------------------ numpy MLP
class MLP:
    """Weights from train_am.py: W0,b0,...,Wn,bn; SiLU between layers; x_mu / x_sd input normalisation; y_mu / y_sd
    output de-normalisation (executor)."""
    def __init__(self, npz):
        z = np.load(npz)
        self.W = [z[f'W{i}'].astype(np.float64) for i in range(int(z['n_layers']))]
        self.b = [z[f'b{i}'].astype(np.float64) for i in range(int(z['n_layers']))]
        self.x_mu, self.x_sd = z['x_mu'].astype(np.float64), z['x_sd'].astype(np.float64)
        self.y_mu = z['y_mu'].astype(np.float64) if 'y_mu' in z.files else None
        self.y_sd = z['y_sd'].astype(np.float64) if 'y_sd' in z.files else None
        self.meta = json.loads(str(z['meta']))

    def __call__(self, x):
        h = (np.atleast_2d(x) - self.x_mu) / self.x_sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = h / (1.0 + np.exp(-h))  # SiLU
        if self.y_mu is not None:
            h = h * self.y_sd + self.y_mu
        return h


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)
