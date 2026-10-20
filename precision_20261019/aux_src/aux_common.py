"""AUX-src common pieces (2026-10-19, PLACEMENT_PRECISION_PLAN_20261019.md rank 3): test-split guard, approach-window
source-block labels, label normaliser, R^2, ridge baseline and the step-2500 gate rule. numpy/h5py only (no jax).

Labels (training-time teacher labels, AGENTS.md 2026-10-17 exception item 2; never shipped):
  For each demonstration and each of the two source blocks, in the order they are grasped (target_mapping order:
  source_l2_center first, source_l1_center second, checked per episode), t_g = time of the block's 'close' phase event
  (sim events_json, cross-checked against sim/task_phase + sim/active_block). Labelled frames are the 10 Hz prepared
  frames i with t_g - 4.5 s <= t_i <= t_g - 2.5 s (approach window; ~20 frames per block). The label is the block's
  CURRENT world pose at that frame (sim/block_poses row source_indices[i]) minus the block's nominal pose:
      (dx, dy) in mm, world frame (fixed, world-aligned; the movable blocks lie at yaw -90 deg, so world y is the long axis),
      dyaw in degrees (wrapped).
  nominal = mean over the TRAIN-split labelled frames of that block (per block order). No target-following and no
  place/release labels. Normaliser (mean, max(std, NORM_STD_FLOOR) per dimension, pooled over both blocks) from the
  train split only.
  Validation (the 7 v007 scenes) gets an evaluation-only copy built with the train nominal/normaliser.
  The 8 test-split episodes are never opened: TestSplitGuard wraps h5py.File and numpy.load process-wide and raises on any
  path that names a test episode.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

B = Path('/nvme4/tower-challenge-training')
R = B / 'comparison'
RAW = B / 'data/data/task3-2_vertical_stacking_2'
HERE = Path(__file__).resolve().parent
# v1 (labels/aux_src_labels_v1.*) normalised dyaw by its raw train SD (0.0086 deg, simulator noise) and is superseded/unused.
LABELS = HERE / 'labels' / 'aux_src_labels_v2.npz'
LABELS_META = HERE / 'labels' / 'aux_src_labels_v2.json'
LABELS_MANIFEST = 'SHA256SUMS_v2'
RIDGE = HERE / 'ridge' / 'ridge_baseline.json'

WINDOW_S = (-4.5, -2.5)          # approach window relative to t_g (seconds), both ends inclusive
T_EPS = 1e-6
BLOCK_ORDER = ('source_l2_center', 'source_l1_center')   # grasped first, second
LABEL_NAMES = ('dx_mm', 'dy_mm', 'dyaw_deg')
Y = 1                            # index of the gated dimension (source y, world frame)
GATE = dict(step=2500, min_r2_y=0.3, margin_over_ridge=0.2)
# Normaliser SD floor (mm, mm, deg): the demos have no source yaw variation (train SD 0.009 deg), so dyaw is normalised by
# 0.5 deg (labels ~0.02, i.e. 'predict zero yaw') instead of amplifying simulator noise ~60x. dx, dy (SD ~1.6 mm) unaffected.
NORM_STD_FLOOR = (0.5, 0.5, 0.5)


AUX_GPU = '4'   # 2026-10-19 18:15 UTC policy: AUX GPU work on GPU4 only (GPU5 = official endpoint; GPU0-3 MT v2; 6/7 production)


def assert_gpu_env():
    """GPU jobs of this component (smoke, compat, gate --recompute) run only as launched by run_aux.sh on GPU4:
    CUDA_VISIBLE_DEVICES=4, no preallocation, memory fraction <= 0.9, triton gemm off."""
    env = os.environ
    assert env.get('CUDA_VISIBLE_DEVICES') == AUX_GPU, f"AUX GPU jobs use GPU{AUX_GPU} only (got {env.get('CUDA_VISIBLE_DEVICES')!r})"
    assert env.get('XLA_PYTHON_CLIENT_PREALLOCATE') == 'false', 'XLA_PYTHON_CLIENT_PREALLOCATE=false required'
    assert 0 < float(env.get('XLA_PYTHON_CLIENT_MEM_FRACTION', '1')) <= 0.9, 'XLA_PYTHON_CLIENT_MEM_FRACTION <= 0.9 required'
    assert '--xla_gpu_enable_triton_gemm=false' in env.get('XLA_FLAGS', ''), 'triton gemm must be off (E1 environment)'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def protocol():
    p = json.loads((R / 'data_protocol.json').read_text())
    s = p['split']
    assert (len(s['train']), len(s['validation']), len(s['test'])) == (40, 7, 8), {k: len(v) for k, v in s.items()}
    assert not (set(s['train']) & set(s['validation'])) and not (set(s['test']) & (set(s['train']) | set(s['validation'])))
    return p


# ---------------------------------------------------------------- test-split guard
class TestSplitGuard:
    """Process-wide refusal to open test-split files. install() wraps h5py.File and numpy.load; any path containing a
    test episode id raises RuntimeError('TEST_SPLIT_ACCESS_REFUSED ...'). Idempotent."""
    installed = None

    def __init__(self, test_ids):
        self.test = tuple(sorted(test_ids))
        assert len(self.test) == 8
        self.checked = 0

    def check(self, path):
        s = os.fspath(path) if isinstance(path, (str, bytes, os.PathLike)) else str(getattr(path, 'name', ''))
        s = s.decode() if isinstance(s, bytes) else s
        self.checked += 1
        for t in self.test:
            if t in s:
                raise RuntimeError(f'TEST_SPLIT_ACCESS_REFUSED {s}')

    @classmethod
    def install(cls, test_ids=None):
        if cls.installed is not None:
            return cls.installed
        guard = cls(protocol()['split']['test'] if test_ids is None else test_ids)
        original_load = np.load

        def guarded_load(file, *args, **kwargs):
            guard.check(file)
            return original_load(file, *args, **kwargs)
        guarded_load.__wrapped__ = original_load
        np.load = guarded_load
        try:
            import h5py
            original_file = h5py.File

            class GuardedFile(original_file):
                def __init__(self, name, *args, **kwargs):
                    guard.check(name)
                    super().__init__(name, *args, **kwargs)
            h5py.File = GuardedFile
        except ImportError:
            pass
        cls.installed = guard
        return guard


# ---------------------------------------------------------------- poses and labels
def yaw_deg(q):
    """q = (qx, qy, qz, qw) (sim pose_fields order) -> yaw about world z in degrees."""
    qx, qy, qz, qw = (np.asarray(q, np.float64)[..., k] for k in range(4))
    return np.degrees(np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))


def wrap_deg(a):
    return (np.asarray(a, np.float64) + 180.0) % 360.0 - 180.0


def train_quantiles(items, train):
    """comparison_pi05.Data.q (train-only 1%/99% quantiles), same arithmetic."""
    q = {}
    st = np.concatenate([np.asarray(items[e]['state']) for e in train])
    ac = np.concatenate([np.asarray(items[e]['actions']) for e in train])
    for name, arr in [('state', st), ('action', ac)]:
        lo, hi = np.quantile(arr, [.01, .99], axis=0).astype('float32')
        q[name + '_center'] = (lo + hi) / 2
        q[name + '_scale'] = np.maximum((hi - lo) / 2, 1e-3)
    return q


def episode_windows(e, hdf5_file, source_indices, times):
    """Grasp times and labelled prepared frames of one episode. Returns list of dicts (one per block order)."""
    f = hdf5_file
    names = json.loads(f['sim'].attrs['phase_names'])
    block_ids = json.loads(f['sim'].attrs['block_ids'])
    tmap = json.loads(f['sim'].attrs['target_mapping'])
    events = json.loads(f['sim'].attrs['events_json'])
    assert json.loads(f['sim'].attrs['pose_fields']) == ['x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']
    assert f['sim'].attrs['pose_frame'] == 'environment_world_meters'
    assert [m['block_id'] for m in tmap] == list(BLOCK_ORDER), (e, [m['block_id'] for m in tmap])
    t = f['sim/time'][:]
    tp = f['sim/task_phase'][:]
    ab = f['sim/active_block'][:]
    assert np.allclose(t[source_indices], times, atol=1e-6), e
    close = names.index('close')
    out = []
    for order, m in enumerate(tmap):
        b = int(m['block_index'])
        assert block_ids[b] == m['block_id']
        tg = [x['time'] for x in events if x.get('event') == 'phase' and x.get('phase') == 'close' and x.get('block_id') == m['block_id']]
        assert len(tg) == 1, (e, m['block_id'], tg)
        tg = float(tg[0])
        rows = np.flatnonzero((tp == close) & (ab == b))
        assert len(rows) and abs(t[rows[0]] - tg) < 1e-6, (e, b, tg, t[rows[0]] if len(rows) else None)
        frames = np.flatnonzero((times >= tg + WINDOW_S[0] - T_EPS) & (times <= tg + WINDOW_S[1] + T_EPS))
        assert 15 <= len(frames) <= 25 and np.all(np.diff(frames) == 1), (e, order, frames)
        out.append(dict(order=order, block_index=b, block_id=m['block_id'], t_grasp=tg, frames=frames,
                        rows=source_indices[frames], phases=[names[k] for k in sorted(set(tp[source_indices[frames]].tolist()))]))
    assert out[0]['t_grasp'] < out[1]['t_grasp']
    return out


def r2(y, yhat):
    y, yhat = np.asarray(y, np.float64), np.asarray(yhat, np.float64)
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else float('nan')


def r2_table(labels_raw, pred_raw, order):
    """R^2 per label dimension: pooled over both blocks and per block order."""
    out = {}
    for k, name in enumerate(LABEL_NAMES):
        out[name] = {'pooled': r2(labels_raw[:, k], pred_raw[:, k]),
                     **{f'block{o}': r2(labels_raw[order == o, k], pred_raw[order == o, k]) for o in (0, 1)}}
    return out


# ---------------------------------------------------------------- ridge (20 state numbers -> label)
class Ridge:
    """Ridge regression on standardised inputs (train mean/std; zero-variance inputs dropped), unpenalised intercept."""

    def __init__(self, alpha):
        self.alpha = float(alpha)

    def fit(self, x, y):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        self.mu, sd = x.mean(0), x.std(0)
        self.keep = sd > 1e-8
        self.sd = np.where(self.keep, sd, 1.0)
        z = ((x - self.mu) / self.sd)[:, self.keep]
        self.ymu = y.mean(0)
        a = z.T @ z + self.alpha * np.eye(z.shape[1])
        self.w = np.linalg.solve(a, z.T @ (y - self.ymu))
        return self

    def predict(self, x):
        z = ((np.asarray(x, np.float64) - self.mu) / self.sd)[:, self.keep]
        return z @ self.w + self.ymu


def grouped_folds(groups, k=5):
    """Deterministic episode-grouped folds: sorted unique episodes, fold = rank % k."""
    uniq = sorted(set(groups))
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    return np.array([fold_of[g] for g in groups])


def ridge_cv_alpha(x, y, groups, alphas, k=5):
    """Per-dimension alpha minimising episode-grouped CV MSE on the train split. Returns (alphas [dims], cv table)."""
    folds = grouped_folds(groups, k)
    y = np.asarray(y, np.float64)
    mse = np.zeros((len(alphas), y.shape[1]))
    for ai, a in enumerate(alphas):
        for f in range(k):
            tr, te = folds != f, folds == f
            pred = Ridge(a).fit(x[tr], y[tr]).predict(x[te])
            mse[ai] += ((pred - y[te]) ** 2).sum(0)
    mse /= len(y)
    best = [float(alphas[i]) for i in mse.argmin(0)]
    return best, mse


def gate_decision(head_r2_y, ridge_r2_y, rule=GATE):
    """Plan section 1, AUX-src gate at step 2500 (held-out = validation approach frames, source y)."""
    need = max(rule['min_r2_y'], ridge_r2_y + rule['margin_over_ridge'])
    ok = bool(np.isfinite(head_r2_y) and head_r2_y >= rule['min_r2_y'] and head_r2_y >= ridge_r2_y + rule['margin_over_ridge'])
    return dict(passed=ok, head_r2_y=float(head_r2_y), ridge_r2_y=float(ridge_r2_y), required_r2_y=float(need), rule=rule)


def load_labels(path=LABELS):
    """Label arrays + metadata; checks the npz sha256 against the metadata/manifest written next to it."""
    meta = json.loads(LABELS_META.read_text()) if Path(path) == LABELS else json.loads(Path(path).with_suffix('.json').read_text())
    assert meta['outputs'][Path(path).name] == sha256(path), 'label file changed since it was built'
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    return d, meta


def write_manifest(directory, names, out_name='SHA256SUMS'):
    """sha256sum-format manifest of the given files in `directory`."""
    directory = Path(directory)
    lines = [f'{sha256(directory / n)}  {n}' for n in sorted(names)]
    (directory / out_name).write_text('\n'.join(lines) + '\n')
    return lines


def json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def finite_or_none(x):
    return float(x) if x is not None and math.isfinite(x) else None
