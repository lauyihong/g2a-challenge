"""D0 image-swap gain g: shared constants, window definitions and the data-split guard (2026-10-19).

Imported by d0_labels.py / d0_analyze.py (simulation venv: h5py + mujoco) and d0_swap.py (openpi venv).
Only numpy and the standard library here.

Split guard: every demonstration file (HDF5 or prepared/<episode>) is opened through Split.hdf5() / Split.prepared(),
which refuse any episode of split['test'] and any episode that is in neither train nor validation, and record what
was opened. Episode lists are built from data_protocol.json only (never by globbing the data directory).

Windows (pre-convergence frames only; see README.md): the verifier of the placement-precision plan (wf_51949181,
verify:aux-attention) found that in the demonstrations the arm state already fixes the grasp xy from about
t_grasp-2.0 s (R2 0.75-1.0) and the release xy from about t_release-5 s (R2 0.87-1.0). Swapping images on later frames
measures nothing useful (a correct relative visual servo gives g~0 there, and the donor's wrist view always shows an
aligned block), so those frames are refused unless --allow-post-convergence is given, and then labelled as such.
"""
import json
import hashlib
import pathlib
import numpy as np

B = pathlib.Path('/nvme4/tower-challenge-training')
C = B / 'comparison'
HDF5_DIR = B / 'data/data/task3-2_vertical_stacking_2'
PREPARED = C / 'prepared'
PROTOCOL = C / 'data_protocol.json'
HERE = pathlib.Path(__file__).resolve().parent

# Model image slots in protocol order (data_protocol.json 'cameras'; openpi IMAGE_KEYS base_0 / left_wrist_0 / right_wrist_0).
CAMERAS = ('left_back_camera', 'left_wrist_camera', 'back_wrist_camera')
# Which slots come from the donor. 'none' is the recipient's own images (the reference every swap is compared with).
VARIANTS = {'none': (), 'all': (0, 1, 2), 'back_wrist': (2,), 'left_wrist': (1,), 'left_back': (0,)}
DEFAULT_VARIANTS = ('all', 'back_wrist', 'left_wrist')

# Placement order is checked per episode from the 'released' events: block 1 = source_l2_center (index 7),
# block 2 = source_l1_center (index 6).
BLOCKS = {1: (7, 'source_l2_center'), 2: (6, 'source_l1_center')}

# lo/hi: seconds before the event; event: name in sim.attrs['events_json'] (last occurrence for the block, as in the
# verifier's scripts grasp_shortcut.py / state_shortcut_fine.py); primary: the regressor g is defined on.
WINDOWS = {
    'approach': dict(event='grasp_center_verified', lo=2.5, hi=4.5, primary='src'),
    'transport': dict(event='released', lo=5.5, hi=7.5, primary='goal'),
}
# Frames closer to the event than this are post-convergence (state already encodes the target).
CONVERGED_WITHIN = {'approach': 2.0, 'transport': 5.0}
DELTA_GRID_S = 0.1          # prepared frames are 10 Hz
FRAME_TOL_S = 0.051         # nearest 10 Hz frame to t_event - delta must be within this
CHUNK = 16


def deltas(window, stride_s=DELTA_GRID_S, lo=None, hi=None):
    w = WINDOWS[window]
    lo = w['lo'] if lo is None else lo
    hi = w['hi'] if hi is None else hi
    n = int(round((hi - lo) / stride_s))
    return np.round(lo + stride_s * np.arange(n + 1), 3)


def is_post_convergence(window, lo):
    return lo < CONVERGED_WITHIN[window] - 1e-9


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def write_manifest(path, files, extra=None):
    """sha256 manifest next to an artifact: {'files': {name: sha256}, ...extra}."""
    path = pathlib.Path(path)
    m = dict(files={str(pathlib.Path(f).name): sha256_file(f) for f in files})
    if extra:
        m.update(extra)
    path.write_text(json.dumps(m, indent=2, sort_keys=True))
    return m


class Split:
    """data_protocol.json split with a hard refusal of the test split."""

    def __init__(self, protocol=PROTOCOL):
        raw = pathlib.Path(protocol).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        p = json.loads(raw)['split']
        self.train, self.validation = list(p['train']), list(p['validation'])
        self._test = frozenset(p['test'])
        assert len(self.train) == 40 and len(self.validation) == 7 and len(self._test) == 8, 'unexpected split sizes'
        assert not (set(self.train) & self._test) and not (set(self.validation) & self._test)
        assert not (set(self.train) & set(self.validation))
        self.opened = []

    def allowed(self, e):
        if e in self._test:
            raise PermissionError(f'test-split episode refused: {e}')
        if e not in self.train and e not in self.validation:
            raise PermissionError(f'episode not in train/validation: {e}')
        return e

    def split_of(self, e):
        self.allowed(e)
        return 'train' if e in self.train else 'validation'

    def hdf5(self, e):
        p = HDF5_DIR / f'{self.allowed(e)}.hdf5'
        self.opened.append(e)
        return p

    def prepared(self, e):
        p = PREPARED / self.allowed(e)
        self.opened.append(e)
        return p

    def episode_set(self, name, train_subset=8):
        """'validation' = the 7 validation demos (= the v007 eval scenes); 'train_ref' = an evenly spaced, fixed subset
        of split['train'] (reference only: these were trained on); 'train_all' = all 40 train demos."""
        if name == 'validation':
            return list(self.validation)
        if name == 'train_all':
            return list(self.train)
        if name == 'train_ref':
            step = max(1, len(self.train) // train_subset)
            return list(self.train[::step][:train_subset])
        raise ValueError(name)

    def assert_clean(self):
        bad = sorted(set(self.opened) & self._test)
        assert not bad, f'test episodes were opened: {bad}'
        return sorted(set(self.opened))


def yaw_from_quat(q):
    """q = (qx, qy, qz, qw) (pose_fields of sim/block_poses). Returns yaw in degrees."""
    x, y, z, w = q
    return float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
