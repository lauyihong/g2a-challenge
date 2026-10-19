"""E3 (Spatial Forcing, 2026-10-15): VGGT teacher-feature store and target positional embedding. numpy only.

Written by sf_vggt_features.py, read by comparison_pi05_v5_sf.py (design: E3_SPATIAL_FORCING_DESIGN.md, sections 3-4).
Layout of evaluation/pi05_v4_20261015/vggt_features/:
  <episode>.npy           float16 [T, 3, 16, 16, D=2048]. Row t = frame t of comparison/prepared/<episode>/images.npy (every
                          frame of every training and validation episode; no test episode). Cameras in openpi IMAGE_KEYS order
                          (left_back_camera = base/reference view, left_wrist_camera, back_wrist_camera). Value = frozen VGGT-1B
                          aggregator, last layer (frame + global = 2048), the 3 views of one frame as one VGGT sequence, special
                          tokens dropped, 37x37 patch grid resampled to 16x16 (bilinear, align_corners=True). No positional
                          embedding (stored separately: resampling is linear, so pool(F + PE) = pool(F) + pool(PE)).
  <episode>.progress.npy  uint8 [T]; 1 = frame written and flushed. Resume marker, removed when the episode is complete.
  <episode>.json          completion record (frames, sha256, max_abs, sha256 of the source images.npy).
  pe16.npy                float32 [16, 16, D]: 0.1 x VGGT sin-cos UV embedding on the 37x37 grid, resampled like the features.
  manifest.json           all of the above plus the VGGT code commit, weights sha256 and data protocol sha256.
Token j = 16 * row + col of a camera corresponds to grid cell (row, col), as in the official openpi-SF code.
"""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

GRID = 16            # SigLIP So400m/14 at 224: 16 x 16 tokens per camera
VGGT_GRID = 37       # VGGT patch grid at 518 / 14
CAMERAS = 3
DIM = 2048           # VGGT aggregator frame + global features
PE_RATIO = 0.1       # openpi-SF _apply_pos_embed ratio
PE_OMEGA = 100.0
LAYOUT = 'frame-major [T, camera(IMAGE_KEYS order), row, col, channel], float16, no positional embedding'


# ---------- positional embedding (numpy copy of vggt/heads/utils.py, used as in openpi-SF interpolate_pooling) ----------
def uv_grid(width, height, aspect_ratio=None):
    """create_uv_grid: [height, width, 2], [..., 0] = x (u), [..., 1] = y (v)."""
    if aspect_ratio is None:
        aspect_ratio = float(width) / float(height)
    diag = (aspect_ratio ** 2 + 1.0) ** 0.5
    span_x, span_y = aspect_ratio / diag, 1.0 / diag
    x = np.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width)
    y = np.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height)
    uu, vv = np.meshgrid(x, y, indexing='xy')
    return np.stack([uu, vv], axis=-1)


def sincos_1d(embed_dim, pos, omega_0=PE_OMEGA):
    """make_sincos_pos_embed: [M, embed_dim] = [sin(pos * omega), cos(pos * omega)]."""
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64) / (embed_dim / 2.0)
    omega = 1.0 / omega_0 ** omega
    out = np.einsum('m,d->md', np.asarray(pos, dtype=np.float64).reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def grid_embed(grid, embed_dim, omega_0=PE_OMEGA):
    """position_grid_to_embed: [H, W, 2] -> [H, W, embed_dim] = [emb(x), emb(y)]."""
    h, w, _ = grid.shape
    flat = grid.reshape(-1, 2)
    emb = np.concatenate([sincos_1d(embed_dim // 2, flat[:, 0], omega_0), sincos_1d(embed_dim // 2, flat[:, 1], omega_0)], axis=-1)
    return emb.reshape(h, w, embed_dim)


def resize_align_corners(x, size):
    """Bilinear resize of [H, W, C] to [size, size, C] with align_corners=True (torch F.interpolate semantics)."""
    def axis(n_in):
        pos = np.arange(size, dtype=np.float64) * ((n_in - 1) / (size - 1))
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, n_in - 2)
        return i0, (pos - i0)
    x = np.asarray(x, dtype=np.float64)
    i0, f = axis(x.shape[0])
    x = x[i0] * (1 - f)[:, None, None] + x[i0 + 1] * f[:, None, None]
    j0, g = axis(x.shape[1])
    return x[:, j0] * (1 - g)[None, :, None] + x[:, j0 + 1] * g[None, :, None]


def pe16_numpy(dim=DIM):
    """Target positional embedding at the 16 x 16 token grid (square 518 x 518 VGGT input, so aspect ratio 1)."""
    pe = grid_embed(uv_grid(VGGT_GRID, VGGT_GRID, aspect_ratio=1.0), dim) * PE_RATIO
    return resize_align_corners(pe, GRID).astype(np.float32)


# ---------- files ----------
def sha256_file(path, chunk=64 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            block = f.read(chunk)
            if not block:
                return h.hexdigest()
            h.update(block)


def atomic_write_bytes(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, value):
    atomic_write_bytes(path, (json.dumps(value, indent=2) + '\n').encode())


def atomic_save_npy(path, array):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def episode_bytes(frames, dim=DIM):
    return frames * CAMERAS * GRID * GRID * dim * 2


# ---------- reader ----------
class FeatureStore:
    """Read-only view of a complete store for the given episodes.

    frames_of: {episode: number of prepared frames}; every listed episode must be complete with exactly that many rows.
    verify: recompute the sha256 of every feature file (and of the source images.npy when images_root is given) and
    compare with the manifest (parallel; also warms the page cache for training).
    """

    def __init__(self, root, frames_of, protocol_sha, verify=True, images_root=None, allow_synthetic=False, threads=16):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'manifest.json').read_text())
        m = self.manifest
        assert m.get('complete') is True, 'feature store is not complete'
        assert m['protocol_sha256'] == protocol_sha, 'feature store was made for another data protocol'
        assert m['layout'] == LAYOUT and m['grid'] == GRID and m['cameras_count'] == CAMERAS
        assert allow_synthetic or not m.get('synthetic', False), 'synthetic (test) feature store'
        self.dim = int(m['dim'])
        missing = sorted(set(frames_of) - set(m['episodes']))
        assert not missing, f'episodes missing from the feature store: {missing[:5]}'
        self.arrays = {}
        for e, frames in frames_of.items():
            info = m['episodes'][e]
            assert info['frames'] == frames, f'{e}: {info["frames"]} feature rows, {frames} prepared frames'
            assert not (self.root / f'{e}.progress.npy').exists(), f'{e} is incomplete'
            a = np.load(self.root / f'{e}.npy', mmap_mode='r')
            assert a.shape == (frames, CAMERAS, GRID, GRID, self.dim) and a.dtype == np.float16, (e, a.shape, a.dtype)
            self.arrays[e] = a
        self.pe16 = np.load(self.root / 'pe16.npy')
        assert self.pe16.shape == (GRID, GRID, self.dim) and self.pe16.dtype == np.float32
        assert sha256_file(self.root / 'pe16.npy') == m['pe16_sha256']
        self.pe_max_abs_diff = float(np.abs(self.pe16 - pe16_numpy(self.dim)).max())
        assert self.pe_max_abs_diff < 1e-5, f'pe16.npy differs from the reference embedding by {self.pe_max_abs_diff}'
        self.verified = False
        if verify:
            jobs = [(self.root / f'{e}.npy', m['episodes'][e]['sha256']) for e in frames_of]
            if images_root is not None:
                jobs += [(Path(images_root) / e / 'images.npy', m['episodes'][e]['images_sha256']) for e in frames_of]
            with ThreadPoolExecutor(threads) as pool:
                bad = [str(p) for (p, want), got in zip(jobs, pool.map(lambda j: sha256_file(j[0]), jobs)) if got != want]
            assert not bad, f'sha256 mismatch: {bad[:5]}'
            self.verified = True

    def batch(self, ids):
        """[len(ids), 3, 16, 16, D] float16 for (episode, frame) pairs."""
        return np.stack([self.arrays[e][i] for e, i in ids])
