"""E3 (Spatial Forcing, 2026-10-15): frozen VGGT-1B teacher features for every frame of the Task3-2 training and
validation episodes (never the test episodes). Layout and reader: sf_store.py. Design: E3_SPATIAL_FORCING_DESIGN.md s.4.

Per frame: the 3 prepared 224x224 RGB views (openpi IMAGE_KEYS order, base = left_back_camera first = VGGT reference
frame), uint8 / 255 -> bicubic 518x518 (align_corners=False, no clamp; as openpi-SF preprocess_images_from_openpi) ->
VGGT aggregator under bf16 autocast -> last layer [S, 5 + 37*37, 2048] -> drop the 5 special tokens -> 37x37 -> 16x16
bilinear (align_corners=True; = openpi-SF interpolate_pooling for 3 x 256 VLA tokens) -> float16. The positional
embedding is stored once as pe16.npy (SF adds it before the same linear resampling).

Resumable: per-episode memmap plus a per-frame progress file written after each flushed batch; rerun the same command.
Disk: checked before any write (estimate printed; aborts above --max-gb or if fewer than --floor-gib would remain).
Only the openpi venv's existing packages are used (torch 2.7.1, safetensors). GPU use is decided by the caller
(run_e3_chain.sh: CUDA_VISIBLE_DEVICES=6 after E1); --device cpu for tests.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sf_store as S  # noqa: E402

TRAINING = Path('/nvme4/tower-challenge-training')
R = TRAINING / 'comparison'
VGGT_COMMIT = 'a288dd0f14786c93483e45524328726ab7b1b4ce'
WEIGHTS_REPO = 'facebook/VGGT-1B'
WEIGHTS_REVISION = '860abec7937da0a4c03c41d3c269c366e82abdf9'
WEIGHTS_SHA256 = 'f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e'
WEIGHTS_BYTES = 5026367224
DEFAULT_CODE = HERE / 'third_party' / f'vggt_{VGGT_COMMIT[:7]}'
DEFAULT_WEIGHTS = HERE / 'third_party' / f'VGGT-1B_{WEIGHTS_REVISION[:7]}' / 'model.safetensors'
IMG = 518
FP16_LIMIT = 6.0e4
EXIT_ETA, EXIT_RANGE, EXIT_DISK = 3, 4, 5


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(tag, value):
    print(tag, json.dumps(value), flush=True)


# ---------------- reference positional embedding (torch, as openpi-SF vggt/heads/utils.py) ----------------
def pe16_torch(dim=S.DIM):
    """_apply_pos_embed on a 37x37 zero map (aspect W/H = 1), then the same resampling as the features."""
    def create_uv_grid(width, height, aspect_ratio):
        diag = (aspect_ratio ** 2 + 1.0) ** 0.5
        sx, sy = aspect_ratio / diag, 1.0 / diag
        x = torch.linspace(-sx * (width - 1) / width, sx * (width - 1) / width, steps=width, dtype=torch.float32)
        y = torch.linspace(-sy * (height - 1) / height, sy * (height - 1) / height, steps=height, dtype=torch.float32)
        uu, vv = torch.meshgrid(x, y, indexing='xy')
        return torch.stack((uu, vv), dim=-1)

    def make_sincos(embed_dim, pos, omega_0=100):
        omega = torch.arange(embed_dim // 2, dtype=torch.double)
        omega /= embed_dim / 2.0
        omega = 1.0 / omega_0 ** omega
        out = torch.einsum('m,d->md', pos.reshape(-1).double(), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1).float()

    grid = create_uv_grid(S.VGGT_GRID, S.VGGT_GRID, 1.0)
    flat = grid.reshape(-1, 2)
    emb = torch.cat([make_sincos(dim // 2, flat[:, 0]), make_sincos(dim // 2, flat[:, 1])], dim=-1)
    pe = (emb.view(S.VGGT_GRID, S.VGGT_GRID, dim) * S.PE_RATIO).permute(2, 0, 1)[None]
    pe = F.interpolate(pe, size=(S.GRID, S.GRID), mode='bilinear', align_corners=True)
    return pe[0].permute(1, 2, 0).contiguous().numpy()


def pe_from_vggt_code(dim=S.DIM):
    """The same embedding through the downloaded vggt code (cross-check)."""
    from vggt.heads.utils import create_uv_grid, position_grid_to_embed
    pe = position_grid_to_embed(create_uv_grid(S.VGGT_GRID, S.VGGT_GRID, aspect_ratio=1.0, dtype=torch.float32), dim)
    pe = (pe * S.PE_RATIO).permute(2, 0, 1)[None]
    return F.interpolate(pe, size=(S.GRID, S.GRID), mode='bilinear', align_corners=True)[0].permute(1, 2, 0).numpy()


# ---------------- backends ----------------
class VGGTBackend:
    name = 'vggt'

    def __init__(self, code_dir, weights, device):
        code_dir, weights = Path(code_dir), Path(weights)
        assert (code_dir / 'vggt' / 'models' / 'aggregator.py').is_file(), f'VGGT code missing: {code_dir} (run fetch_vggt.sh)'
        assert weights.is_file(), f'VGGT weights missing: {weights} (run fetch_vggt.sh)'
        assert weights.stat().st_size == WEIGHTS_BYTES, f'unexpected weights size {weights.stat().st_size}'
        t = time.monotonic()
        self.weights_sha256 = S.sha256_file(weights)
        assert self.weights_sha256 == WEIGHTS_SHA256, f'weights sha256 {self.weights_sha256}'
        sys.path.insert(0, str(code_dir))
        from vggt.models.aggregator import Aggregator
        from safetensors.torch import load_file
        state = load_file(str(weights))  # safetensors: no pickle
        prefix = 'aggregator.'
        agg_state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        assert agg_state, 'no aggregator.* tensors in the weights'
        self.model = Aggregator()  # VGGT-1B: img_size 518, patch 14, embed_dim 1024, depth 24
        self.model.load_state_dict(agg_state, strict=True)
        del state, agg_state
        self.model.eval().requires_grad_(False).to(device)
        self.device = torch.device(device)
        self.aggregator_sha256 = S.sha256_file(code_dir / 'vggt' / 'models' / 'aggregator.py')
        self.pe_vggt = pe_from_vggt_code()
        log('VGGT_READY', {'seconds': time.monotonic() - t, 'device': str(self.device),
                           'params': sum(p.numel() for p in self.model.parameters()), 'weights_sha256': self.weights_sha256})

    @torch.no_grad()
    def __call__(self, images):
        """images [B, S, 3, 518, 518] float32 in [0, 1] -> [B, S, 37*37, 2048] float32."""
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            out, start = self.model(images)
        assert start == 5
        return out[-1][:, :, start:, :].float()


class DummyBackend:
    """Deterministic stand-in with the aggregator's output layout (CPU tests of everything except the network)."""
    name = 'dummy'

    def __init__(self, device, dim):
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(3, dim, generator=g).to(device)
        self.b = torch.randn(S.VGGT_GRID * S.VGGT_GRID, dim, generator=g).to(device) * 0.1
        self.device = torch.device(device)
        self.weights_sha256 = None
        self.aggregator_sha256 = None
        self.pe_vggt = None

    @torch.no_grad()
    def __call__(self, images):
        b, s = images.shape[:2]
        p = F.avg_pool2d(images.reshape(b * s, 3, IMG, IMG), 14)  # [b*s, 3, 37, 37]
        f = torch.einsum('nchw,cd->nhwd', p, self.w).reshape(b * s, -1, self.w.shape[1]) + self.b
        return torch.sin(3 * f).reshape(b, s, -1, self.w.shape[1])


def pooled_features(backend, frames_u8):
    """frames_u8 [B, 3, 224, 224, 3] uint8 -> (float16 [B, 3, 16, 16, D], max |x| before the cast)."""
    x = torch.from_numpy(np.ascontiguousarray(frames_u8)).to(backend.device)
    x = x.permute(0, 1, 4, 2, 3).float() / 255.0
    b, s = x.shape[:2]
    x = F.interpolate(x.reshape(b * s, 3, x.shape[-2], x.shape[-1]), size=(IMG, IMG), mode='bicubic',
                      align_corners=False).reshape(b, s, 3, IMG, IMG)
    h = backend(x)
    d = h.shape[-1]
    h = h.reshape(b * s, S.VGGT_GRID, S.VGGT_GRID, d).permute(0, 3, 1, 2)
    p = F.interpolate(h, size=(S.GRID, S.GRID), mode='bilinear', align_corners=True)
    p = p.permute(0, 2, 3, 1).reshape(b, s, S.GRID, S.GRID, d)
    finite = bool(torch.isfinite(p).all())
    peak = float(p.abs().max()) if finite else float('inf')
    return p.half().cpu().numpy(), peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'vggt_features'))
    ap.add_argument('--prepared', default=str(R / 'prepared'))
    ap.add_argument('--protocol', default=str(R / 'data_protocol.json'))
    ap.add_argument('--splits', default='train,validation', help='never test')
    ap.add_argument('--backend', choices=['vggt', 'dummy'], default='vggt')
    ap.add_argument('--dummy-dim', type=int, default=S.DIM)
    ap.add_argument('--vggt-code', default=str(DEFAULT_CODE))
    ap.add_argument('--weights', default=str(DEFAULT_WEIGHTS))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=16, help='frames per VGGT call (x3 views)')
    ap.add_argument('--max-gb', type=float, default=150.0)
    ap.add_argument('--floor-gib', type=float, default=20.0)
    ap.add_argument('--finish-by', default=None, help='ISO time; exit 3 (resumable) if the projected end is later')
    ap.add_argument('--estimate-only', action='store_true')
    ap.add_argument('--stop-after-batches', type=int, default=0, help='tests: simulate an interruption')
    args = ap.parse_args()
    assert 'test' not in args.splits.split(','), 'test episodes are never processed'
    out, prepared = Path(args.out), Path(args.prepared)
    protocol_path = Path(args.protocol)
    protocol = json.loads(protocol_path.read_text())
    protocol_sha = S.sha256_file(protocol_path)
    assert protocol['cameras'] == ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera'], protocol['cameras']
    episodes = [(e, s) for s in args.splits.split(',') for e in protocol['split'][s]]
    frames = {}
    for e, _ in episodes:
        shape = np.load(prepared / e / 'images.npy', mmap_mode='r').shape
        assert shape[1:] == (3, 224, 224, 3), (e, shape)
        frames[e] = shape[0]
    dim = S.DIM if args.backend == 'vggt' else args.dummy_dim
    out.mkdir(parents=True, exist_ok=True)

    def done(e):
        return (out / f'{e}.json').exists()

    total_bytes = sum(S.episode_bytes(n, dim) for n in frames.values())
    left_frames = {}
    for e, n in frames.items():
        if done(e):
            continue
        prog = out / f'{e}.progress.npy'
        left_frames[e] = n - int(np.load(prog).sum()) if prog.exists() else n
    remaining_bytes = sum(S.episode_bytes(n, dim) for n in left_frames.values())
    free = os.statvfs(out).f_bavail * os.statvfs(out).f_frsize
    estimate = {'episodes': len(episodes), 'frames': int(sum(frames.values())),
                'frames_by_split': {s: int(sum(frames[e] for e, x in episodes if x == s)) for s in args.splits.split(',')},
                'bytes_per_frame': S.episode_bytes(1, dim), 'total_GiB': total_bytes / 2**30, 'total_GB': total_bytes / 1e9,
                'remaining_GiB': remaining_bytes / 2**30, 'free_GiB': free / 2**30, 'floor_GiB': args.floor_gib,
                'max_GB': args.max_gb, 'out': str(out)}
    log('DISK_ESTIMATE', estimate)
    if total_bytes / 1e9 > args.max_gb:
        print('ABORT_DISK: estimate above --max-gb', flush=True)
        sys.exit(EXIT_DISK)
    if free - remaining_bytes < args.floor_gib * 2**30:
        print('ABORT_DISK: would leave less than the free-disk floor', flush=True)
        sys.exit(EXIT_DISK)
    if args.estimate_only:
        return

    if args.device.startswith('cuda'):
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, 'expose exactly one GPU (CUDA_VISIBLE_DEVICES)'
    torch.set_grad_enabled(False)
    backend = (VGGTBackend(args.vggt_code, args.weights, args.device) if args.backend == 'vggt'
               else DummyBackend(args.device, dim))
    pe = pe16_torch(dim)
    pe_np_diff = float(np.abs(pe - S.pe16_numpy(dim)).max())
    pe_vggt_diff = None if backend.pe_vggt is None else float(np.abs(pe - backend.pe_vggt).max())
    assert pe_np_diff < 1e-5 and (pe_vggt_diff is None or pe_vggt_diff < 1e-5), (pe_np_diff, pe_vggt_diff)
    pe_path = out / 'pe16.npy'
    if pe_path.exists():
        assert np.array_equal(np.load(pe_path), pe), 'existing pe16.npy differs'
    else:
        S.atomic_save_npy(pe_path, pe)
    finish_by = datetime.fromisoformat(args.finish_by).timestamp() if args.finish_by else None
    t0, frames_done, batches, peak_all = time.monotonic(), 0, 0, 0.0
    todo_frames = sum(left_frames.values())
    rate_start = None
    for e, split in episodes:
        path, prog_path = out / f'{e}.npy', out / f'{e}.progress.npy'
        n = frames[e]
        if done(e):
            info = json.loads((out / f'{e}.json').read_text())
            assert info['frames'] == n and path.stat().st_size == info['bytes'], f'{e}: completion record does not match'
            continue
        shape = (n, S.CAMERAS, S.GRID, S.GRID, dim)
        if path.exists():
            arr = np.lib.format.open_memmap(path, mode='r+')
            assert arr.shape == shape and arr.dtype == np.float16, (e, arr.shape, arr.dtype)
            progress = np.load(prog_path) if prog_path.exists() else np.zeros(n, np.uint8)
        else:
            arr = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=shape)
            progress = np.zeros(n, np.uint8)
            S.atomic_save_npy(prog_path, progress)
        images = np.load(prepared / e / 'images.npy', mmap_mode='r')
        peak_ep = 0.0
        todo = np.flatnonzero(progress == 0)
        for k in range(0, len(todo), args.batch):
            idx = todo[k:k + args.batch]
            feats, peak = pooled_features(backend, images[idx])
            if not np.isfinite(peak) or peak >= FP16_LIMIT:
                log('ABORT_RANGE', {'episode': e, 'frames': idx.tolist(), 'max_abs': peak})
                sys.exit(EXIT_RANGE)
            arr[idx] = feats
            arr.flush()
            progress[idx] = 1
            S.atomic_save_npy(prog_path, progress)
            peak_ep, peak_all = max(peak_ep, peak), max(peak_all, peak)
            frames_done += len(idx)
            batches += 1
            if batches == 2:  # exclude the first (warm-up) batch from the rate
                rate_start = (time.monotonic(), frames_done)
            if batches % 50 == 0 or batches in (1, 2, 5):
                now = time.monotonic()
                fps = ((frames_done - rate_start[1]) / (now - rate_start[0])) if rate_start and now > rate_start[0] and frames_done > rate_start[1] else None
                eta = (todo_frames - frames_done) / fps if fps else None
                log('PROGRESS', {'time': utc(), 'episode': e, 'frames_done': frames_done, 'frames_todo': todo_frames,
                                 'frames_per_second': fps, 'eta_minutes': None if eta is None else eta / 60,
                                 'max_abs': peak_all, 'elapsed_minutes': (now - t0) / 60})
                if finish_by and eta is not None and batches >= 5 and time.time() + eta > finish_by:
                    log('ABORT_ETA', {'projected_end': datetime.fromtimestamp(time.time() + eta, timezone.utc).isoformat(),
                                      'finish_by': args.finish_by})
                    sys.exit(EXIT_ETA)
            if args.stop_after_batches and batches >= args.stop_after_batches:
                log('STOPPED_FOR_TEST', {'batches': batches})
                sys.exit(0)
        del arr
        record = {'episode': e, 'split': split, 'frames': n, 'shape': list(shape), 'bytes': path.stat().st_size,
                  'sha256': S.sha256_file(path), 'max_abs': float(peak_ep) if peak_ep else None,
                  'images_sha256': S.sha256_file(prepared / e / 'images.npy'), 'completed': utc()}
        if record['max_abs'] is None:  # resumed with nothing left to compute: measure from the file
            record['max_abs'] = float(np.abs(np.load(path, mmap_mode='r').astype(np.float32)).max())
        S.atomic_write_json(out / f'{e}.json', record)
        prog_path.unlink()
        log('EPISODE_DONE', {k: record[k] for k in ('episode', 'split', 'frames', 'max_abs', 'sha256')})

    # Determinism: recompute the first 4 frames of the first episode and compare with the stored rows.
    first = episodes[0][0]
    again, _ = pooled_features(backend, np.load(prepared / first / 'images.npy', mmap_mode='r')[:4])
    stored = np.load(out / f'{first}.npy', mmap_mode='r')[:4].astype(np.float32)
    det = {'episode': first, 'frames': 4, 'max_abs_diff': float(np.abs(again.astype(np.float32) - stored).max()),
           'max_abs': float(np.abs(stored).max())}
    records = {e: json.loads((out / f'{e}.json').read_text()) for e, _ in episodes}
    manifest = {
        'complete': True, 'created': utc(), 'layout': S.LAYOUT, 'grid': S.GRID, 'vggt_grid': S.VGGT_GRID,
        'cameras_count': S.CAMERAS, 'cameras': protocol['cameras'], 'dim': dim, 'dtype': 'float16',
        'backend': backend.name, 'synthetic': backend.name != 'vggt',
        'vggt_code_commit': VGGT_COMMIT if backend.name == 'vggt' else None,
        'vggt_aggregator_py_sha256': backend.aggregator_sha256,
        'weights_repo': WEIGHTS_REPO if backend.name == 'vggt' else None,
        'weights_revision': WEIGHTS_REVISION if backend.name == 'vggt' else None,
        'weights_sha256': backend.weights_sha256,
        'vggt_layer': 'aggregator output_list[-1] (layer 23 of 24), special tokens [0:5) dropped',
        'input': 'uint8/255, bicubic 224->518 (align_corners=False, no clamp), 3 views jointly, base view first; bf16 autocast',
        'pooling': '37x37 -> 16x16 bilinear align_corners=True',
        'positional_embedding': 'pe16.npy = 0.1 x vggt sin-cos UV embedding (omega 100) on 37x37, same resampling; not in the rows',
        'pe16_sha256': S.sha256_file(pe_path), 'pe_numpy_max_abs_diff': pe_np_diff, 'pe_vggt_code_max_abs_diff': pe_vggt_diff,
        'protocol_path': str(protocol_path), 'protocol_sha256': protocol_sha, 'splits': args.splits.split(','),
        'prepared': str(prepared), 'episodes': records, 'frames': int(sum(frames.values())),
        'total_bytes': int(sum(r['bytes'] for r in records.values())), 'max_abs': max(r['max_abs'] for r in records.values()),
        'determinism_check': det, 'device': str(backend.device),
        'gpu': torch.cuda.get_device_name(0) if backend.device.type == 'cuda' else None,
        'torch': torch.__version__, 'this_run_seconds': time.monotonic() - t0, 'this_run_frames': frames_done,
        'script_sha256': S.sha256_file(Path(__file__)), 'sf_store_sha256': S.sha256_file(HERE / 'sf_store.py'),
    }
    S.atomic_write_json(out / 'manifest.json', manifest)
    log('FEATURES_COMPLETE', {k: manifest[k] for k in ('frames', 'total_bytes', 'max_abs', 'determinism_check', 'this_run_seconds')})


if __name__ == '__main__':
    main()
