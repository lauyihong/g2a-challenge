"""F1 trainer: the E1 recipe (comparison_pi05_v3.py, unmodified and imported) on demos + D1 generated episodes.

Same construction as precision_20261019/e6/train_e6.py (validated): only the data object is replaced.
  * demo windows: split['train'] from comparison/prepared (--demo-labels original) or prepared_relabel_v6/train (e6);
  * D1 windows: every episode in --d1-root (prepare_gen.py output), windows start ONLY at imaged frames
    (image_frames.npy, 5 Hz) with i < T-15; images.npy there is compact and indexed through ImageRows;
  * mixing: uniform sampling over a window list in which the demo windows are replicated so that D1 windows make up
    --d1-frac of the list (actual fraction recorded in config.json);
  * validation (checkpoint selection): the 7 split['validation'] demos from comparison/prepared, as E1;
  * normalization: E1's pi_normalization.npz pinned by sha256, never recomputed; split['test'] never opened.
Everything else (sampler, events features from the label sequence, loss, optimizer, checkpoints) is E1's code.

usage (training root, openpi venv):
  python -u <this> --name NAME --deadline-utc ISO --d1-root comparison/prepared_d1_v1 [--d1-frac 0.5]
         [--demo-labels original|e6] [--runs-root DIR --smoke-steps N]
"""
import os
import sys

B = '/nvme4/tower-challenge-training'
if B not in sys.path:
    sys.path.insert(0, B)
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.90')
os.environ.setdefault('TOWER_DEADLINE', '2099-01-01T00:00:00+00:00')
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import comparison_pi05_v3 as v3  # noqa: E402
import comparison_pi05 as base  # noqa: E402

C = Path(B) / 'comparison'
ORIGINAL = C / 'prepared'
RELABEL = C / 'prepared_relabel_v6' / 'train'
E1_RUN = C / 'runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015'
E1_NORM = E1_RUN / 'pi_normalization.npz'
E1_NORM_SHA256 = 'b7af3aff33a157b47d04c9de7ec959e8a1b7b8ce4ec31a2670ee8c0c3a3dd3a3'
PROTOCOL_SHA256 = '496fe9cf2c535e0676b082da7c0ab95a6fe3f3e73b42bf4ab9346d6ed5d76841'
G42_INIT = C / 'runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params'
E1_RECIPE = ['--seed', '42', '--steps', '7500', '--batch-size', '8', '--peak-lr', '5e-6', '--warmup-steps', '100',
             '--phase-input', 'events', '--checkpoints', 'best_and_final', '--eval-every', '500', '--init-params', str(G42_INIT)]
E1_KEYS = ['seed', 'steps', 'batch_size', 'peak_lr', 'warmup_steps', 'ema', 'state_mode', 'state_noise', 'phase_input',
           'checkpoints', 'transition_weight', 'pad_end', 'pad_stride', 'eval_every', 'init_params']
Q_KEYS = ['state_center', 'state_scale', 'action_center', 'action_scale']


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _protocol():
    raw = (C / 'data_protocol.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PROTOCOL_SHA256, 'data_protocol.json changed'
    return json.loads(raw)


TEST = frozenset(_protocol()['split']['test'])


def _audit(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if any(t in path for t in TEST):
            raise RuntimeError(f'test-split file opened: {path}')


sys.addaudithook(_audit)


def pinned_q():
    assert sha256_file(E1_NORM) == E1_NORM_SHA256, 'E1 pi_normalization.npz changed'
    q = dict(np.load(E1_NORM))
    return {k: q[k] for k in Q_KEYS}


class ImageRows:
    """images[i] for a 10 Hz frame i of a D1 episode; only imaged frames exist (windows start nowhere else)."""

    def __init__(self, arr, frames, T):
        self.arr, self.row = arr, np.full(T, -1, np.int64)
        self.row[frames] = np.arange(len(frames))

    def __getitem__(self, i):
        r = self.row[int(i)]
        assert r >= 0, f'frame {i} has no image'
        return self.arr[r]

    def __len__(self):
        return len(self.row)


class ChunkActions:
    """DAgger item: np.asarray() gives the EXECUTED student commands (event counters are computed from them, as the
    server would); a 16-step slice starting at a labelled frame gives the teacher's label chunk for that state."""

    def __init__(self, executed, chunks, frames):
        self.executed, self.chunks = executed, chunks
        self.row = np.full(len(executed), -1, np.int64)
        self.row[frames] = np.arange(len(frames))

    def __getitem__(self, key):
        if isinstance(key, slice) and key.start is not None and key.stop is not None and key.stop - key.start == 16:
            r = self.row[key.start]
            assert r >= 0, f'frame {key.start} has no teacher label'
            return self.chunks[r]
        return np.asarray(self.executed)[key]

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self.executed)
        return a.astype(dtype) if dtype is not None else a

    def __len__(self):
        return len(self.executed)


class MixData(base.Data):
    def __init__(self, d1_root, d1_frac=0.5, demo_root=ORIGINAL, extra_roots=()):
        self.protocol = _protocol()
        self.norm = dict(np.load(C / 'norms.npz'))
        self.items, d1_ids = {}, []
        for e in self.protocol['split']['train']:
            assert e not in TEST
            self.items[e] = {k: np.load(demo_root / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']}
        for e in self.protocol['split']['validation']:
            self.items[e] = {k: np.load(ORIGINAL / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']}
        self.d1 = []
        for d in [x for root in (d1_root, *extra_roots) for x in sorted(Path(root).glob('tr_*'))]:
            st = np.load(d / 'state.npy', mmap_mode='r')
            fr = np.load(d / 'image_frames.npy')
            act = np.load(d / 'actions.npy', mmap_mode='r')
            if (d / 'chunks.npy').exists():
                act = ChunkActions(act, np.load(d / 'chunks.npy', mmap_mode='r'), fr)
            key = d.name if d.name not in self.items else f'{d.parent.name}/{d.name}'
            self.items[key] = dict(images=ImageRows(np.load(d / 'images.npy', mmap_mode='r'), fr, len(st)), state=st,
                                   actions=act, phase=np.load(d / 'phase.npy'))
            d1_ids += [(key, int(i)) for i in fr if i < len(st) - 15]
            self.d1.append(key)
        demo_ids = [(e, i) for e in self.protocol['split']['train'] for i in range(len(self.items[e]['state']) - 15)]
        # replicate whichever side is smaller so that generated windows make up ~d1_frac of the uniform sampling list
        want = d1_frac / max(1 - d1_frac, 1e-9)              # generated : demo
        rep, rep_g = 1, 1
        if d1_ids and len(d1_ids) >= want * len(demo_ids):
            rep = max(1, int(round(len(d1_ids) / (want * len(demo_ids)))))
        elif d1_ids:
            rep_g = max(1, int(round(want * len(demo_ids) / len(d1_ids))))
        self.ids = {'train': demo_ids * rep + d1_ids * rep_g,
                    'validation': [(e, i) for e in self.protocol['split']['validation'] for i in range(len(self.items[e]['state']) - 15)]}
        self.mix = dict(demo_windows=len(demo_ids), demo_replication=rep, generated_replication=rep_g, d1_windows=len(d1_ids), d1_episodes=len(self.d1),
                        d1_fraction_actual=len(d1_ids) * rep_g / max(1, len(self.ids['train'])), d1_fraction_requested=d1_frac)
        self.q = pinned_q()
        tokpath = Path(os.environ['OPENPI_DATA_HOME']) / 'big_vision/paligemma_tokenizer.model'
        assert tokpath.exists()
        self.tokenizer_sha = hashlib.sha256(tokpath.read_bytes()).hexdigest()
        tok = base.tokenizer.PaligemmaTokenizer(max_len=128)
        maxlen = 0
        for e, item in self.items.items():
            states = np.clip((np.asarray(item['state']) - self.q['state_center']) / self.q['state_scale'], -1, 1)
            tokens, masks = zip(*(tok.tokenize(base.PROMPT, s) for s in states))
            item['tokens'] = np.array(tokens, dtype=np.int32)
            item['masks'] = np.array(masks, dtype=bool)
            maxlen = max(maxlen, int(item['masks'].sum(1).max()))
        assert maxlen < 128
        print('D1_DATA_READY', json.dumps(self.mix), 'max_tokens', maxlen, flush=True)


def main(argv=None, data=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--deadline-utc', required=True)
    ap.add_argument('--d1-root', required=True)
    ap.add_argument('--d1-frac', type=float, default=0.5, help='fraction of windows from generated data (D1 + DAgger)')
    ap.add_argument('--extra-root', action='append', default=[], help='more generated roots, e.g. DAgger-labelled rollouts')
    ap.add_argument('--demo-labels', choices=['original', 'e6'], default='original')
    ap.add_argument('--runs-root', default=None)
    ap.add_argument('--smoke-steps', type=int, default=None)
    args = ap.parse_args(argv)
    recipe = list(E1_RECIPE)
    if args.smoke_steps is not None:
        assert args.runs_root
        recipe[recipe.index('--steps') + 1] = str(args.smoke_steps)
    if args.runs_root:
        root = Path(args.runs_root).resolve()
        assert root != C.resolve() and not str(root).startswith(str((C / 'runs').resolve()))
        (root / 'runs').mkdir(parents=True, exist_ok=True)
        link = root / 'data_protocol.sha256'
        if not link.exists():
            link.symlink_to(C / 'data_protocol.sha256')
        v3.R = root
    d1_root = Path(args.d1_root) if Path(args.d1_root).is_absolute() else Path(B) / args.d1_root
    if data is None:
        extra = [Path(r) if Path(r).is_absolute() else Path(B) / r for r in args.extra_root]
        data = MixData(d1_root, args.d1_frac, ORIGINAL if args.demo_labels == 'original' else RELABEL, extra)
    v3.Data = lambda: data
    e1_config = json.loads((E1_RUN / 'config.json').read_text())
    original_write_json = v3.write_json

    def write_json(path, value):
        if Path(path).name == 'config.json':
            for k in E1_KEYS:
                if k == 'steps' and args.smoke_steps is not None:
                    continue
                assert value[k] == e1_config[k], f'recipe differs from E1 in {k}'
            value = {**value, 'd1': dict(
                wrapper=str(Path(__file__).resolve()), wrapper_sha256=sha256_file(Path(__file__).resolve()),
                d1_root=str(d1_root), d1_manifest_sha256=sha256_file(d1_root / 'MANIFEST.sha256'), extra_roots=args.extra_root,
                demo_labels=args.demo_labels, mix=data.mix, pinned_normalization_sha256=E1_NORM_SHA256,
                test_split_loaded=False,
                declaration='privileged scripted teacher demonstrations generated in the v007 replica (train_rand_v1 '
                            'scenes from split train bases); must be declared in the method description')}
        original_write_json(path, value)

    v3.write_json = write_json
    sys.argv = ['comparison_pi05_v3.py', '--name', args.name, '--deadline-utc', args.deadline_utc] + recipe
    print('D1_TRAIN', json.dumps({'argv': sys.argv[1:], 'runs_root': str(v3.R)}), flush=True)
    try:
        v3.main()
    finally:
        v3.write_json = original_write_json


if __name__ == '__main__':
    main()
