"""E6 trainer: the E1 recipe (comparison_pi05_v3.py, unmodified and imported) on comparison/prepared_relabel_v6.

E1 = pi05v3_G_events_s42_cont7500_lr5e6_20261015: init G42 step 15000 params, data/sampling seed 42, 7500 steps,
peak lr 5e-6 -> 5e-7 cosine, warmup 100, batch 8, events counters, best_and_final, validation every 500 steps.
The only differences from E1, all made by replacing the data object comparison_pi05_v3.main() constructs:
  * training windows come from prepared_relabel_v6/train (goal-corrected release labels, relabel_v6.py);
  * validation windows (checkpoint selection) come from prepared_relabel_v6/validation_eval (eval-only relabelled
    copy of the 7 validation demos; --val-labels original selects comparison/prepared instead);
  * normalization is E1's pi_normalization.npz, pinned by sha256, never recomputed from the relabelled data;
  * only split['train'] and split['validation'] are loaded; split['test'] is never opened (asserted, audit hook).
Everything else (sampler, batch construction, events features, loss, optimizer, checkpointing) is E1's code.
config.json of the run gets an extra 'e6' block (dataset manifest sha, pinned normalization sha, wrapper sha).

usage (training root, openpi venv; run_e6.sh does this):
  python -u evaluation/precision_20261019/e6/train_e6.py --name NAME --deadline-utc ISO [--val-labels relabeled|original]
         [--runs-root DIR]                         (scratch root for smoke runs; default comparison/, as E1)
         [--smoke-steps N]                         (only with --runs-root; overrides --steps, nothing else)
         [--data e6|e1ref]                         (e1ref only with --runs-root: E1's own data, for the GPU preflight)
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
import comparison_pi05_v3 as v3  # noqa: E402  (imports comparison_pi05; neither file is modified)
import comparison_pi05 as base  # noqa: E402

C = Path(B) / 'comparison'
RELABEL = C / 'prepared_relabel_v6'
ORIGINAL = C / 'prepared'
E1_RUN = C / 'runs/pi05v3_G_events_s42_cont7500_lr5e6_20261015'
E1_NORM = E1_RUN / 'pi_normalization.npz'
E1_NORM_SHA256 = 'b7af3aff33a157b47d04c9de7ec959e8a1b7b8ce4ec31a2670ee8c0c3a3dd3a3'
PROTOCOL_SHA256 = '496fe9cf2c535e0676b082da7c0ab95a6fe3f3e73b42bf4ab9346d6ed5d76841'
G42_INIT = C / 'runs/pi05v3_G_events_s42_20261014/checkpoints/15000/params'
E1_RECIPE = ['--seed', '42', '--steps', '7500', '--batch-size', '8', '--peak-lr', '5e-6', '--warmup-steps', '100',
             '--phase-input', 'events', '--checkpoints', 'best_and_final', '--eval-every', '500', '--init-params', str(G42_INIT)]
# E1 config.json values the recipe must reproduce (the rest of v3's options keep their defaults, as in E1)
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
    assert sorted(q) == sorted(Q_KEYS), sorted(q)
    return {k: q[k] for k in Q_KEYS}


class RelabelData(base.Data):
    """comparison_pi05.Data with fixed roots per split, pinned E1 normalization and no test split.

    Same attributes and methods as the parent (items with images/state/actions/phase/tokens/masks, ids, q, norm,
    tokenizer_sha, batch, eval_ids), so comparison_pi05_v3.main() uses it unchanged."""

    def __init__(self, train_root=RELABEL / 'train', validation_root=RELABEL / 'validation_eval'):
        self.protocol = _protocol()
        self.norm = dict(np.load(C / 'norms.npz'))
        self.roots = {'train': Path(train_root), 'validation': Path(validation_root)}
        self.items = {}
        for split, root in self.roots.items():
            for e in self.protocol['split'][split]:
                assert e not in TEST
                self.items[e] = {k: np.load(root / e / (k + '.npy'), mmap_mode='r') for k in ['images', 'state', 'actions', 'phase']}
        self.ids = {s: [(e, i) for e in self.protocol['split'][s] for i in range(len(self.items[e]['state']) - 15)] for s in self.roots}
        self.q = pinned_q()
        tokpath = Path(os.environ['OPENPI_DATA_HOME']) / 'big_vision/paligemma_tokenizer.model'
        assert tokpath.exists(), 'tokenizer missing (E1 cached it; no download here)'
        self.tokenizer_sha = hashlib.sha256(tokpath.read_bytes()).hexdigest()
        tok = base.tokenizer.PaligemmaTokenizer(max_len=128)
        maxlen = 0
        for e, item in self.items.items():
            states = np.clip((item['state'] - self.q['state_center']) / self.q['state_scale'], -1, 1)
            tokens, masks = zip(*(tok.tokenize(base.PROMPT, s) for s in states))
            item['tokens'] = np.array(tokens, dtype=np.int32)
            item['masks'] = np.array(masks, dtype=bool)
            maxlen = max(maxlen, int(item['masks'].sum(1).max()))
        assert maxlen < 128, 'Prompt/state truncation'
        print('E6_DATA_READY', json.dumps({k: str(v) for k, v in self.roots.items()}), 'max_tokens', maxlen, flush=True)


def e6_block(args, data):
    manifest = RELABEL / 'MANIFEST.sha256'
    return {
        'experiment': 'E6 goal-corrected release labels (PLACEMENT_PRECISION_PLAN_20261019.md rank 2)',
        'wrapper': str(Path(__file__).resolve()), 'wrapper_sha256': sha256_file(Path(__file__).resolve()),
        'dataset': str(RELABEL), 'dataset_manifest_sha256': sha256_file(manifest),
        'relabel_summary_sha256': sha256_file(RELABEL / 'relabel_summary.json'),
        'train_root': str(data.roots['train']), 'validation_root': str(data.roots['validation']), 'val_labels': args.val_labels,
        'data_mode': args.data,
        'pinned_normalization': str(E1_NORM), 'pinned_normalization_sha256': E1_NORM_SHA256,
        'normalization': "E1's pi_normalization.npz (train-only q01/q99 of the ORIGINAL prepared data), not recomputed",
        'splits_loaded': sorted(data.roots), 'test_split_loaded': False,
        'reference_run': str(E1_RUN), 'recipe': 'E1 (comparison_pi05_v3.py arguments in E1_RECIPE)',
        'declaration': 'teacher labels from demo sim/block_poses + target_mapping (actions[:,8:15]) and the matching synthetic '
                       'state[:,8:15] shift; user-approved 2026-10-19; must be declared in the method description',
    }


def main(argv=None, data=None):
    """argv: wrapper arguments. data: optional prebuilt data object (CPU checks only)."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--name', required=True)
    ap.add_argument('--deadline-utc', required=True)
    ap.add_argument('--val-labels', choices=['relabeled', 'original'], default='relabeled')
    ap.add_argument('--runs-root', default=None, help='scratch root (smoke/check runs); must not be comparison/')
    ap.add_argument('--smoke-steps', type=int, default=None)
    ap.add_argument('--data', choices=['e6', 'e1ref'], default='e6',
                    help="e1ref (scratch runs only): original prepared data with E1's normalization, i.e. E1's own batches; "
                         "a preflight on it must reproduce E1's first-step loss")
    args = ap.parse_args(argv)
    assert args.data == 'e6' or args.runs_root, '--data e1ref only for scratch runs'
    recipe = list(E1_RECIPE)
    if args.smoke_steps is not None:
        assert args.runs_root, '--smoke-steps only for scratch runs (--runs-root)'
        recipe[recipe.index('--steps') + 1] = str(args.smoke_steps)
    if args.runs_root:
        root = Path(args.runs_root).resolve()
        assert root != C.resolve() and not str(root).startswith(str((C / 'runs').resolve())), 'scratch root must be outside comparison/'
        (root / 'runs').mkdir(parents=True, exist_ok=True)
        link = root / 'data_protocol.sha256'
        if not link.exists():
            link.symlink_to(C / 'data_protocol.sha256')
        v3.R = root   # run directory, compile cache and disk check under the scratch root; data roots are absolute
    if data is None and args.data == 'e1ref':
        data = RelabelData(train_root=ORIGINAL, validation_root=ORIGINAL)
    elif data is None:
        data = RelabelData(validation_root=RELABEL / 'validation_eval' if args.val_labels == 'relabeled' else ORIGINAL)
    v3.Data = lambda: data
    e1_config = json.loads((E1_RUN / 'config.json').read_text())
    original_write_json = v3.write_json

    def write_json(path, value):
        if Path(path).name == 'config.json':
            for k in E1_KEYS:
                if k == 'steps' and args.smoke_steps is not None:
                    continue
                assert value[k] == e1_config[k], f'recipe differs from E1 in {k}: {value[k]!r} != {e1_config[k]!r}'
            assert value['protocol_sha'] == e1_config['protocol_sha'] and value['tokenizer_sha256'] == e1_config['tokenizer_sha256']
            value = {**value, 'e6': e6_block(args, data)}
        original_write_json(path, value)

    v3.write_json = write_json
    sys.argv = ['comparison_pi05_v3.py', '--name', args.name, '--deadline-utc', args.deadline_utc] + recipe
    print('E6_TRAIN', json.dumps({'argv': sys.argv[1:], 'runs_root': str(v3.R), 'val_labels': args.val_labels}), flush=True)
    try:
        v3.main()
    finally:
        v3.write_json = original_write_json


if __name__ == '__main__':
    main()
