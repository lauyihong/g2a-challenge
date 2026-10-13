"""CPU-only delivered hash, protocol result, clipping and metric verification."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    args = ap.parse_args()
    output = dict(passed=True, models={}, scope='Offline evidence only; no simulator success rate')
    previous = None
    for kind in ['act', 'pi05']:
        folder = args.results / kind
        manifest = json.loads((folder / 'delivery_manifest.json').read_text())
        for item in manifest['files']:
            path = folder / item['path']
            assert path.stat().st_size == item['bytes'], path
            with path.open('rb') as f:
                assert hashlib.file_digest(f, 'sha256').hexdigest() == item['sha256'], path
        sys.path.insert(0, str(folder / 'code'))
        from comparison_metrics import metrics
        arrays = np.load(folder / 'predictions.npz')
        norm = dict(np.load(folder / 'norms.npz'))
        diagnostic = json.loads((folder / 'prompt_bounds_diagnostic.json').read_text())
        track = json.loads((folder / 'track.json').read_text())
        acceptance = json.loads((folder / 'acceptance.json').read_text())
        assert acceptance['passed'] and acceptance['protocol'] == 'tower-infer-v1'
        assert len(acceptance['invalid_requests']) == 25 and all(x['passed'] for x in acceptance['invalid_requests'])
        assert acceptance['wire_equals_direct_bounded_bitwise']
        bounded = np.clip(arrays['raw'][:, :, :16], np.array(track['action_lower'], dtype='<f4'), np.array(track['action_upper'], dtype='<f4'))
        np.testing.assert_array_equal(bounded, arrays['bounded'][:, :, :16])
        assert np.count_nonzero(bounded != arrays['raw'][:, :, :16]) == diagnostic['clipped_values']
        for array, label in [('raw', 'official_prompt_raw'), ('bounded', 'official_prompt_bounded'), ('old_prompt', 'old_prompt_raw')]:
            m = metrics(arrays[array], arrays['target'], arrays['state'], norm)
            for key, value in m.items():
                np.testing.assert_allclose(value, diagnostic[label][key], atol=1e-10, rtol=1e-6, err_msg=kind + ':' + key)
        if previous is not None:
            for key in ['episode', 'frame', 'target', 'state']:
                np.testing.assert_array_equal(arrays[key], previous[key])
        previous = dict(arrays)
        output['models'][kind] = dict(files_verified=len(manifest['files']), metrics_recomputed=30,
                                     invalid_requests=25, windows=len(arrays['target']), bounds_exact=True)
    output['same_comparison_windows_targets_states'] = True
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
