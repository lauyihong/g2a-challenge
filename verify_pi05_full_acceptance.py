"""CPU-only delivery verification; requires NumPy, no GPU or model loading."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def verify(root):
    read = lambda name: json.loads((root / name).read_text(encoding='utf-8'))
    manifest = read('delivery_manifest.json')
    for item in manifest['files']:
        path = root / item['path']
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        assert digest == item['sha256'] and path.stat().st_size == item['bytes'], path
    for name in ['checkpoint_hash_check.json', 'restore_check.json', 'reproduction_check.json', 'interface_check.json', 'complete.json']:
        assert read(name)['passed'] is True, name
    norm = dict(np.load(root / 'norms.npz'))
    active = norm['active']
    joint_ids = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14])
    joint_ids = joint_ids[active[joint_ids]]
    grip_ids = np.array([7, 15])[active[[7, 15]]]
    labels = ['reproduction112', 'dense_validation', 'dense_test', 'stress_clean',
              'stress_brightness_0.7', 'stress_brightness_1.3', 'stress_external_black', 'stress_joint_noise_0.01']
    checked = {}
    split = read('data_split.json')['split']
    assert not (set(split['train']) & set(split['validation']) or set(split['train']) & set(split['test']) or set(split['validation']) & set(split['test']))
    for label in labels:
        artifact = np.load(root / (label + '.npz'))
        pred, target = artifact['pred'], artifact['target']
        expected_n = 448 if label == 'dense_validation' else 512 if label == 'dense_test' else 112
        assert pred.shape == target.shape == (expected_n, 16, 18)
        assert np.isfinite(pred).all() and np.isfinite(target).all()
        assert set(artifact['episode']) == set(split['test' if label == 'dense_test' else 'validation'])
        error = pred - target
        computed = {'active_joint_rmse_rad': float(np.sqrt(np.mean(np.square(error[:, :, joint_ids])))),
            'gripper_mae': float(np.mean(np.abs(error[:, :, grip_ids]))),
            'normalized_active_mse': float(np.mean(np.square(error[:, :, active] / norm['action_std'][active])))}
        recorded = read(label + '.json')['aggregate']
        for key, value in computed.items():
            assert np.isclose(value, recorded[key], rtol=1e-5, atol=1e-9), (label, key)
        checked[label] = computed
    with np.load(root / 'reproduction112.npz') as a, np.load(root / 'stress_clean.npz') as b:
        assert all(np.array_equal(a[k], b[k]) for k in ['pred', 'target', 'state', 'episode', 'frame'])
    interface = read('interface_check.json')
    assert interface['localhost_roundtrip_latency']['n'] == 100
    assert interface['localhost_roundtrip_latency']['max_ms'] < 60000
    result = {'passed': True, 'files_verified': len(manifest['files']), 'prediction_sets_recomputed': len(checked),
        'offline_only': True, 'metrics': checked}
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    verify(parser.parse_args().results)
