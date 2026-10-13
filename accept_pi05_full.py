"""Finite, single-GPU offline acceptance of the existing full pi0.5 checkpoint."""
import argparse
import gc
import hashlib
import io
import json
import secrets
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from pi05_full_policy import FullPredictor, Policy, RUN, R, jax
from comparison_pi05 import Data
from comparison_metrics import metrics


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def arrays(data, ids):
    return (np.stack([data.items[e]['images'][i] for e, i in ids]),
            np.stack([data.items[e]['state'][i] for e, i in ids]))


def evaluate(predictor, data, ids, output, label, images=None, state=None):
    start = time.monotonic()
    pred = []
    for offset in range(0, len(ids), 8):
        rgb, st = arrays(data, ids[offset:offset + 8]) if images is None else (images[offset:offset + 8], state[offset:offset + 8])
        pred.append(predictor.predict(rgb, st, seed=100 + offset))
    pred = np.concatenate(pred)
    target = np.stack([data.items[e]['actions'][i:i + 16] for e, i in ids])
    original_state = np.stack([data.items[e]['state'][i] for e, i in ids])
    episode = np.array([e for e, i in ids])
    frames = np.array([i for e, i in ids])
    phases = np.array([str(data.items[e]['phase'][i]) for e, i in ids])
    result = {'windows': len(ids), 'aggregate': metrics(pred, target, original_state, data.norm),
        'per_episode': {e: metrics(pred[episode == e], target[episode == e], original_state[episode == e], data.norm) for e in np.unique(episode)},
        'by_start_phase': {p: {'windows': int((phases == p).sum()), **metrics(pred[phases == p], target[phases == p], original_state[phases == p], data.norm)} for p in np.unique(phases)},
        'joint_rmse_by_chunk_step_rad': np.sqrt(np.mean((pred[:, :, 8:15] - target[:, :, 8:15]) ** 2, axis=(0, 2))).tolist(),
        'target_sha256': hashlib.sha256(target.tobytes()).hexdigest(), 'seconds': time.monotonic() - start,
        'sampling': 'batch8; seed100+batch_offset; 10 flow steps; saved parameter precision'}
    np.savez_compressed(output / (label + '.npz'), pred=pred, target=target, state=original_state, episode=episode, frame=frames, phase=phases)
    write(output / (label + '.json'), result)
    print(label.upper(), json.dumps(result['aggregate']), flush=True)
    return result


def compare_old(output, data):
    rows = []
    candidates = ['act_s43', 'act_e2e_s43', 'dp_minmax_s42', 'pi05_lora_s42_extended', 'pi05_lora_s43_extended']
    for split in ['validation', 'test']:
        current = np.load(output / ('dense_' + split + '.npz'))
        current_m = metrics(current['pred'], current['target'], current['state'], data.norm)
        rows.append({'run': RUN, 'split': split, **current_m})
        for name in candidates:
            run = R / 'runs' / name
            source = run / (f'predictions_{split}_zero0.npz' if name.startswith('pi') else f'final_{split}_predictions.npz')
            old = np.load(source)
            for key in ['episode', 'frame']:
                assert np.array_equal(current[key], old[key]), (name, split, key)
            differences = {}
            for key in ['target', 'state']:
                differences[key] = float(np.max(np.abs(current[key] - old[key])))
                # Torch archives round-trip normalized targets/states through float32.
                np.testing.assert_allclose(current[key], old[key], rtol=0, atol=2e-7)
            old_m = metrics(old['pred'], current['target'], current['state'], data.norm)
            row = {'run': name, 'split': split, **old_m, 'prediction_file': str(source), 'prediction_sha256': sha(source)}
            row['archived_target_state_max_abs_difference'] = differences
            row['full_joint_rmse_improvement_percent'] = 100 * (1 - current_m['active_joint_rmse_rad'] / old_m['active_joint_rmse_rad'])
            ep = current['episode']
            deltas = []
            for e in np.unique(ep):
                mask = ep == e
                a = metrics(current['pred'][mask], current['target'][mask], current['state'][mask], data.norm)['active_joint_rmse_rad']
                b = metrics(old['pred'][mask], current['target'][mask], current['state'][mask], data.norm)['active_joint_rmse_rad']
                deltas.append(a - b)
            draws = np.random.default_rng(20261012).choice(deltas, size=(10000, len(deltas)), replace=True).mean(1)
            row['paired_episode_rmse_difference_full_minus_other'] = {'mean_rad': float(np.mean(deltas)),
                'bootstrap_95ci_rad': np.quantile(draws, [.025, .975]).tolist(),
                'full_better_episodes': int((np.array(deltas) < 0).sum()), 'episodes': len(deltas),
                'scope': 'Within these episodes; not training-seed uncertainty or closed-loop success'}
            rows.append(row)
    result = {'rows': rows, 'window_identity_passed': True,
        'canonical_targets': 'All predictions rescored against original prepared raw targets/state. Old Torch archives differ by float32 normalization roundtrip <=2e-7 absolute; episode/frame IDs exactly equal.',
        'test_label': 'Previously exposed 8 episodes; regression only; no checkpoint or hyperparameter selection',
        'limits': 'Full FT one training seed; different LR/schedule; reused validation for checkpoint selection; not equal compute or one-variable comparison.'}
    write(output / 'comparison.json', result)
    return result


def interface_check(predictor, data, output):
    import h5py
    from PIL import Image
    from websockets.sync.client import connect
    from websockets.exceptions import InvalidStatus, ConnectionClosed
    sys.path.insert(0, str(R / 'interface'))
    from serve_policy import make_server, packb, unpackb
    policy = Policy(predictor)
    episode = data.protocol['split']['validation'][0]
    cached_frames = [0, len(data.items[episode]['state']) // 2, len(data.items[episode]['state']) - 16]
    raw_indices = np.load(R / 'prepared' / episode / 'source_indices.npy')[cached_frames]
    source = next((R.parent / 'data').rglob(episode + '.hdf5'))
    observations = []
    with h5py.File(source) as f:
        for frame, index in zip(cached_frames, raw_indices):
            rgb = {}
            for cam in f['observations/images']:
                blob = f['observations/images/' + cam][index]
                rgb[cam] = np.array(Image.open(io.BytesIO(blob.tobytes() if isinstance(blob, np.ndarray) else bytes(blob))).convert('RGB'))
            obs = {'images': rgb, 'state': np.concatenate([f['observations/qpos'][index], f['observations/lifter/position_mm'][index]]).astype(np.float32),
                'prompt': str(f.attrs['instruction'])}
            images, state, prompts = policy.prepare(obs)
            assert np.array_equal(images[0], data.items[episode]['images'][frame])
            assert np.array_equal(state[0], data.items[episode]['state'][frame])
            observations.append(obs)
    # Offline expected outputs use cached data, not the raw-image adapter.
    expected = [predictor.predict(*arrays(data, [(episode, frame)]), seed=100 + i)[0] for i, frame in enumerate(cached_frames)]
    changed_observation_same_seed = predictor.predict(*arrays(data, [(episode, cached_frames[1])]), seed=100)[0]
    assert not np.allclose(expected[0], changed_observation_same_seed), 'Observation sensitivity must not be confounded by different RNG seeds'
    same_seed_change = float(np.sqrt(np.mean((expected[0][:, 8:15] - changed_observation_same_seed[:, 8:15]) ** 2)))
    static = ~data.norm['active']
    assert all(np.array_equal(x[:, static], np.broadcast_to(data.norm['action_mean'][static], (16, static.sum()))) for x in expected)
    invalid = [dict(observations[0], state=np.zeros(17)), dict(observations[0], state=np.full(18, np.nan)),
               dict(observations[0], images={}), dict(observations[0], prompt='')]
    for obs in invalid:
        session = {}
        try:
            policy.infer(obs, session)
        except (ValueError, KeyError):
            assert session == {}
        else:
            raise AssertionError('Invalid input was accepted')
    changed_state = observations[1]['state'][None].copy()
    changed_state[:, 8] += .05
    rgb, state = arrays(data, [(episode, cached_frames[1])])
    before = predictor.observation(rgb, state)
    after = predictor.observation(rgb, changed_state)
    assert not np.array_equal(before.tokenized_prompt, after.tokenized_prompt), 'State tokens must update'
    core = []
    for i in range(35):
        start = time.perf_counter()
        predictor.predict(rgb, state, seed=100 + i)
        if i >= 5:
            core.append((time.perf_counter() - start) * 1000)
    key = secrets.token_urlsafe(32)
    latencies, memories, parity_errors = [], [], []
    with make_server(policy, '127.0.0.1', 0, api_key=key,
        metadata={'checkpoint_step': predictor.best['step'], 'scope': 'offline acceptance'}) as server:
        port = server.socket.getsockname()[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'ws://127.0.0.1:{port}'
        assert urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=10).status == 200
        try:
            for headers in [{}, {'Authorization': 'Api-Key deliberately-wrong'}]:
                try:
                    with connect(url, additional_headers=headers, open_timeout=10):
                        raise AssertionError('Unauthorized request accepted')
                except InvalidStatus as exc:
                    assert exc.response.status_code == 401
            headers = {'Authorization': 'Api-Key ' + key}

            def open_client():
                client = connect(url, additional_headers=headers, max_size=64000000, compression=None)
                meta = unpackb(client.recv(timeout=60))
                assert meta['action_dim'] == 18 and meta['action_horizon'] == 16 and meta['checkpoint_step'] == 1750
                return client

            def request(client, obs):
                start = time.perf_counter()
                client.send(packb(obs))
                message = client.recv(timeout=60)
                assert isinstance(message, bytes), message
                actions = unpackb(message)['actions']
                elapsed = (time.perf_counter() - start) * 1000
                assert actions.shape == (16, 18) and actions.dtype == np.float32 and np.isfinite(actions).all()
                assert elapsed < 60000
                return actions, elapsed

            # Two simultaneous connections, deliberately interleaved requests.
            with open_client() as a, open_client() as b:
                for i, obs in enumerate(observations):
                    for client in [a, b]:
                        actions, _ = request(client, obs)
                        diff = float(np.max(np.abs(actions - expected[i])))
                        parity_errors.append(diff)
                        np.testing.assert_allclose(actions, expected[i], rtol=1e-5, atol=1e-6)
            # Reconnection must start at the episode seed again, regardless of prior clients.
            with open_client() as client:
                actions, _ = request(client, observations[0])
                np.testing.assert_allclose(actions, expected[0], rtol=1e-5, atol=1e-6)
                for i in range(105):
                    _, elapsed = request(client, observations[i % 3])
                    if i >= 5:
                        latencies.append(elapsed)
                    if i in [4, 24, 49, 74, 104]:
                        gc.collect()
                        stats = jax.devices()[0].memory_stats()
                        memories.append({'request': i + 1, 'bytes_in_use': stats.get('bytes_in_use'), 'peak_bytes_in_use': stats.get('peak_bytes_in_use')})
            with open_client() as client:
                client.send(packb(invalid[0]))
                message = client.recv(timeout=60)
                assert isinstance(message, str) and '18-D state' in message
                try:
                    client.recv(timeout=10)
                except ConnectionClosed:
                    pass
                else:
                    raise AssertionError('Invalid request did not close connection')
        finally:
            server.shutdown()
            thread.join(timeout=10)
    growth = memories[-1]['bytes_in_use'] - memories[0]['bytes_in_use']
    assert growth <= 256 * 1024 ** 2, f'Unexpected live GPU memory growth: {growth}'
    timing = lambda a: {'n': len(a), 'p50_ms': float(np.median(a)), 'p95_ms': float(np.percentile(a, 95)), 'max_ms': float(max(a))}
    report = {'passed': True, 'scope': 'Server-local authenticated WebSocket round trips, no simulator or official submission',
        'native_input': '4 RGB 640x480 cameras; documented 3 resized to224x224; 18-D state and instruction',
        'raw_to_cached_pixel_and_state_identity': True, 'offline_wire_max_abs_difference': max(parity_errors),
        'metadata_and_shape': True, 'unauthorized_401': True, 'healthz': True, 'invalid_input_rejected': True,
        'invalid_wire_request_error_and_close': True, 'state_tokens_recomputed': True,
        'changed_observation_same_seed_joint_prediction_rms_rad': same_seed_change,
        'two_interleaved_sessions_independent': True, 'reconnection_resets_rng': True,
        'rng_policy': '100+per-connection request index; new connection starts again at100; no previous actions reused',
        'action_shape': [16, 18], 'action_order': 'left7, leftgrip, back7, backgrip, left/backlifters_mm; absolute',
        'static_action_override_verified': True, 'action_clipping': 'none',
        'core_latency': {**timing(core), 'scope': 'cached224 RGB, retokenization, full inference and denormalization; no resize/wire'},
        'localhost_roundtrip_latency': {**timing(latencies), 'scope': 'pack, loopback websocket, nativeRGB resize, tokenization, model, unpack; excludes disk/JPEG decoding and WAN'},
        'gpu_memory_samples': memories, 'gpu_live_memory_growth_bytes': growth,
        'episode': episode, 'cached_frames': cached_frames, 'raw_indices': raw_indices.tolist()}
    write(output / 'interface_check.json', report)
    print('INTERFACE_PASSED', json.dumps(report), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--resume-after-dense', action='store_true', help='Reuse already-passed restore/reproduction and saved dense predictions after a reporting-only failure')
    args = ap.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=args.resume_after_dense)
    start = time.monotonic()
    plan = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'run': RUN, 'checkpoint_step': 1750,
        'sequence': ['checkpoint_hashes', 'strict_restore', 'reproduce112', 'dense448', 'regression512', 'stress112x5', 'localhost_interface'],
        'metric_reproduction_tolerance': {'rtol': 1e-4, 'atol': 1e-8},
        'no_training': True, 'no_official_submission': True, 'gpu_limit': 1}
    if args.resume_after_dense:
        for name in ['checkpoint_hash_check.json', 'restore_check.json', 'reproduction_check.json']:
            assert json.loads((output / name).read_text())['passed']
        assert all((output / (label + '.npz')).exists() for label in ['dense_validation', 'dense_test'])
        assert not (output / 'complete.json').exists()
        write(output / 'continuation.json', {'started_at_utc': plan['started_at_utc'],
            'reason': 'Old Torch targets/state underwent float32 normalization roundtrip. IDs exactly equal; measured max difference 1.1920928955078125e-7. Allow <=2e-7; rescore every model against canonical raw targets.',
            'reused': ['checkpoint_hash_check', 'reproduction112', 'dense_validation', 'dense_test'], 'no_new_training': True})
        plan = json.loads((output / 'plan.json').read_text())
    else:
        write(output / 'plan.json', plan)
    run = R / 'runs' / RUN
    if not args.resume_after_dense:
        old_audit = json.loads((run / 'completion_audit.json').read_text())
        checkpoint = run / 'checkpoints/1750'
        checked = []
        for item in old_audit['checkpoint_files']:
            path = checkpoint / item['path']
            assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256'], str(path)
            checked.append(item)
        write(output / 'checkpoint_hash_check.json', {'passed': True, 'files': len(checked), 'bytes': sum(x['bytes'] for x in checked), 'manifest': checked})
        print('CHECKPOINT_HASHES_PASSED', len(checked), flush=True)
    predictor = FullPredictor()
    write(output / 'restore_check.json', predictor.restore_report)
    data = Data()
    assert all(np.array_equal(data.q[k], predictor.q[k]) for k in data.q), 'Train-only normalization mismatch'
    ids = data.eval_ids('validation')
    rgb, st = arrays(data, ids[:8])
    original_observation, _ = data.batch(ids[:8])
    inference_observation = predictor.observation(rgb, st)
    for a, b in zip(jax.tree.leaves(original_observation), jax.tree.leaves(inference_observation)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    reproduced = json.loads((output / 'reproduction112.json').read_text()) if args.resume_after_dense else evaluate(predictor, data, ids, output, 'reproduction112')
    differences = {}
    for k, value in reproduced['aggregate'].items():
        expected = predictor.best[k]
        differences[k] = {'expected': expected, 'actual': value, 'absolute_difference': abs(value - expected)}
        assert np.isclose(value, expected, rtol=1e-4, atol=1e-8), (k, value, expected)
    write(output / 'reproduction_check.json', {'passed': True, 'observation_pipeline_equal': True, 'normalization_equal': True,
        'rtol': 1e-4, 'atol': 1e-8, 'metrics': differences})
    print('REPRODUCTION_PASSED', flush=True)
    if not args.resume_after_dense:
        evaluate(predictor, data, data.eval_ids('validation', 64), output, 'dense_validation')
        evaluate(predictor, data, data.eval_ids('test', 64), output, 'dense_test')
    compare_old(output, data)
    from overnight_robustness import Inputs, CONDITIONS
    inputs = Inputs()
    assert ids == inputs.ids
    robust = {'conditions': {}, 'comparison': {}, 'noise_seed': 20261012, 'scope': 'Fixed validation input sensitivity, not success rate'}
    for condition in CONDITIONS:
        images, state = inputs.perturb(condition)
        result = evaluate(predictor, data, ids, output, 'stress_' + condition, images, state)
        result['input_image_sha256'] = hashlib.sha256(images.tobytes()).hexdigest()
        result['input_state_sha256'] = hashlib.sha256(state.tobytes()).hexdigest()
        robust['conditions'][condition] = result
        for name in ['act_s43', 'act_e2e_s43', 'dp_minmax_s42', 'pi05_lora_s43_extended']:
            baseline = json.loads((R / 'overnight/robustness' / name / 'result.json').read_text())
            assert baseline['target_sha256'] == result['target_sha256']
            old = baseline['conditions'][condition]
            for key in ['input_image_sha256', 'input_state_sha256']:
                assert old[key] == result[key], (condition, name, key)
            robust['comparison'].setdefault(name, {})[condition] = old['aggregate']
        write(output / 'robustness.json', robust)
    interface_check(predictor, data, output)
    np.savez(output / 'pi_normalization.npz', **predictor.q)
    np.savez(output / 'norms.npz', **data.norm)
    write(output / 'training_config.json', predictor.config)
    write(output / 'data_split.json', {'revision': data.protocol['revision'], 'split': data.protocol['split'], 'protocol_sha': predictor.config['protocol_sha']})
    source_names = ['pi05_full_policy.py', 'accept_pi05_full.py', 'comparison_pi05.py', 'comparison_pi05_full.py', 'comparison_metrics.py', 'overnight_robustness.py']
    source_hashes = {name: sha(Path(__file__).with_name(name)) for name in source_names}
    source_hashes['interface/serve_policy.py'] = sha(R / 'interface/serve_policy.py')
    write(output / 'source_hashes.json', source_hashes)
    complete = {'passed': True, 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'seconds': time.monotonic() - start, 'gates': plan['sequence'], 'checkpoint': str(predictor.checkpoint),
        'invocation_seconds_only': True,
        'scope': 'Reproducible offline candidate and localhost interface; no closed-loop success claim',
        'jax': jax.__version__, 'devices': [str(d) for d in jax.devices()], 'memory': jax.devices()[0].memory_stats()}
    write(output / 'complete.json', complete)
    print('ALL_ACCEPTANCE_GATES_PASSED', json.dumps(complete), flush=True)


if __name__ == '__main__':
    main()
