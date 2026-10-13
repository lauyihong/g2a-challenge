"""Task3-2 adapter for the downloaded tower-infer-v1 contract. Localhost only."""
import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C = Path('/nvme4/tower-challenge-training/comparison')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / 'official'))
from tower_protocol import MAX_BYTES, PolicyError, action_spec, observation_spec, pack, sample_seed, unpack

PROTOCOL = 'tower-infer-v1'
PLUGIN = 'task32-offline-candidates'
VERSION = '1'
CAMERAS = ['left_back_camera', 'left_wrist_camera', 'back_wrist_camera']
IDENTITY = ('protocol', 'session_id', 'trial_id', 'request_id', 'policy_id')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def freeze(kind, track, out):
    """Hash actual inference artifacts, and separately record adapter/track identities."""
    if kind == 'pi05':
        run = C / 'runs/pi05_full_s42_20261012'
        ckpt = run / 'checkpoints/1750'
        old = json.loads((C / 'full_ft_acceptance/20261012T165517_024248201/checkpoint_hash_check.json').read_text())
        files = [ckpt / r['path'] for r in old['manifest'] if r['path'].startswith('params/')]
        expected = {str(ckpt / r['path']): r['sha256'] for r in old['manifest']}
        files += [run / 'pi_normalization.npz', run / 'config.json', C / 'norms.npz',
                  C / 'openpi-cache/big_vision/paligemma_tokenizer.model', C / 'data_protocol.json']
    else:
        files = [C / 'overnight/report/act_frozen_candidate.pt',
                 C / 'torch-cache/hub/checkpoints/resnet18-f37072fd.pth', C / 'data_protocol.json']
        expected = {str(files[0]): '9573ab6d506d21ef81e48bf8e5d27245d95b5c57f194dee427d87a965fce51d5'}
    entries = []
    for f in sorted(files):
        digest = sha(f)
        if str(f) in expected:
            assert digest == expected[str(f)], f'Frozen candidate changed: {f}'
        entries.append(dict(path=str(f.relative_to(C)), bytes=f.stat().st_size, sha256=digest))
    # An explicit, reproducible identity of the multi-file inference artifact (includes preprocessing assets).
    canonical = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
    identity = 'sha256:' + hashlib.sha256(canonical).hexdigest()
    sources = [HERE / 'tower_current_adapter.py', HERE / 'check_tower_current.py', HERE / 'official/tower_protocol.py',
               HERE / 'verify_offline_checks.py', HERE / 'run_offline_checks.sh', ROOT / 'comparison_metrics.py']
    sources += [ROOT / f for f in (['pi05_full_policy.py', 'comparison_pi05.py'] if kind == 'pi05'
                                else ['comparison_policy.py', 'comparison_run.py', 'comparison_models.py'])]
    manifest = dict(kind=kind, policy_id=f'task32-{kind}-s{42 if kind == "pi05" else 43}-v1',
                    artifact_identity=identity, identity_algorithm='sha256(canonical JSON sorted file manifest; UTF8; sort_keys=True; separators comma/colon)',
                    artifacts=entries, sources={str(p): sha(p) for p in sources}, track_sha256=sha(track),
                    plugin=PLUGIN, plugin_version=VERSION, checkpoint_step=1750 if kind == 'pi05' else None)
    write(out, manifest)
    return manifest


class Candidate:
    def __init__(self, kind, track, manifest):
        self.kind, self.track, self.manifest = kind, track, manifest
        assert track['id'] == 'tower-sim-task3-2' and track['action_dt_s'] == .1
        assert track['max_chunk_actions'] >= 16
        self.lo, self.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        if kind == 'pi05':
            from pi05_full_policy import FullPredictor, jax
            self.predictor, self.jax = FullPredictor(), jax
            self.norm = self.predictor.norm
        else:
            from comparison_policy import Policy
            self.predictor = Policy(C / 'overnight/report/act_frozen_candidate.pt')
            assert self.predictor.method == 'act'
            self.norm = self.predictor.norm

    def prepare(self, obs):
        if not isinstance(obs, dict) or obs.get('schema') != self.track['observation_schema']:
            raise ValueError('invalid_observation_schema')
        if obs.get('task_variant') not in {v['id'] for v in self.track['variants']}:
            raise ValueError('invalid_task_variant')
        if not isinstance(obs.get('instruction'), str) or not obs['instruction'].strip():
            raise ValueError('invalid_instruction')
        step, sim = obs.get('step_index'), obs.get('sim_time_s')
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError('invalid_step_index')
        if isinstance(sim, bool) or not isinstance(sim, (int, float)) or not np.isfinite(sim) or sim < 0:
            raise ValueError('invalid_sim_time')
        for name, shape in [('joint_positions', (2, 7)), ('gripper_widths_m', (2,))]:
            a = obs.get(name)
            if not isinstance(a, np.ndarray) or a.dtype != np.dtype('<f4') or a.shape != shape or not np.isfinite(a).all():
                raise ValueError('invalid_' + name)
        images = obs.get('images')
        if not isinstance(images, dict):
            raise ValueError('invalid_images')
        for camera, hw in self.track['cameras'].items():
            a = images.get(camera)
            if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != (*hw, 3):
                raise ValueError('invalid_camera_' + camera)
        q, g = obs['joint_positions'], obs['gripper_widths_m']
        # All 32,378 prepared states in 55 episodes have both lifter positions exactly zero.
        state = np.concatenate([q[0], g[:1], q[1], g[1:], np.zeros(2, dtype='<f4')]).astype('<f4')
        return state

    def raw(self, obs, seed):
        state = self.prepare(obs)
        if self.kind == 'act':
            return self.predictor.infer(dict(state=state, images=obs['images'], prompt=obs['instruction']), {})['actions']
        p, j = self.predictor, self.jax
        rgb = np.stack([np.asarray(Image.fromarray(obs['images'][c]).resize((224, 224), Image.Resampling.BILINEAR)) for c in CAMERAS])[None]
        observation = p.observation(rgb, state[None], [obs['instruction']])
        # Consume all 64 bits. Do not truncate the official stream to a 32-bit seed.
        key = j.random.fold_in(j.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)
        sampled = np.asarray(p.sample(p.params, key, j.device_put(observation)))[:, :, :18]
        out = sampled * p.q['action_scale'] + p.q['action_center']
        out[:, :, ~p.norm['active']] = p.norm['action_mean'][~p.norm['active']]
        return out[0].astype('<f4')

    def bounded(self, raw):
        if raw.shape != (16, 18) or not np.isfinite(raw).all():
            raise ValueError('invalid_model_output')
        a = raw[:, :16]
        result = np.clip(a, self.lo, self.hi).astype('<f4')
        delta = np.abs(a - result)
        return result, dict(clipped_values=int(np.count_nonzero(delta)),
                            max_clip_abs=float(delta.max()), clipping='published_action_bounds_only')

    def infer(self, obs, seed):
        return self.bounded(self.raw(obs, seed))

    def metadata(self):
        return dict(protocol=PROTOCOL, type='metadata', ready=True,
                    policy_id=self.manifest['policy_id'], artifact_identity=self.manifest['artifact_identity'],
                    plugin=PLUGIN, plugin_version=VERSION, plugin_api_version=1,
                    seed_scheme='tower-seed-stream-v1', seed_mode='sample_seed' if self.kind == 'pi05' else 'deterministic',
                    supports_seed_reset=True, observation_spec=observation_spec(self.track), action_spec=action_spec(self.track),
                    policy_metadata=dict(method=self.kind, horizon=16, lifter_state_fill=[0., 0.]),
                    config_metadata=dict(track_sha256=self.manifest['track_sha256'],
                        seed_mapping='jax fold_in(key(low32), high32)' if self.kind == 'pi05' else 'deterministic ACT z=0',
                        clipping='published_action_bounds_only', camera_order=CAMERAS))


def handler_factory(candidate):
    lock = asyncio.Lock()  # One immutable model; serialize access, never share episode state.

    async def handle(ws):
        await ws.send(pack(candidate.metadata()))
        seen, trials = set(), set()
        session = trial = seed = None
        index = 0
        async for raw in ws:
            r = {}
            try:
                r = unpack(raw)
                if r.get('protocol') != PROTOCOL or r.get('policy_id') != candidate.manifest['policy_id']:
                    raise ValueError('identity_mismatch')
                if any(not isinstance(r.get(k), str) or not r[k] or len(r[k]) > 256 for k in IDENTITY):
                    raise ValueError('invalid_identity')
                base = {k: r[k] for k in IDENTITY}
                if r['request_id'] in seen:
                    raise ValueError('duplicate_request')
                seen.add(r['request_id'])
                if session is not None and r['session_id'] != session:
                    raise ValueError('session_mismatch')
                if r.get('type') == 'reset':
                    if r['trial_id'] in trials:
                        raise ValueError('repeated_trial')
                    seed = r.get('seed')
                    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                        raise ValueError('invalid_seed')
                    session, trial, index = r['session_id'], r['trial_id'], 0
                    trials.add(trial)
                    await ws.send(pack(dict(**base, type='reset_ack', base_seed=seed,
                                           seed_scheme='tower-seed-stream-v1', next_sample_index=0)))
                elif r.get('type') == 'infer':
                    if trial is None or trial != r['trial_id']:
                        raise ValueError('reset_required')
                    ss = sample_seed(seed, index)
                    async with lock:
                        start = time.perf_counter()
                        actions, am = await asyncio.to_thread(candidate.infer, r['observation'], ss)
                        ms = (time.perf_counter() - start) * 1000
                    await ws.send(pack(dict(**base, type='infer_result', plugin=PLUGIN, plugin_version=VERSION,
                                           base_seed=seed, sample_index=index, sample_seed=ss, seed_scheme='tower-seed-stream-v1',
                                           actions=actions, dt_s=candidate.track['action_dt_s'], action_metadata=am,
                                           server_timing=dict(infer_ms=ms))))
                    index += 1
                else:
                    raise ValueError('unsupported_request')
            except (PolicyError, ValueError, KeyError, TypeError, OverflowError) as exc:
                await ws.send(pack(dict(protocol=PROTOCOL, type='error', request_id=r.get('request_id'),
                                        error=dict(code=str(exc), message='Protocol request rejected'))))
                await ws.close(code=1008)
                return
    return handle


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kind', required=True, choices=['pi05', 'act'])
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--track', type=Path, default=HERE / 'task3-2_track_10hz.json')
    ap.add_argument('--port', type=int, default=9012)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    assert manifest['kind'] == args.kind and manifest['track_sha256'] == sha(args.track)
    for item in manifest['artifacts']:
        assert sha(C / item['path']) == item['sha256'], item['path']
    for path, digest in manifest['sources'].items():
        assert sha(path) == digest, path
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', manifest['policy_id'])
    from check_tower_current import fixtures
    track = json.loads(args.track.read_text())
    obs, _, _, _ = fixtures(track, per_episode=1)
    candidate = Candidate(args.kind, track, manifest)
    candidate.infer(obs[0], sample_seed(42, 0))  # Warm before accepting connections.
    from websockets.asyncio.server import serve
    async with serve(handler_factory(candidate), '127.0.0.1', args.port,
                     compression=None, max_size=MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
