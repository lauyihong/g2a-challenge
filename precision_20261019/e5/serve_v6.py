"""tower-infer-v1 server v6 (2026-10-19): serve_v4 behaviour plus a selectable inference mode (E5 of
PLACEMENT_PRECISION_PLAN_20261019.md; approved in AGENTS.md, 2026-10-19 supplementary approval item 2).

--inference-mode
  sample10  exactly serve_v4: one 10-step sample from the official sample seed (bit-identical outputs, see
            e5_equivalence.py);
  zero1     one Euler step from t=1 with zero noise (deterministic; metadata seed_mode='deterministic');
  steps1    one Euler step from t=1 with the seeded noise sample10 would draw;
  mean8     V3Candidate(samples=8, selection='mean'): element-wise mean of 8 sample10 draws.
The sampler definitions live in e5_sampling.py (shared with the offline gate).

Unchanged from serve_v4 (imported from deployment/task32_v4_20261016/serve_v4.py, not copied):
  - camera orientation fix (serve_v4.oriented / CamFixCandidate.raw), phase-event counters and the optional
    --done-hold N post-processing (pi05_v3_candidate.V3Candidate), passive per-connection obslog (serve_v4.Tap),
    request handling, seed stream and action bounding (frozen tower_current_adapter, unchanged on disk).
Changed:
  - V6Candidate.metadata(): seed_mode='deterministic' and a matching seed_mapping only for zero1; other modes keep
    the adapter's 'sample_seed' fields. The adapter file itself is not edited.
  - freeze(): the inference mode is an 'inference_setting:inference_mode' entry, and every module on the sampling
    path (serve_v6.py, e5_sampling.py, serve_v4.py, pi05_v3_candidate.py, pi05_v3_policy.py, pi05_v2_policy.py,
    openpi models/pi0.py) is hashed into the artifact identity. New plugin name; version carries mode and hold.
  - Manifests, logs and obslogs land in this directory's serve/ folder; the persistent XLA cache in jax-cache/.
Listens on 127.0.0.1 only. Reads only the official observation fields and this connection's own returned commands.
"""
import sys
sys.dont_write_bytecode = True   # never drop __pycache__ into deployment/ or other shared directories
import json
import time
import asyncio
import hashlib
import argparse
import itertools
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
V4 = B / 'deployment/task32_v4_20261016'
HERE = pathlib.Path(__file__).resolve().parent
for p in (str(V4), str(H), str(B), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import serve_v4                      # camfix, Tap, CamFixCandidate (V3Candidate subclass); main() is not run
import tower_current_adapter as A
from pi05_v3_policy import V3Predictor, R, jax
import e5_sampling as E

OUT = HERE / 'serve'
PLUGIN, VERSION = 'task32-pi05-v6-events-camfix-infmode', '1'
SAMPLING_PATH = [HERE / 'serve_v6.py', HERE / 'e5_sampling.py', V4 / 'serve_v4.py', B / 'pi05_v3_candidate.py',
                 B / 'pi05_v3_policy.py', B / 'pi05_v2_policy.py', R / 'vendor/openpi/src/openpi/models/pi0.py']


def plugin_version(mode, done_hold):
    return f'{VERSION}-{mode}' + (f'-hold{done_hold}' if done_hold else '')


class V6Candidate(serve_v4.CamFixCandidate):
    """serve_v4's candidate with the sampler chosen by the inference mode. raw()/infer()/bounded() are inherited
    unchanged (camfix -> V3Candidate.raw -> predictor.predict), so only predictor.sample differs between modes."""
    def __init__(self, track, manifest, predictor, jax, inference_mode, done_hold=None):
        spec = E.MODES[inference_mode]
        super().__init__(track, manifest, E.predictor_for(predictor, inference_mode), jax,
                         samples=spec['samples'], selection=spec['selection'], done_hold=done_hold)
        self.inference_mode = inference_mode

    def metadata(self):
        md = super().metadata()
        md['policy_metadata'] = dict(md['policy_metadata'], inference_mode=self.inference_mode)
        if E.MODES[self.inference_mode]['seed_mode'] == 'deterministic':
            md['seed_mode'] = 'deterministic'
            md['config_metadata'] = dict(md['config_metadata'], seed_mapping=E.ZERO1_SEED_MAPPING)
        return md


def freeze(run, predictor, policy_id, track_path, out, done_hold, mode):
    """serve_v4.freeze plus the inference mode and every sampling-path module. Refuses to start if a previously
    frozen identity under the same key changed."""
    files = sorted(p for p in predictor.checkpoint.rglob('*') if p.is_file())
    files += [predictor.run / 'pi_normalization.npz', predictor.run / 'config.json', R / 'norms.npz', R / 'data_protocol.json',
              R / 'openpi-cache/big_vision/paligemma_tokenizer.model', B / 'pi05_v3_phase.py']
    files += SAMPLING_PATH
    entries = [dict(path=str(f.relative_to(B)), bytes=f.stat().st_size, sha256=A.sha(f)) for f in files]
    if done_hold:
        entries.append(dict(path='inference_setting:done_hold_steps', bytes=0, sha256=hashlib.sha256(str(done_hold).encode()).hexdigest()))
    entries.append(dict(path='inference_setting:camera_transforms', bytes=0,
                        sha256=hashlib.sha256(json.dumps(serve_v4.CAMERA_TRANSFORMS, sort_keys=True).encode()).hexdigest()))
    entries.append(dict(path='inference_setting:inference_mode', bytes=0, sha256=E.mode_spec_digest(mode)))
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    sources = [B / 'pi05_v2_policy.py', B / 'pi05_v2_state.py', B / 'pi05_v3_policy.py', B / 'pi05_v3_candidate.py', B / 'comparison_pi05.py',
               H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', V4 / 'serve_v4.py', HERE / 'e5_sampling.py',
               pathlib.Path(__file__).resolve()]
    manifest = dict(kind='pi05', policy_id=policy_id, run=run, checkpoint_step=predictor.step, state_mode=predictor.state_mode,
                    phase_input=predictor.phase_input, phase_constants=predictor.config['phase_constants'], done_hold_steps=done_hold,
                    inference_mode=mode, inference_mode_spec=E.MODES[mode], seed_mode=E.MODES[mode]['seed_mode'],
                    artifact_identity=identity, artifacts=entries, sources={str(p): A.sha(p) for p in sources},
                    track_sha256=A.sha(track_path), plugin=PLUGIN, plugin_version=plugin_version(mode, done_hold),
                    camera_transforms=serve_v4.CAMERA_TRANSFORMS)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', choices=['best', 'final'], required=True)
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--done-hold', type=int, default=0, help='as serve_v4 (0 = off; 100 from the training demonstrations)')
    ap.add_argument('--inference-mode', choices=list(E.MODES), required=True)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    E.redirect_jax_cache(jax, HERE / 'jax-cache')
    track_path = H / 'task3-2_track_10hz.json'
    track = json.loads(track_path.read_text())
    import h5py   # the transforms must equal what the training episodes record (train split only, as serve_v4)
    split = json.loads((R / 'data_protocol.json').read_text())['split']
    for e in split['train'][:3]:
        assert e not in split['test']
        with h5py.File(B / 'data/data/task3-2_vertical_stacking_2' / f'{e}.hdf5', 'r') as f:
            recorded = json.loads(f.attrs['camera_transforms'])
        assert {f'{k}_camera': v for k, v in recorded.items()} == serve_v4.CAMERA_TRANSFORMS, (e, recorded)
    predictor = V3Predictor(args.run, args.checkpoint)
    assert predictor.phase_input == 'events' and predictor.state_mode == 'recorded'
    manifest = freeze(args.run, predictor, args.policy_id, track_path, OUT / f'{args.key}_manifest.json', args.done_hold, args.inference_mode)
    A.PLUGIN, A.VERSION = PLUGIN, plugin_version(args.inference_mode, args.done_hold)   # this process only
    shared = V6Candidate(track, manifest, predictor, jax, args.inference_mode, done_hold=args.done_hold or None)
    # Warm up exactly as serve_v4 (all-zero images, in-bound joints, two steps).
    probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=track['variants'][0]['id'],
                 instruction=track['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                 gripper_widths_m=np.full(2, .05, dtype='<f4'), images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
    warm = shared.connection()
    for i in range(2):
        actions, _ = warm.infer(dict(probe, step_index=16 * i, sim_time_s=1.6 * i), A.sample_seed(42, i))
        assert actions.shape == (16, 16) and np.isfinite(actions).all()
    (OUT / 'obslog').mkdir(exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    counter = itertools.count(1)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())

    async def tapped(ws):
        c = shared.connection()
        await A.handler_factory(c)(serve_v4.Tap(ws, f'{stamp}-{next(counter)}', log, c))
    from websockets.asyncio.server import serve
    async with serve(tapped, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], args.inference_mode, manifest['artifact_identity'][:23], flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
