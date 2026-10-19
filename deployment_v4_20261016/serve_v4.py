"""tower-infer-v1 server for one round-3 pi0.5 checkpoint with the gripper-event phase input (Task3-2, 10 Hz),
with the dataset's camera orientation applied to the delivered images (v4, 2026-10-16).

Camera orientation: every Task3-2 training HDF5 (schema jenga_nero_hdf5_v8_camera_orientation, image_source
isaac_rgb_role_oriented) stores its JPEGs after the per-camera transform in its root attribute camera_transforms
(left_back: rotate_180, right_front: rotate_180, wrists: identity). The official evaluation delivers the Isaac images
without that transform (verified 2026-10-16 on the official recorded videos, whose bytes the docs state equal the model
inputs: the left_back tile matches the training images only after a 180-degree rotation, the wrist tiles as delivered;
the docs promise dataset orientation only for Task4/5 and ask for any needed transform inside the model adapter).
CamFixCandidate applies exactly those transforms to the delivered arrays before the frozen image path; everything else
is serve_v3.py unchanged. The transforms and this file enter the artifact identity; the plugin name changes.

For manual official evaluation. Listens on localhost only; reachable from outside solely through the existing
path-protected gateway, after the user adds a route (enable_public_route_v4.py).
- Request handling, seed stream, image path and action bounding are the frozen adapter's code
  (tower_current_adapter.Candidate / handler_factory), unchanged on disk; this process reports its own plugin
  name and version, because its input processing differs from the frozen candidates'.
- Per connection: pi05_v3_phase.EpisodeHistory, built only from the commands this connection returned and that
  ran (by step_index), cleared on every reset. The two counters (steps since the last gripper event, releases)
  are appended to the state tokens exactly as in training. No sample selection.
- Optional --done-hold N (explicit, versioned post-processing): after two block releases counted from this
  connection's own executed commands and N executed steps without another gripper event, return the last executed
  command held. N comes from the training demonstrations only. It enters the artifact identity and plugin version.
- The artifact identity is a sha256 over the parameters, normalization, config, tokenizer and the counter code;
  it is written once and verified on every start.
- A passive per-connection log keeps the low-dimensional observation fields, the returned actions and the
  counters fed to the model (no images). It never feeds back into the policy.
"""
import sys
import json
import time
import asyncio
import hashlib
import argparse
import itertools
import pathlib
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
sys.path.insert(0, str(B))
sys.path.insert(0, str(H))
import numpy as np
import tower_current_adapter as A
from pi05_v3_policy import V3Predictor, R, jax
from pi05_v3_candidate import V3Candidate

HERE = pathlib.Path(__file__).resolve().parent
PLUGIN, VERSION = 'task32-pi05-v4-events-camfix', '1'
# From the training HDF5 root attribute camera_transforms (identical in every Task3-2 episode; checked at start).
CAMERA_TRANSFORMS = {'left_back_camera': 'rotate_180', 'right_front_camera': 'rotate_180',
                     'left_wrist_camera': 'identity', 'back_wrist_camera': 'identity'}


def oriented(images):
    """Delivered official arrays -> training orientation. rotate_180 keeps [H, W, 3]; identity returns the array as is."""
    out = dict(images)
    for cam, t in CAMERA_TRANSFORMS.items():
        assert t in ('identity', 'rotate_180'), t
        if t == 'rotate_180' and cam in out:
            out[cam] = np.ascontiguousarray(np.asarray(out[cam])[::-1, ::-1])
    return out


class CamFixCandidate(V3Candidate):
    def raw(self, obs, seed):
        return super().raw(dict(obs, images=oriented(obs['images'])), seed)


def freeze(run, predictor, policy_id, track_path, out, done_hold=0):
    """Hash every file that defines the inference; refuse to start if a previously frozen identity changed."""
    files = sorted(p for p in predictor.checkpoint.rglob('*') if p.is_file())
    files += [predictor.run / 'pi_normalization.npz', predictor.run / 'config.json', R / 'norms.npz', R / 'data_protocol.json',
              R / 'openpi-cache/big_vision/paligemma_tokenizer.model', B / 'pi05_v3_phase.py']
    if done_hold:  # the post-processing code and its setting are part of the policy, so part of its identity
        files.append(B / 'pi05_v3_candidate.py')
    files.append(pathlib.Path(__file__).resolve())  # defines the camera orientation applied to the inputs
    entries = [dict(path=str(f.relative_to(B)), bytes=f.stat().st_size, sha256=A.sha(f)) for f in files]
    if done_hold:
        entries.append(dict(path='inference_setting:done_hold_steps', bytes=0, sha256=hashlib.sha256(str(done_hold).encode()).hexdigest()))
    entries.append(dict(path='inference_setting:camera_transforms', bytes=0,
                        sha256=hashlib.sha256(json.dumps(CAMERA_TRANSFORMS, sort_keys=True).encode()).hexdigest()))
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    sources = [B / 'pi05_v2_policy.py', B / 'pi05_v2_state.py', B / 'pi05_v3_policy.py', B / 'pi05_v3_candidate.py', B / 'comparison_pi05.py',
               H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', pathlib.Path(__file__).resolve()]
    manifest = dict(kind='pi05', policy_id=policy_id, run=run, checkpoint_step=predictor.step, state_mode=predictor.state_mode,
                    phase_input=predictor.phase_input, phase_constants=predictor.config['phase_constants'], done_hold_steps=done_hold,
                    artifact_identity=identity, artifacts=entries, sources={str(p): A.sha(p) for p in sources},
                    track_sha256=A.sha(track_path), plugin=PLUGIN, plugin_version=VERSION if not done_hold else f'{VERSION}-hold{done_hold}',
                    camera_transforms=CAMERA_TRANSFORMS)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


class Tap:
    """Wraps one websocket for the frozen handler: tells the connection's candidate about resets and records what
    passes through. Logging failures are ignored."""
    def __init__(self, ws, conn, log, candidate):
        self.ws, self.conn, self.log, self.candidate = ws, conn, log, candidate

    def note(self, **row):
        try:
            self.log.write(json.dumps(dict(t=round(time.time(), 3), conn=self.conn, **row)) + '\n')
            self.log.flush()
        except Exception:
            pass

    async def send(self, data):
        try:
            r = A.unpack(data)
            if r.get('type') == 'infer_result':
                self.note(type='result', sample_index=r['sample_index'], infer_ms=r['server_timing']['infer_ms'],
                          phase_features=self.candidate.last_features, actions=np.round(r['actions'], 6).tolist())
            elif r.get('type') == 'error':
                self.note(type='error', code=r['error']['code'])
        except Exception:
            pass
        await self.ws.send(data)

    async def close(self, *args, **kwargs):
        await self.ws.close(*args, **kwargs)

    def __aiter__(self):
        return self.messages()

    async def messages(self):
        async for raw in self.ws:
            try:
                r = A.unpack(raw)
                if r.get('type') == 'reset':
                    self.candidate.on_reset(r.get('trial_id'))
                    self.note(type='reset', seed=r.get('seed'), trial_id=r.get('trial_id'), session_id=r.get('session_id'))
                elif r.get('type') == 'infer':
                    o = r['observation']
                    self.note(type='infer', step_index=o['step_index'], sim_time_s=o['sim_time_s'], task_variant=o['task_variant'],
                              instruction=o['instruction'], joint_positions=np.asarray(o['joint_positions'], dtype=float).round(7).tolist(),
                              gripper_widths_m=np.asarray(o['gripper_widths_m'], dtype=float).round(6).tolist(),
                              image_mean_rgb={k: np.asarray(v).reshape(-1, 3).mean(0).round(2).tolist() for k, v in o['images'].items()})
            except Exception:
                pass
            yield raw
        self.note(type='closed', history_anomalies=self.candidate.history.anomalies)


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--key', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', choices=['best', 'final'], required=True)
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--done-hold', type=int, default=0,
                    help='hold the last executed command once two releases happened and this many steps passed without a '
                         'further gripper event (0 = off; 100 comes from the training demonstrations: 93-99 steps)')
    args = ap.parse_args()
    track_path = H / 'task3-2_track_10hz.json'
    track = json.loads(track_path.read_text())
    import h5py   # the transforms must equal what the training episodes record
    split = json.loads((R / 'data_protocol.json').read_text())['split']
    for e in split['train'][:3]:
        with h5py.File(B / 'data/data/task3-2_vertical_stacking_2' / f'{e}.hdf5', 'r') as f:
            recorded = json.loads(f.attrs['camera_transforms'])
        assert {f'{k}_camera': v for k, v in recorded.items()} == CAMERA_TRANSFORMS, (e, recorded)
    predictor = V3Predictor(args.run, args.checkpoint)
    assert predictor.phase_input == 'events' and predictor.state_mode == 'recorded'
    manifest = freeze(args.run, predictor, args.policy_id, track_path, HERE / f'{args.key}_manifest.json', args.done_hold)
    A.PLUGIN, A.VERSION = PLUGIN, (VERSION if not args.done_hold else f'{VERSION}-hold{args.done_hold}')  # this process only
    shared = CamFixCandidate(track, manifest, predictor, jax, done_hold=args.done_hold or None)
    # Warm up with the kind of input the official endpoint check sends (all-zero images, in-bound joints), over two steps.
    probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=track['variants'][0]['id'],
                 instruction=track['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                 gripper_widths_m=np.full(2, .05, dtype='<f4'), images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
    warm = shared.connection()
    for i in range(2):
        actions, _ = warm.infer(dict(probe, step_index=16 * i, sim_time_s=1.6 * i), A.sample_seed(42, i))
        assert actions.shape == (16, 16) and np.isfinite(actions).all()
    (HERE / 'obslog').mkdir(exist_ok=True)
    log = (HERE / 'obslog' / f'{args.key}.jsonl').open('a')
    counter = itertools.count(1)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())

    async def tapped(ws):
        c = shared.connection()
        await A.handler_factory(c)(Tap(ws, f'{stamp}-{next(counter)}', log, c))
    from websockets.asyncio.server import serve
    async with serve(tapped, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], manifest['artifact_identity'][:23], flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
