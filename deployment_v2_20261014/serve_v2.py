"""tower-infer-v1 server for one pi0.5 v2 checkpoint (Task3-2, 10 Hz), for manual official evaluation.

Listens on localhost only; reachable from outside solely through the existing path-protected gateway.
- Request handling, seed stream, image path and action bounding are the frozen adapter's own code
  (tower_current_adapter.Candidate / handler_factory), reused unchanged; only the predictor differs.
- No input or output processing beyond what the run was trained with (state mode must be 'recorded').
- The artifact identity is a sha256 over the inference files; it is written once and verified on every start.
- A passive per-connection log keeps the low-dimensional observation fields and the returned actions
  (no images). It never feeds back into the policy.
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
from pi05_v2_policy import V2Predictor, R, jax

HERE = pathlib.Path(__file__).resolve().parent


def freeze(run, predictor, policy_id, track_path, out):
    """Hash every file the inference path reads; refuse to start if a previously frozen identity changed."""
    files = sorted(p for p in predictor.checkpoint.rglob('*') if p.is_file())
    files += [predictor.run / 'pi_normalization.npz', predictor.run / 'config.json', R / 'norms.npz', R / 'data_protocol.json',
              R / 'openpi-cache/big_vision/paligemma_tokenizer.model']
    entries = [dict(path=str(f.relative_to(R)), bytes=f.stat().st_size, sha256=A.sha(f)) for f in files]
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    sources = [B / 'pi05_v2_policy.py', B / 'pi05_v2_state.py', B / 'comparison_pi05.py', H / 'tower_current_adapter.py',
               H / 'official/tower_protocol.py', pathlib.Path(__file__).resolve()]
    manifest = dict(kind='pi05', policy_id=policy_id, run=run, checkpoint_step=predictor.step, state_mode=predictor.state_mode,
                    artifact_identity=identity, artifacts=entries, sources={str(p): A.sha(p) for p in sources},
                    track_sha256=A.sha(track_path), plugin=A.PLUGIN, plugin_version=A.VERSION)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


class Tap:
    """Wraps one websocket for the frozen handler and records what passes through. Logging failures are ignored."""
    def __init__(self, ws, conn, log):
        self.ws, self.conn, self.log = ws, conn, log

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
                          actions=np.round(r['actions'], 6).tolist())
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
        self.note(type='closed')


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--key', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', choices=['best', 'final'], required=True)
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    args = ap.parse_args()
    track_path = H / 'task3-2_track_10hz.json'
    track = json.loads(track_path.read_text())
    predictor = V2Predictor(args.run, args.checkpoint)
    assert predictor.state_mode == 'recorded', 'Only runs trained on the recorded state are served without extra preprocessing'
    manifest = freeze(args.run, predictor, args.policy_id, track_path, HERE / f'{args.key}_manifest.json')
    c = A.Candidate.__new__(A.Candidate)  # skip __init__: it would load the frozen 2000-step candidate
    c.kind, c.track, c.manifest = 'pi05', track, manifest
    c.lo, c.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
    c.predictor, c.jax, c.norm = predictor, jax, predictor.norm
    # Warm up with the same kind of input the official endpoint check sends (all-zero images, in-bound joints).
    probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=track['variants'][0]['id'],
                 instruction=track['variants'][0]['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                 gripper_widths_m=np.full(2, .05, dtype='<f4'), images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
    for _ in range(2):
        actions, _ = c.infer(probe, A.sample_seed(42, 0))
    assert actions.shape == (16, 16) and np.isfinite(actions).all()
    (HERE / 'obslog').mkdir(exist_ok=True)
    log = (HERE / 'obslog' / f'{args.key}.jsonl').open('a')
    counter = itertools.count(1)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())
    handle = A.handler_factory(c)

    async def tapped(ws):
        await handle(Tap(ws, f'{stamp}-{next(counter)}', log))
    from websockets.asyncio.server import serve
    async with serve(tapped, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], manifest['artifact_identity'][:23], flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
