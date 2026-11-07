"""tower-infer-v1 endpoint for RAX-AM Task4 (rax-am-20261029 t4): learned MLP skill selector + learned MLP skill
executor (policy_t4am.main), classical RGB pose perception and safety filter. Adapted copy of
rax_policy_20261024/shim/serve_program_t4.py (that file is unchanged); differences: the program module (policy_t4am),
plugin name, manifest kind, the --selector-mode setting (ablation only) in the identity, output dir t4/serve.
CPU only, no GPU, no external API. Original docstring:

tower-infer-v1 endpoint for the compiled Task4 program (rax-policy-20261024). CPU only, no GPU, no external API.

Protocol: the frozen adapter closed_loop_20261012/tower_current_adapter.py (handler_factory: identity envelope, reset /
reset_ack, sample seeds, error codes; the same transport every deployed endpoint of this project uses) with a
Candidate subclass whose infer() drives the program through program/runtime.ProgramRunner (thread inversion): each
request hands the validated official observation to the program and returns its next chunk of <= 16 rows at the
track's exact dt (30 Hz track: 1/30). A 'reset' message (seen by the Tap before the frozen handler) starts a fresh
runner: nothing survives an episode. The program is deterministic (seed_mode 'deterministic').
Inputs read (input audit, also written to the manifest): observation['images'][left_back_camera, right_front_camera]
(perception) and all four (blank check), joint_positions, gripper_widths_m, task_variant, step_index (logged),
sim_time_s (validated only), instruction (validated only); own returned rows. Nothing else.
Artifact identity: sha256 over the canonical JSON list of (path, sha256) of every bundle file, this file, the runtime
and the frozen adapter files, plus the inference settings; written once per --key, verified on every start.
usage: serve_program_t4.py --key KEY --policy-id ID --port P --bundle DIR --track TRACK.json [--allow-synthetic-track]
"""
import argparse
import asyncio
import copy
import hashlib
import itertools
import json
import os
import pathlib
import re
import sys
import time

sys.dont_write_bytecode = True
B = pathlib.Path('/nvme4/tower-challenge-training')
H = B / 'closed_loop_20261012'
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / 'serve'
sys.path.insert(0, str(H))
import numpy as np  # noqa: E402
import tower_current_adapter as A  # noqa: E402  (frozen; read only)

PLUGIN = 'task4-rax-am'
OBSERVATION_KEYS_READ = dict(
    images='left_back_camera + right_front_camera: target pose fit (input of the learned models) and the logged NCC push check; all four: blank-image check',
    joint_positions='input of the learned selector and executor (deltas are relative to it); hold rows',
    gripper_widths_m='input of the learned selector and executor; hold rows',
    task_variant='selects the model pair (4-2 / 4-3); anything else -> hold',
    step_index='logged only', sim_time_s='validated by the frozen adapter only', instruction='validated by the frozen adapter only')


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def bundle_entries(bundle):
    files = sorted(p for p in pathlib.Path(bundle).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return [dict(path='bundle/' + str(p.relative_to(bundle)), sha256=sha(p)) for p in files]


class ProgramCandidate(A.Candidate):
    @classmethod
    def build(cls, track, manifest, controller, runtime):
        c = cls.__new__(cls)  # skip A.Candidate.__init__ (Task3-2 only, loads a model)
        c.kind, c.track, c.manifest = 'program', track, manifest
        c.lo, c.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        c.controller, c.runtime = controller, runtime
        c.runner, c.trial, c.stats = None, None, None
        return c

    def connection(self):
        c = copy.copy(self)
        c.runner, c.trial = None, None
        c.stats = dict(requests=0, resets=0, holds=0, clipped=0)
        return c

    def on_reset(self, trial_id):
        if self.runner is not None:
            self.runner.close()
        self.runner = self.runtime.ProgramRunner(self.controller.main, wait_s=150.0)
        self.trial = trial_id
        self.stats['resets'] += 1

    def infer(self, obs, seed):
        state = self.prepare(obs)  # frozen validation (schema, variant, shapes, dtypes); raises the frozen error codes
        if self.runner is None:
            self.on_reset(None)
        cur = np.r_[state[:8], state[8:16]].astype(np.float64)
        rows, info = self.runner.request(obs, cur)
        self.stats['requests'] += 1
        self.stats['holds'] += info['kind'] != 'program'
        a = np.asarray(rows, np.float64)
        if a.ndim != 2 or a.shape[1] != 16 or not 1 <= len(a) <= self.track['max_chunk_actions'] or not np.isfinite(a).all():
            raise ValueError('invalid_model_output')
        out = np.clip(a, self.lo, self.hi).astype('<f4')
        nclip = int(np.count_nonzero(np.abs(a - out) > 1e-6))
        self.stats['clipped'] += nclip
        return out, dict(clipped_values=nclip, clipping='published_action_bounds_only', chunk_kind=info['kind'],
                         program_executed_rows=self.runner.executed)

    def metadata(self):
        md = super().metadata()
        md['policy_metadata'] = dict(method='rax-am: learned MLP skill selector + learned MLP skill executor (joint deltas, '
                                     '16 rows); classical RGB pose perception and safety filter (hold only)',
                                     program_version=self.controller.VERSION, selector_mode=self.controller.SELECTOR_MODE,
                                     horizon='<=16',
                                     observation_keys_read=OBSERVATION_KEYS_READ, external_api_calls='none')
        md['config_metadata'] = dict(md['config_metadata'], seed_mapping='deterministic (seed not used)',
                                     camera_order=['left_back_camera', 'right_front_camera'])
        return md

    def summary(self):
        r = self.runner
        return dict(trial_id=self.trial, **self.stats, program_result=None if r is None else r.result,
                    program_error=None if r is None else r.error, executed=None if r is None else r.executed)


class Tap:
    """Wraps one websocket for the frozen handler: tells the candidate about resets before the handler sees them and
    logs a compact row per message (no images). Never feeds anything back into the program."""
    def __init__(self, ws, conn, log, candidate):
        self.ws, self.conn, self.log, self.candidate = ws, conn, log, candidate

    def note(self, **row):
        try:
            self.log.write(json.dumps(dict(t=round(time.time(), 3), conn=self.conn, **row), default=float) + '\n')
            self.log.flush()
        except Exception:
            pass

    async def send(self, data):
        try:
            r = A.unpack(data)
            if r.get('type') == 'infer_result':
                self.note(type='result', sample_index=r['sample_index'], infer_ms=r['server_timing']['infer_ms'],
                          rows=len(r['actions']), kind=r['action_metadata'].get('chunk_kind'),
                          executed=r['action_metadata'].get('program_executed_rows'))
            elif r.get('type') == 'error':
                self.note(type='error', code=r['error']['code'])
        except Exception:
            pass
        await self.ws.send(data)

    async def close(self, *a, **k):
        await self.ws.close(*a, **k)

    def __aiter__(self):
        return self.messages()

    async def messages(self):
        async for raw in self.ws:
            try:
                r = A.unpack(raw)
                if r.get('type') == 'reset':
                    self.candidate.on_reset(r.get('trial_id'))
                    self.note(type='reset', seed=r.get('seed'), trial_id=r.get('trial_id'))
                elif r.get('type') == 'infer':
                    o = r['observation']
                    self.note(type='infer', step_index=o['step_index'], task_variant=o['task_variant'])
            except Exception:
                pass
            yield raw
        try:
            s = self.candidate.summary()
        except Exception:
            s = {}
        self.note(type='closed', **s)
        if self.candidate.runner is not None:
            self.candidate.runner.close()


def freeze(bundle, policy_id, track_path, track, out, key):
    entries = bundle_entries(bundle)
    entries += [dict(path='shim/serve_t4am.py', sha256=sha(__file__)),
                dict(path='setting:selector_mode', value=os.environ.get('RAXAM_SELECTOR', 'learned')),
                dict(path='adapter/tower_current_adapter.py', sha256=sha(H / 'tower_current_adapter.py')),
                dict(path='adapter/official/tower_protocol.py', sha256=sha(H / 'official/tower_protocol.py')),
                dict(path='setting:dt', value=track['action_dt_s']), dict(path='setting:plugin', value=PLUGIN)]
    identity = 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    manifest = dict(kind='rax-am-t4', key=key, policy_id=policy_id, artifact_identity=identity,
                    identity_algorithm='sha256(canonical JSON of the sorted (path, sha256|value) list; sort_keys, separators comma/colon)',
                    artifacts=entries, track=str(track_path), track_sha256=sha(track_path), track_id=track.get('id'),
                    track_action_dt_s=track['action_dt_s'], plugin=PLUGIN, plugin_version=f"1-{identity[7:15]}",
                    observation_keys_read=OBSERVATION_KEYS_READ, gpu='none (CPU only)', external_api_calls='none')
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'frozen candidate changed'
        return old
    out.write_text(json.dumps(manifest, indent=1))
    return manifest


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True)
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--track', required=True, type=pathlib.Path)
    ap.add_argument('--allow-synthetic-track', action='store_true', help='LOCAL TESTS ONLY')
    ap.add_argument('--selector-mode', default='learned', choices=['learned', 'fixed'], help='fixed = ABLATION only')
    ap.add_argument('--track-sha', default=None, help='pin: refuse a track file with another sha256')
    args = ap.parse_args()
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', args.policy_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', args.key)
    if args.track_sha:
        assert sha(args.track) == args.track_sha, 'track sha256 differs from the pin'
    track = json.loads(args.track.read_text())
    synthetic = 'SYNTHETIC' in str(track.get('id')).upper() or track.get('synthetic') or track.get('official') is not True
    assert args.allow_synthetic_track or not synthetic, 'synthetic / unofficial track refused outside local tests'
    assert abs(track['action_dt_s'] - 1 / 30) < 1e-15 and track['action_dt_s'] == 1 / 30, 'the program emits 30 Hz rows'
    vids = {v['id'] for v in track['variants']}
    assert vids and vids <= {'task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3'}, vids  # official: one per track
    assert track['max_chunk_actions'] >= 16 and len(track['action_lower']) == 16
    sys.path.insert(0, str(pathlib.Path(args.bundle).resolve()))
    os.environ['RAXAM_SELECTOR'] = args.selector_mode
    os.environ.pop('RAXAM_MODELS', None)  # the served models are always the bundle's own
    import policy_t4am as controller
    import runtime
    assert pathlib.Path(controller.__file__).resolve().parent == pathlib.Path(args.bundle).resolve()
    OUT.mkdir(exist_ok=True)
    manifest = freeze(pathlib.Path(args.bundle).resolve(), args.policy_id, args.track.resolve(), track,
                      OUT / f'{args.key}_manifest.json', args.key)
    A.PLUGIN, A.VERSION = PLUGIN, manifest['plugin_version']  # this process only (the frozen file is unchanged)
    shared = ProgramCandidate.build(track, manifest, controller, runtime)
    (OUT / 'obslog').mkdir(exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    counter = itertools.count(1)
    stamp = time.strftime('%Y%m%dT%H%M%S', time.gmtime())

    async def handle(ws):
        c = shared.connection()
        await A.handler_factory(c)(Tap(ws, f'{stamp}-{next(counter)}', log, c))
    from websockets.asyncio.server import serve
    async with serve(handle, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], manifest['artifact_identity'][:23], 'synthetic_track=' + str(bool(synthetic)),
              flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
