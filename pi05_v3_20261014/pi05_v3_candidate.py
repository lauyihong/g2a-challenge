"""Per-connection tower-infer-v1 candidate for round-3 policies (2026-10-14).

Reuses the frozen adapter's observation validation, image path, seed mapping, action bounding, metadata and
request handling (tower_current_adapter.Candidate.prepare / bounded / metadata, handler_factory) unchanged.
Adds per connection an EpisodeHistory (commands returned and executed since the last reset, from step_index),
which feeds
  - the phase counters, when the run was trained with them;
  - an optional sample selection among N samples seeded from the same official sample seed
    (sample 0 = the unmodified sample; samples 1..N-1 = one batch drawn with fold_in(key, 1)):
      'reject'  if sample 0 opens the gripper after more than the threshold of back-arm motion in the preceding
                1 s, the first acceptable of samples 1..N-1 is returned (sample 0 if none is acceptable);
                chunks without a release are always the plain sample;
      'medoid'  every request returns the sample closest to the mean of the N samples;
      'mean'    every request returns the element-wise mean of the N samples (the offline sampling study,
                2026-10-14, found it cuts the per-chunk sampling spread at a release from ~2.5 mm to ~0.9 mm).
The rejection threshold comes from the training demonstrations only (evaluation/pi05_v3_20261014/phase_audit.json).
Nothing here reads simulator state, demonstration files or scene identity.
"""
import copy
import json
import threading
import numpy as np
from PIL import Image
import tower_current_adapter as A
from pi05_v3_phase import EpisodeHistory, acceptable, medoid_index

GPU_LOCK = threading.Lock()   # one model, many connections: inference is serialized as in the frozen adapter
SELECTIONS = ('none', 'reject', 'medoid', 'mean')


class V3Candidate(A.Candidate):
    def __init__(self, track, manifest, predictor, jax, samples=1, selection='none', reject_threshold=None, window=10, done_hold=None):
        self.kind, self.track, self.manifest = 'pi05', track, manifest
        assert track['id'] == 'tower-sim-task3-2' and track['action_dt_s'] == .1 and track['max_chunk_actions'] >= 16
        self.lo, self.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        self.predictor, self.jax, self.norm = predictor, jax, predictor.norm
        assert selection in SELECTIONS and (selection == 'none') == (samples == 1)
        assert selection != 'reject' or reject_threshold is not None
        self.samples, self.selection, self.reject_threshold, self.window = samples, selection, reject_threshold, window
        # done_hold: after two block releases (gripper-event count of this connection's own executed commands) and this
        # many executed steps without a further gripper event, return the last executed command held (explicit
        # post-processing; the step count comes from the training demonstrations: 93-99 steps from the second
        # release to the end of every demonstration).
        self.done_hold = done_hold
        self.history, self.trial, self.stats, self.last_features, self.done = None, None, None, None, None

    def connection(self):
        """A copy that shares the model but owns this connection's episode state."""
        c = copy.copy(self)
        mode = self.predictor.phase_input if self.predictor.phase_input != 'none' else 'counters'
        c.history = EpisodeHistory(self.predictor.q['action_scale'], mode)
        c.trial = None
        c.done = EpisodeHistory(self.predictor.q['action_scale'], 'events') if self.done_hold else None
        c.stats = dict(requests=0, release_chunks=0, first_rejected=0, replaced=0, none_acceptable=0, medoid_not_first=0, held_requests=0)
        return c

    def on_reset(self, trial_id):
        self.history.reset()
        if self.done is not None:
            self.done.reset()
        self.trial = trial_id

    def holding(self):
        d = self.done
        return d is not None and bool(d.executed) and d.counter.releases >= 2 and d.counter.since >= self.done_hold

    def clip(self, chunk):
        return np.clip(chunk[:, :16], self.lo, self.hi)

    def raw(self, obs, seed):
        state = self.prepare(obs)
        self.history.sync(obs['step_index'])
        self.stats['requests'] += 1
        if self.done is not None:
            self.done.sync(obs['step_index'])
            if self.holding():
                self.stats['held_requests'] += 1
                hold = np.zeros((16, 18), dtype='<f4')
                hold[:, :16] = self.done.executed[-1]
                self.last_features = None
                return hold
        p, j = self.predictor, self.jax
        rgb = np.stack([np.asarray(Image.fromarray(obs['images'][c]).resize((224, 224), Image.Resampling.BILINEAR)) for c in A.CAMERAS])[None]
        phase = self.history.features()[None] if p.phase_input != 'none' else None
        self.last_features = None if phase is None else phase[0].tolist()   # for passive logging only
        # Consume all 64 bits of the official sample seed, as the frozen adapter does.
        key = j.random.fold_in(j.random.key(seed & 0xffffffff), (seed >> 32) & 0xffffffff)

        def more():
            n = self.samples - 1
            with GPU_LOCK:
                return p.predict(np.repeat(rgb, n, 0), np.repeat(state[None], n, 0), j.random.fold_in(key, 1),
                                 [obs['instruction']] * n, None if phase is None else np.repeat(phase, n, 0))

        with GPU_LOCK:
            first = p.predict(rgb, state[None], key, [obs['instruction']], phase)[0]
        if self.selection == 'none':
            return first
        hist = self.history.recent(self.window)
        if self.selection == 'medoid':
            cands = np.concatenate([first[None], more()])
            i = medoid_index([self.clip(c) for c in cands])
            self.stats['medoid_not_first'] += i != 0
            return cands[i]
        if self.selection == 'mean':
            return np.concatenate([first[None], more()]).mean(0).astype('<f4')
        ok, opens = acceptable(hist, self.clip(first), self.reject_threshold, self.window)
        self.stats['release_chunks'] += opens
        if ok:
            return first
        self.stats['first_rejected'] += 1
        for c in more():
            if acceptable(hist, self.clip(c), self.reject_threshold, self.window)[0]:
                self.stats['replaced'] += 1
                return c
        self.stats['none_acceptable'] += 1
        return first

    def infer(self, obs, seed):
        actions, metadata = self.bounded(self.raw(obs, seed))
        self.history.returned(actions)
        if self.done is not None:
            self.done.returned(actions)
        return actions, metadata

    def summary(self):
        return json.dumps(dict(trial_id=self.trial, history_anomalies=self.history.anomalies, **self.stats))


class ResetTap:
    """Wraps one websocket for the frozen handler; tells the connection's candidate when a reset arrives."""
    def __init__(self, ws, candidate):
        self.ws, self.candidate = ws, candidate

    async def send(self, data):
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
            except Exception:
                pass
            yield raw


def connection_handler(shared, on_close=None):
    """Websocket handler: one candidate copy and one frozen-adapter handler per connection."""
    async def handle(ws):
        c = shared.connection()
        try:
            await A.handler_factory(c)(ResetTap(ws, c))
        finally:
            if on_close is not None:
                on_close(c)
    return handle
