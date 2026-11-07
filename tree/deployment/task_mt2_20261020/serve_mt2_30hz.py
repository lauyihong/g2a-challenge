"""tower-infer-v1 server for the OFFICIAL 30 Hz TRACK: serve_mt2.py (MT v2 multi-task pi0.5, Task1-3 six variants,
mt_phase gripper-event counters, camfix, mean8; trained on 10 Hz actions) plus interp30-v1, a versioned execution layer
that turns each 16-node 10 Hz chunk of the model into 48 linearly interpolated 30 Hz rows (2026-10-22; plan
act-pi05-task3-2-steady-graham section 1a; LH10_DIAGNOSIS.md counterfactual I0).
Copy-and-extend BY IMPORT, as serve_mt2_lcs.py: serve_mt2.py and mt_phase.py are not edited. Everything not described
here is serve_mt2.py's own code, imported (model inputs, counters, prompt, images, inference modes, inactive-dimension
fill, the frozen adapter's validation, bounded() and handler, camera check). No lcs-v1, no griplatch-v1, no done-hold.

Track: the official Task1-3 30 Hz track (deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json,
sha256 3bb8d1b7...; identical to the 10 Hz file except version and action_dt_s = 0.03333333333333333). check_track()
here requires action_dt_s == 1/30 exactly (serve_mt2.check_track asserts 0.1, and MT2Candidate.build calls it, so build
is overridden here with the same body and this check). Every reply carries dt_s = the track's exact value (the frozen
handler sends candidate.track['action_dt_s']).

Execution layer (per connection; one Interp30 record next to serve_mt2's mt_phase.EpisodeHistory):
  30 Hz record   the rows this connection returned, committed by the official step_index exactly as mt_phase commits
                 commands: at a request with step s > previous step p, the first s - p rows of the previous reply were
                 executed (anomaly if s - p exceeds them or nothing was returned); s == 0 or s < p starts a new episode
                 (as does a reset message). last_executed = the last committed row.
  schedule a     (default; the only official one) the model is called only when the cache is empty or not continuous:
                 a plan made at step s0 serves the requests at s0 (rows 0-15), s0+16 (rows 16-31) and s0+32 (rows
                 32-47) and nothing else; a request at s0+48 (plan exhausted) or at any other step (discontinuity:
                 step jump, repeated step, reset, step 0 / smaller step, a different task_variant or instruction, an
                 error) discards the cache and plans again. Cached replies do not call the model and do not touch the
                 counters; the frozen validation (prepare) still runs on every request.
  schedule b     (startup option --schedule b, eval-only, never official) a plan at EVERY request; rows 0-15 returned.
  plan           node_step = step // 3 (the 10 Hz step the model sees; a step that is not a multiple of 3 is floored and
                 counted as 'misaligned', an anomaly under schedule a); serve_mt2's own raw() on the observation with
                 step_index = node_step (validation, history.sync(node_step), counters, mean8 chunk + inactive-dim fill),
                 then the frozen bounded() -> 16 nodes a[0..15] (float32, in bounds); history.returned(nodes): the
                 10 Hz EpisodeHistory sees exactly the nodes, one per 10 Hz step, so since / releases count 10 Hz nodes
                 as in training (train_mt_v2 rows at the 0::3 grid of the 30 Hz demonstrations). A new 30 Hz
                 episode (reset, step 0, smaller step) also resets the 10 Hz history before its sync.
  interpolation  I0 of diag_lh10_matrix.py build(mode='interp10') (lines 123-140): row 3j+k = a[j-1] + (k+1)/3 *
                 (a[j] - a[j-1]), k = 0,1,2, float64 arithmetic on the float32 values, cast to float32; all 16 dims
                 (joints and both grippers). a[-1] = last_executed (the last executed 30 Hz row of this episode); at the
                 first plan of an episode (nothing executed yet) a[-1] = a[0], i.e. rows 0-2 = node 0 (the reference
                 build's jp = max(j - 1, 0)). Row 3j+2 equals node j exactly.
  gripper rule   no special case: a release node j (>= 50 mm after a node < 50 mm) is reached by the same linear rise
                 from node j-1, never postponed: the command reaches node j's value at row 3j+2 (the last tick of node
                 j's 10 Hz slot) and is >= 50 mm no later than that row; under 10 Hz zero-order hold the same node is
                 applied at rows 3j..3j+2, so the release never moves into node j+1's slot (lag of the first >= 50 mm
                 row <= 2 ticks = 66.7 ms). mt_phase release events are computed on the nodes (unchanged).
  bounds         rows are convex combinations of in-bound float32 values; checked against the track bounds (|clip
                 change| <= 1e-6 else error) and clipped; every reply is float32 [16, 16] (<= max_chunk_actions).
  fail-open      an exception in this layer (record, cache, interpolation, row check) never fails the request: a cache
                 error re-plans (reason 'error'); an interpolation / check error returns the conservative chunk 'hold':
                 rows r = last_executed + min((r + 1) / 3, 1) * (node0 - last_executed) (node 0 for all rows if nothing
                 was executed), i.e. a 3-tick ramp to node 0 then hold, no cache; the 10 Hz history then records node 0
                 for all 16 node slots. Logged (error, fallback). Errors of serve_mt2 itself (invalid observation,
                 invalid model output) are protocol errors exactly as in serve_mt2.
  metadata       a plan reply carries the frozen clipping metadata of its nodes; a cached reply {clipped_values: 0,
                 max_clip_abs: 0.0, clipping: published_action_bounds_only}.
interp30-v1 settings (schedule, rules) and this file enter the artifact identity (inference_setting:interp30) together
with serve_mt2's entries (base identity = the frozen pi05-mt2 identity), and the plugin version ('1-mean8-interp30a').

Observability: the obslog 'result' row of every reply is serve_mt2's row plus 'i30' (version, schedule, step,
from_cache, part, the node indices of the returned rows, re-plan reason, node_step, interpolation start, misaligned,
executed30, the 16 nodes of a plan, error / fallback). The 'closed' row adds the interp30 totals.
GPU: GPU4 only (2026-10-22 task decision), shared with the lcs servers: at start every compute process on GPU4 must be a
serve_mt2_lcs.py (at most 2) or another serve_mt2_30hz.py (at most one more, so at most 2 of this server) of this
directory, memory not accounted to those < 1 GiB, XLA_PYTHON_CLIENT_MEM_FRACTION <= 0.25,
XLA_PYTHON_CLIENT_PREALLOCATE=false and free >= fraction x total + 1 GiB; after JAX init this process holds memory on
GPU4's UUID only and only such servers are there. The launcher run_serve_mt2_30hz.sh holds one of two slot locks.
Note: serve_mt2_lcs.py's own guard refuses to start next to a non-lcs process: restarting the lcs unit requires
stopping the 30 Hz servers first.
CPU test mode (tests only): MT2_CPU_TEST=1, as serve_mt2.py.
"""
import os
import re
import sys
import json
import time
import asyncio
import hashlib
import argparse
import itertools
import pathlib

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
THIS = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE))
import serve_mt2 as S  # noqa: E402  (unchanged; its identity entries include serve_mt2.py itself)
assert pathlib.Path(S.__file__).resolve() == HERE / 'serve_mt2.py', S.__file__
np, A, mt_phase, mt_prompt, jax = S.np, S.A, S.mt_phase, S.mt_prompt, S.jax
B, H, MT, OUT = S.B, S.H, S.MT, S.OUT
CPU_TEST = S.CPU_TEST

VERSION = 'interp30-v1'
TAGS = {'a': 'interp30a', 'b': 'interp30b'}
SCHEDULES = tuple(TAGS)
DEFAULT_SCHEDULE = 'a'
DT_30HZ = 1 / 30                                 # == 0.03333333333333333, the official track's action_dt_s
TICKS = 3                                        # 30 Hz rows per 10 Hz node
NODES = S.HORIZON                                # 16 nodes per model chunk (10 Hz semantics)
PLAN_ROWS = NODES * TICKS                        # 48
REPLY_ROWS = 16
PARTS = PLAN_ROWS // REPLY_ROWS                  # 3
ACT_DIMS = 16
GRIP_DIMS = (mt_phase.GRIP_DIMS['left'], mt_phase.GRIP_DIMS['back'])
RELEASE_AT = 0.05
BOUND_TOL = 1e-6
TRACK_30HZ = B / 'deployment/task_mt_20261017/official_track_task123_30hz_reference_only.json'
TRACK_30HZ_SHA = '3bb8d1b78ffd4849161cd1dccbc1b6f45188ea0e8ebcbec9d4a1d1ba41e81357'
CACHED_MD = dict(clipped_values=0, max_clip_abs=0.0, clipping='published_action_bounds_only')
assert NODES == 16 and PLAN_ROWS == 48 and PARTS == 3 and GRIP_DIMS == (7, 15)

RULES = dict(
    schedule={'a': 'plan only when the cache is empty or not continuous: a plan at step s0 serves s0 (rows 0-15), '
                   's0+16 (rows 16-31), s0+32 (rows 32-47); any other step re-plans',
              'b': 'plan at every request; rows 0-15 of the 48 returned'},
    node_step='model step_index = 30 Hz step_index // 3 (floored; not a multiple of 3 -> misaligned, counted)',
    counters='mt_phase.EpisodeHistory over the 10 Hz nodes: sync(node_step) at a plan only, returned(16 bounded nodes)',
    interpolation='row 3j+k = a[j-1] + (k+1)/3 * (a[j] - a[j-1]), k=0..2, float64 on float32 values, cast to float32, '
                  'all 16 dims (diag_lh10_matrix.py build interp10, lines 123-140)',
    start='a[-1] = the last executed 30 Hz row of the episode (committed by step_index); none executed -> a[-1] = a[0]',
    gripper='linear like the joints, no special case: a release node is reached at row 3j+2 of its own 10 Hz slot, never '
            'postponed into the next slot',
    bounds='rows checked against the track bounds (|clip change| <= 1e-6 else error) and clipped; float32 [16, 16]',
    fail_open='cache error -> re-plan; interpolation/check error -> rows = last_executed + min((r+1)/3, 1) * (node0 - '
              'last_executed) (node0 if none executed), no cache, the 10 Hz history records node 0 x 16; logged',
    metadata='plan: the frozen clipping metadata of its nodes; cached: zero clipping')
I30_GPUS = ('4',)
MAX_I30_PER_GPU = 2
MAX_LCS_ON_GPU = 2
I30_MAX_FRACTION = 0.25
LCS_SERVER = HERE / 'serve_mt2_lcs.py'
REFUSED_KEYS = ('pi05-mt2', 'pi05-mt2h', 'pi05-mt2g', 'eval-mt2sim', 'v007-mt2-s2-mean8', 'pi05-mt2lcs', 'eval-mt2lcs')
OBSERVATION_KEYS_READ = dict(
    S.OBSERVATION_KEYS_READ,
    step_index='validated (frozen adapter); interp30-v1: commits the executed 30 Hz rows of this connection\'s previous '
               'reply (start of the interpolation) and decides cache / re-plan; at a plan, step_index // 3 goes to '
               'mt_phase.EpisodeHistory.sync (counter input, 10 Hz node semantics); 0 or a smaller value starts a new '
               'episode',
    task_variant=S.OBSERVATION_KEYS_READ['task_variant'] + '; interp30-v1: a change re-plans',
    instruction=S.OBSERVATION_KEYS_READ['instruction'] + '; interp30-v1: a change re-plans')
OWN_HISTORY_READ = (S.OWN_HISTORY_READ + '; for interp30-v1: this connection\'s own returned 30 Hz rows (last executed '
                    'row = interpolation start) and its own cached plan')


class I30CheckError(ValueError):
    """A row check of the execution layer failed (handled fail-open, never sent to the worker as an error)."""


def interpolate(start, nodes):
    """I0: 16 float32 nodes [16, 16] and the start a[-1] (None: a[0]) -> float64 rows [48, 16]."""
    a = np.asarray(nodes)
    if a.shape != (NODES, ACT_DIMS) or a.dtype != np.dtype('<f4'):
        raise I30CheckError(f'nodes must be float32 [16, 16], got {a.dtype} {a.shape}')
    a = a.astype(np.float64)
    if start is None:
        s = a[0]
    else:
        s = np.asarray(start)
        if s.shape != (ACT_DIMS,) or s.dtype != np.dtype('<f4'):
            raise I30CheckError('start must be float32 [16]')
        s = s.astype(np.float64)
    prev = np.concatenate([s[None], a[:-1]])
    k = np.arange(TICKS, dtype=np.float64)
    w = (k + 1) / 3
    return (prev[:, None, :] + w[None, :, None] * (a - prev)[:, None, :]).reshape(PLAN_ROWS, ACT_DIMS)


def hold_rows(start, node0):
    """Fail-open chunk: a 3-tick ramp from the last executed row to node 0, then node 0 (float64 [16, 16])."""
    t = np.asarray(node0, np.float32).astype(np.float64)
    s = t if start is None else np.asarray(start, np.float32).astype(np.float64)
    w = np.minimum((np.arange(REPLY_ROWS, dtype=np.float64) + 1) / 3, 1.0)
    return s[None] + w[:, None] * (t - s)[None]


def checked(rows, lo, hi, n):
    """float rows [n, 16] -> float32 rows clipped to the bounds; raises I30CheckError beyond BOUND_TOL or not finite."""
    r = np.asarray(rows, np.float64)
    if r.shape != (n, ACT_DIMS) or not np.isfinite(r).all():
        raise I30CheckError(f'rows shape {r.shape} or not finite')
    out = np.clip(r, lo, hi).astype('<f4')
    over = float(np.abs(np.clip(r, lo, hi) - r).max())
    if over > BOUND_TOL:
        raise I30CheckError(f'rows outside the track bounds by {over:.3g}')
    return out


def nodes_of_rows(part):
    """Node indices [first, last] whose 10 Hz slot the rows 16 part .. 16 part + 15 belong to."""
    return [(REPLY_ROWS * part) // TICKS, (REPLY_ROWS * part + REPLY_ROWS - 1) // TICKS]


class Interp30:
    """One connection's 30 Hz record (rows returned and executed) and plan cache. numpy only."""

    def __init__(self, schedule=DEFAULT_SCHEDULE):
        assert schedule in SCHEDULES, schedule
        self.schedule = schedule
        self.totals = dict(requests=0, plans=0, cached=0, anomalies=0, misaligned=0, fallbacks=0, errors=0, resets=0,
                           reasons={})
        self.reset()

    def reset(self):
        self.last_step, self.pending, self.last_executed, self.executed, self.plan = None, None, None, 0, None

    def on_reset(self):
        self.reset()
        self.totals['resets'] += 1

    def begin(self, step, task_variant=None, instruction=None):
        """Commit the executed rows for this step_index and decide: ('cache', None) or ('plan', reason)."""
        step = int(step)
        if step < 0:
            raise ValueError(f'step_index {step} < 0')
        self.totals['requests'] += 1
        reason = None
        if self.last_step is None or step == 0 or step < self.last_step:
            if self.last_step is not None:
                self.reset()
            if step != 0:
                self.totals['anomalies'] += 1        # first request of an episode at step > 0: rows before it unknown
            reason = 'episode_start'
        elif step > self.last_step:
            n = step - self.last_step
            if self.pending is None:
                self.totals['anomalies'] += 1
                n = 0
            elif n > len(self.pending):
                self.totals['anomalies'] += 1
                n = len(self.pending)
            if n:
                self.last_executed = np.array(self.pending[n - 1], dtype='<f4', copy=True)
                self.executed += n
        self.pending, self.last_step = None, step
        p = self.plan
        if reason is None:
            if p is None:
                reason = 'no_plan'
            elif self.schedule == 'a' and p['next'] < PARTS and step == p['step0'] + REPLY_ROWS * p['next']:
                if (task_variant, instruction) == (p['task_variant'], p['instruction']):
                    return 'cache', None
                reason = 'observation_changed'
            elif p['next'] == PARTS and step == p['step0'] + PLAN_ROWS:
                reason = 'plan_exhausted'
            elif self.schedule == 'b' and step == p['step0'] + REPLY_ROWS:
                reason = 'schedule_b'
            else:
                reason = 'discontinuity'
        self.plan = None
        return 'plan', reason

    def take(self):
        """The next 16 cached rows (float32) and their part index."""
        p = self.plan
        part = p['next']
        rows = p['rows'][REPLY_ROWS * part:REPLY_ROWS * (part + 1)]
        if rows.shape != (REPLY_ROWS, ACT_DIMS) or rows.dtype != np.dtype('<f4'):
            raise I30CheckError('cached rows corrupted')
        p['next'] += 1
        self.totals['cached'] += 1
        return np.array(rows, copy=True), part

    def start(self):
        """Interpolation start: the last executed row of this episode, or None (nothing executed yet)."""
        return None if self.executed == 0 or self.last_executed is None else self.last_executed

    def new_plan(self, step, rows48, task_variant=None, instruction=None):
        """Keep the checked float32 rows [48, 16] (schedule a) and return rows 0-15."""
        self.totals['plans'] += 1
        if self.schedule == 'a':
            self.plan = dict(step0=int(step), rows=rows48, next=1, task_variant=task_variant, instruction=instruction)
        else:
            self.plan = dict(step0=int(step), rows=None, next=PARTS + 1, task_variant=task_variant, instruction=instruction)
        return np.array(rows48[:REPLY_ROWS], copy=True)

    def returned(self, rows):
        self.pending = np.array(rows, dtype='<f4', copy=True)

    def count_reason(self, reason):
        r = self.totals['reasons']
        r[reason] = r.get(reason, 0) + 1

    def fail(self):
        """Drop the cache after an error (the record of executed rows is kept)."""
        self.plan = None
        self.totals['errors'] += 1


def check_track(track, predictor):
    """serve_mt2.check_track with the 30 Hz step: the track must be the official 30 Hz form (dt exactly 1/30)."""
    assert track['action_dt_s'] == DT_30HZ, f'interp30 serves the 30 Hz track only (action_dt_s {track["action_dt_s"]!r})'
    assert track['max_chunk_actions'] >= REPLY_ROWS
    assert len(track['action_lower']) == len(track['action_upper']) == ACT_DIMS
    for c in A.CAMERAS:
        assert list(track['cameras'][c]) == [480, 640], f'{c}: training images were 480x640'
    ids = [v['id'] for v in track['variants']]
    assert ids and len(set(ids)) == len(ids), ids
    unknown = sorted(set(ids) - set(predictor.tasks))
    assert not unknown, f'track lists variants the model was not trained on: {unknown}'


def i30_setting(schedule):
    return dict(version=VERSION, schedule=schedule, schedule_rule=RULES['schedule'][schedule], ticks_per_node=TICKS,
                nodes=NODES, plan_rows=PLAN_ROWS, reply_rows=REPLY_ROWS, bound_tol=BOUND_TOL,
                rules={k: v for k, v in RULES.items() if k != 'schedule'}, action_dt_s='the track value, exactly 1/30')


def description(schedule):
    return (f'{VERSION} schedule {schedule}: each 16-node 10 Hz model chunk (bounded) is linearly interpolated into 48 '
            f'30 Hz rows starting from the last executed row (row 3j+2 = node j); '
            + ('the model is called every 48 steps, the rows are returned 16 per request'
               if schedule == 'a' else 'the model is called at every request, rows 0-15 returned')
            + '; gripper-event counters over the 10 Hz nodes (step_index // 3)')


def plugin_version(mode, schedule=DEFAULT_SCHEDULE):
    return f'{S.plugin_version(mode)}-{TAGS[schedule]}'


class MT2I30Candidate(S.MT2Candidate):
    """serve_mt2.MT2Candidate on the 30 Hz track with interp30-v1 (one Interp30 per connection)."""

    @classmethod
    def build(cls, track, manifest, predictor, mode=S.DEFAULT_MODE, schedule=DEFAULT_SCHEDULE):
        # serve_mt2.MT2Candidate.build's body (serve_mt2.py:392-399) with this file's check_track.
        check_track(track, predictor)
        assert mode in S.MODES, mode
        assert schedule in SCHEDULES, schedule
        c = cls.__new__(cls)
        c.kind, c.track, c.manifest = 'pi05', track, manifest
        c.lo, c.hi = (np.asarray(track[k], dtype='<f4') for k in ['action_lower', 'action_upper'])
        c.predictor, c.jax, c.norm, c.mode = predictor, jax, None, mode
        c.history, c.trial, c.stats, c.last_features = None, None, None, None
        c.schedule, c.i30, c.i30_info = schedule, None, None
        return c

    def connection(self):
        c = super().connection()
        c.i30, c.i30_info = Interp30(self.schedule), None
        return c

    def on_reset(self, trial_id):
        super().on_reset(trial_id)
        self.i30.on_reset()
        self.i30_info = None

    def infer(self, obs, seed):
        self.i30_info = None
        self.prepare(obs)                         # the frozen validation on every request (raises frozen error codes)
        step = obs['step_index']
        tv, instruction = obs['task_variant'], obs['instruction']
        r = self.i30
        info = dict(v=VERSION, schedule=self.schedule, step=step)
        try:
            kind, reason = r.begin(step, tv, instruction)
        except Exception as e:                    # fail open: re-plan
            r.fail()
            kind, reason = 'plan', 'error'
            info['error'] = repr(e)[:200]
        if kind == 'cache':
            try:
                rows, part = r.take()
                rows = checked(rows, self.lo, self.hi, REPLY_ROWS)
            except Exception as e:                # fail open: re-plan
                r.fail()
                reason = 'error'
                info['error'] = repr(e)[:200]
            else:
                r.returned(rows)
                info.update(from_cache=True, part=part, rows_nodes=nodes_of_rows(part), reason=None,
                            executed30=r.executed)
                self.i30_info = info
                return rows, dict(CACHED_MD)
        r.count_reason(reason)
        if reason == 'episode_start':             # the 10 Hz history starts a new episode with the 30 Hz record
            self.history.reset()                  # (also when step // 3 does not decrease, e.g. 41 -> 40)
        node_step = step // TICKS
        misaligned = step % TICKS != 0
        if misaligned:
            r.totals['misaligned'] += 1
            if self.schedule == 'a':
                r.totals['anomalies'] += 1
        # serve_mt2: validation, history.sync(node_step), counters, mean8 + inactive-dim fill, then the frozen clip
        nodes, metadata = self.bounded(self.raw(dict(obs, step_index=node_step), seed))
        start = None
        fallback = False
        try:
            start = r.start()
            rows48 = checked(interpolate(start, nodes), self.lo, self.hi, PLAN_ROWS)
            rows = r.new_plan(step, rows48, tv, instruction)
            self.history.returned(nodes)          # the 10 Hz history sees exactly the nodes
        except Exception as e:                    # fail open: the conservative 'hold' chunk, no cache
            r.fail()
            r.plan = None
            r.totals['fallbacks'] += 1
            fallback = True
            info['error'] = repr(e)[:200]
            try:
                rows = checked(hold_rows(start, nodes[0]), self.lo, self.hi, REPLY_ROWS)
            except Exception:
                rows = np.repeat(np.asarray(nodes[:1], '<f4'), REPLY_ROWS, 0)   # bounded node 0, always valid
            self.history.returned(np.repeat(np.asarray(nodes[:1], '<f4'), NODES, 0))
        r.returned(rows)
        info.update(from_cache=False, part=0, rows_nodes=nodes_of_rows(0), reason=reason, node_step=node_step,
                    misaligned=misaligned, start='last_executed' if start is not None else 'node0',
                    executed30=r.executed, fallback=fallback, nodes=np.round(nodes.astype(np.float64), 6).tolist())
        self.i30_info = info
        return rows, metadata

    def metadata(self):
        md = super().metadata()
        md['policy_metadata'] = dict(md['policy_metadata'], action_rate_hz=30, model_rate_hz=10,
                                     action_postprocess=description(self.schedule), interp_schedule=self.schedule)
        return md

    def summary(self):
        return dict(super().summary(), i30=json.loads(json.dumps(self.i30.totals)), i30_executed=self.i30.executed)


def artifact_entries(predictor, mode, schedule=DEFAULT_SCHEDULE, base=None):
    """serve_mt2's entries (checkpoint, configs, code incl. serve_mt2.py, settings incl. done_hold 'not offered') plus
    the interp30 setting and this file."""
    entries = [dict(e) for e in (S.artifact_entries(predictor, mode) if base is None else base)]
    assert not any(e['path'] == 'inference_setting:interp30' for e in entries)
    entries.append(dict(path='inference_setting:interp30', bytes=0,
                        sha256=hashlib.sha256(json.dumps(i30_setting(schedule), sort_keys=True).encode()).hexdigest()))
    entries.append(dict(path=str(THIS.relative_to(B)), bytes=THIS.stat().st_size, sha256=S.sha(THIS)))
    return entries


def identity_of(entries):
    return 'sha256:' + hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def freeze(predictor, policy_id, track_path, track, out, transforms_checked, gpu, mode, schedule):
    """serve_mt2.freeze with this server's entries, interp30 setting and plugin version."""
    entries = artifact_entries(predictor, mode, schedule)
    identity = identity_of(entries)
    sources = [H / 'tower_current_adapter.py', H / 'official/tower_protocol.py', B / 'comparison_pi05.py',
               MT / 'train_mt_v2.py', S.MT_PROMPT_PATH, S.MT_PHASE_PATH, S.PI0_PY, pathlib.Path(S.__file__).resolve(), THIS]
    variants = [v['id'] for v in track['variants']]
    manifest = dict(
        kind='pi05-mt2-interp30', policy_id=policy_id, run=predictor.name, checkpoint=predictor.checkpoint_kind,
        checkpoint_step=predictor.step, artifact_identity=identity,
        identity_algorithm='sha256(canonical JSON sorted file manifest; UTF8; sort_keys=True; separators comma/colon)',
        artifacts=entries, sources={str(p): S.sha(p) for p in sources},
        track_path=str(track_path), track_sha256=S.sha(track_path), track_id=track.get('id'), track_official=track.get('official'),
        track_version=track.get('version'), track_action_dt_s=track['action_dt_s'],
        track_variants=variants, bounds=dict(action_lower=track['action_lower'], action_upper=track['action_upper'],
                                             source='track file (track-level, shared by all variants)'),
        plugin=S.PLUGIN, plugin_version=plugin_version(mode, schedule), inference_mode=mode, inference_mode_spec=S.MODES[mode],
        seed_mode=S.MODES[mode]['seed_mode'], camera_transforms=S.CAMERA_TRANSFORMS,
        camera_transforms_checked_hdf5_per_task=transforms_checked,
        phase_input='events', phase_constants=predictor.config['phase_constants'], phase_module_sha256=S.PHASE_SHA,
        state_layout=f'model state [32] = clip((s - q01q99 center) / scale, -1, 1) [18] + mt_phase counters [3] + 0 x {S.STATE_PAD}',
        prompt_rule=mt_prompt.RULE, served_prompts={v['id']: mt_prompt.prompt_for(v['id'], v['instruction']) for v in track['variants']},
        training_prompts=predictor.prompts,
        instruction_check={v['id']: mt_prompt.check_instruction(v['id'], v['instruction']) for v in track['variants']},
        state_mapping='[jp[0], g[0], jp[1], g[1], lift_L=0, lift_B=0] -> clip((s - q01q99 center) / scale, -1, 1)',
        inactive_dims={t: [int(i) for i in np.flatnonzero(~predictor.active[t])] for t in variants},
        observation_keys_read=OBSERVATION_KEYS_READ, own_history_read=OWN_HISTORY_READ,
        done_hold='not offered (serve_mt2.py offers none)',
        action_execution=dict(i30_setting(schedule), tag=TAGS[schedule], description=description(schedule)), gpu=gpu)
    if out.exists():
        old = json.loads(out.read_text())
        assert old['artifact_identity'] == identity and old['policy_id'] == policy_id, 'Frozen candidate changed'
        assert old['track_sha256'] == manifest['track_sha256'], 'Track changed under the same key: use a new --key'
    else:
        out.write_text(json.dumps(manifest, indent=2))
    return manifest


def warm_up(shared, track):
    """Every variant, a fresh connection: schedule a: steps 0 (plan), 16, 32 (cache), 48 (plan); schedule b: 0, 16
    (plans). Compiles batch 1 and 7; checks shapes, the cache pattern and the 10 Hz node count."""
    steps = [0, 16, 32, 48] if shared.schedule == 'a' else [0, 16]
    want_cache = [False, True, True, False] if shared.schedule == 'a' else [False, False]
    for v in track['variants']:
        probe = dict(schema=track['observation_schema'], step_index=0, sim_time_s=0., task_variant=v['id'],
                     instruction=v['instruction'], joint_positions=np.zeros((2, 7), dtype='<f4'),
                     gripper_widths_m=np.full(2, .05, dtype='<f4'),
                     images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track['cameras'].items()})
        c = shared.connection()
        c.on_reset(f'warm-{v["id"]}')
        for i, s in enumerate(steps):
            actions, _ = c.infer(dict(probe, step_index=s, sim_time_s=s * DT_30HZ), A.sample_seed(42, i))
            assert actions.shape == (REPLY_ROWS, ACT_DIMS) and actions.dtype == np.dtype('<f4') and np.isfinite(actions).all()
            assert c.i30_info['from_cache'] == want_cache[i], (s, c.i30_info)
        assert c.history.anomalies == 0 and c.i30.totals['anomalies'] == 0 and c.i30.totals['errors'] == 0
        assert c.history.executed == steps[-1] // TICKS, c.history.executed


# --------------------------------------------------------------------------------------------------------- GPU guard
def is_server(pid, path):
    """True if PID runs this directory's server file `path` (from /proc/<pid>/cmdline; False if unreadable)."""
    try:
        args = [x.decode(errors='replace') for x in pathlib.Path(f'/proc/{int(pid)}/cmdline').read_bytes().split(b'\0')]
        return any(x.startswith('/') and x.endswith('/' + path.name) and pathlib.Path(x).resolve() == path for x in args)
    except (OSError, ValueError):
        return False


def classify(rows):
    """nvidia-smi compute-app rows (pid, used MiB) -> (i30 servers, lcs servers, foreign)."""
    i30, lcs, foreign = [], [], []
    for r in rows:
        (i30 if is_server(r[0], THIS) else lcs if is_server(r[0], LCS_SERVER) else foreign).append(list(r))
    return i30, lcs, foreign


def i30_gpu_guard():
    """GPU4 only; next to at most MAX_LCS_ON_GPU lcs servers and MAX_I30_PER_GPU - 1 other interp30 servers, nothing else."""
    index = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if index not in I30_GPUS:
        raise SystemExit(f'serve_mt2_30hz.py: GPU{"/".join(I30_GPUS)} only (CUDA_VISIBLE_DEVICES={index!r})')
    frac = float(os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'])
    if not 0 < frac <= I30_MAX_FRACTION or os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE') != 'false':
        raise SystemExit(f'serve_mt2_30hz.py: needs XLA_PYTHON_CLIENT_MEM_FRACTION <= {I30_MAX_FRACTION} (got {frac}) and '
                         f'XLA_PYTHON_CLIENT_PREALLOCATE=false')
    info = {r[0]: r for r in S.nvidia_smi('--query-gpu=index,uuid,memory.used,memory.free,memory.total,name')}
    if index not in info:
        raise SystemExit(f'serve_mt2_30hz.py: no GPU {index}')
    _, uuid, used, free, total, name = info[index]
    used, free, total = int(used), int(free), int(total)
    busy = [r[1:] for r in S.nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory') if r[0] == uuid]
    i30, lcs, foreign = classify(busy)
    if foreign:
        raise SystemExit(f'serve_mt2_30hz.py: GPU{index} has compute processes that are neither lcs nor interp30 servers '
                         f'{foreign}; refusing to start')
    if len(i30) >= MAX_I30_PER_GPU or len(lcs) > MAX_LCS_ON_GPU:
        raise SystemExit(f'serve_mt2_30hz.py: GPU{index} already runs {len(i30)} interp30 / {len(lcs)} lcs servers')
    unaccounted = used - sum(int(r[1]) for r in i30 + lcs)
    if unaccounted >= 1024:
        raise SystemExit(f'serve_mt2_30hz.py: GPU{index} has {unaccounted} MiB used outside known servers; refusing to start')
    need = int(frac * total) + 1024
    if free < need:
        raise SystemExit(f'serve_mt2_30hz.py: GPU{index} has {free} MiB free, needs {need}; refusing to start')
    return {'index': index, 'uuid': uuid, 'name': name, 'memory_used_mib_at_start': used, 'memory_free_mib_at_start': free,
            'memory_total_mib': total, 'mem_fraction': frac, 'shared': bool(i30 or lcs),
            'max_i30_per_gpu': MAX_I30_PER_GPU, 'max_lcs_on_gpu': MAX_LCS_ON_GPU,
            'other_i30_processes_at_start': i30, 'lcs_processes_at_start': lcs}


def i30_owner_check(gpu, timeout=60):
    """After JAX created its client: this PID holds memory on GPU4's UUID only; every other PID there is an lcs server
    (<= MAX_LCS_ON_GPU) or an interp30 server (<= MAX_I30_PER_GPU - 1)."""
    pid, mine, others = str(os.getpid()), set(), []
    end = time.monotonic() + timeout
    while True:
        apps = S.nvidia_smi('--query-compute-apps=gpu_uuid,pid,used_memory')
        mine = {r[0] for r in apps if r[1] == pid}
        others = [list(r[1:]) for r in apps if r[0] == gpu['uuid'] and r[1] != pid]
        if mine or time.monotonic() > end:
            break
        time.sleep(2)
    i30, lcs, foreign = classify(others)
    if mine != {gpu['uuid']} or foreign or len(i30) > MAX_I30_PER_GPU - 1 or len(lcs) > MAX_LCS_ON_GPU:
        raise SystemExit(f'GPU check failed after JAX init: this process on {sorted(mine)} (want only GPU{gpu["index"]} '
                         f'{gpu["uuid"]}), other processes there: {others} (foreign: {foreign})')
    return {'pid': int(pid), 'gpu_uuids_of_this_process': sorted(mine), 'other_processes_on_gpu': others,
            'other_i30_servers': i30, 'lcs_servers': lcs}


# --------------------------------------------------------------------------------------------------------- serving
class I30Tap(S.Tap):
    """serve_mt2.Tap; result rows also carry 'i30' (this request's execution-layer info)."""

    async def send(self, data):
        try:
            r = A.unpack(data)
            c = self.candidate
            if r.get('type') == 'infer_result':
                self.note(type='result', sample_index=r['sample_index'], infer_ms=r['server_timing']['infer_ms'],
                          phase_features=c.last_features, executed=c.history.executed, i30=c.i30_info,
                          actions=np.round(r['actions'], 6).tolist())
            elif r.get('type') == 'error':
                self.note(type='error', code=r['error']['code'])
        except Exception:
            pass
        await self.ws.send(data)


def connection_handler(shared, log, stamp):
    counter = itertools.count(1)

    async def handle(ws):
        c = shared.connection()
        await A.handler_factory(c)(I30Tap(ws, f'{stamp}-{next(counter)}', log, c))
    return handle


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--key', required=True, help='name of the frozen manifest and obslog in serve/ (must contain "i30")')
    ap.add_argument('--policy-id', required=True)
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--run', required=True, help='a comparison_mt/runs/<name> trained by train_mt_v2.py --phase-input events')
    ap.add_argument('--checkpoint', choices=['best', 'final'], default='final')
    ap.add_argument('--inference-mode', choices=list(S.MODES), default=S.DEFAULT_MODE)
    ap.add_argument('--schedule', choices=list(SCHEDULES), default=DEFAULT_SCHEDULE,
                    help='a: plan every 48 steps, rows from the cache in between (official); b: plan at every request (eval only)')
    ap.add_argument('--track', type=pathlib.Path, default=TRACK_30HZ,
                    help='the official Task1-3 30 Hz track (sha256 pinned)')
    args = ap.parse_args()
    assert not CPU_TEST, 'MT2_CPU_TEST is for tests only'
    assert re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', args.policy_id) and re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', args.key)
    assert 'interp30' in args.policy_id, 'the policy id must name the execution layer (interp30)'
    assert 'i30' in args.key and args.key not in REFUSED_KEYS, 'use a key of its own containing "i30"'
    if args.schedule == 'b':
        assert 'interp30b' in args.policy_id and args.key.startswith('eval-'), 'schedule b is eval-only (eval-* key, interp30b id)'
    else:
        assert 'interp30b' not in args.policy_id, 'interp30b names schedule b'
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') not in I30_GPUS:
        raise SystemExit(f'serve_mt2_30hz.py: GPU{"/".join(I30_GPUS)} only (CUDA_VISIBLE_DEVICES='
                         f'{os.environ.get("CUDA_VISIBLE_DEVICES", "")!r})')
    track_path = args.track.resolve()
    if S.sha(track_path) != TRACK_30HZ_SHA:
        raise SystemExit(f'serve_mt2_30hz.py: {track_path} is not the pinned official 30 Hz track ({TRACK_30HZ_SHA[:12]})')
    run = pathlib.Path(args.run)
    run = run if run.is_absolute() else MT / 'runs' / run
    gpu = i30_gpu_guard()
    track = json.loads(track_path.read_text())
    OUT.mkdir(exist_ok=True)
    predictor = S.MT2Predictor(run, args.checkpoint)
    transforms_checked = S.check_camera_transforms(json.loads(predictor.protocol_path.read_text()))
    owner = i30_owner_check(gpu)
    check_track(track, predictor)
    manifest = freeze(predictor, args.policy_id, track_path, track, OUT / f'{args.key}_manifest.json', transforms_checked,
                      dict(gpu, owner_check=owner), args.inference_mode, args.schedule)
    A.PLUGIN, A.VERSION = S.PLUGIN, plugin_version(args.inference_mode, args.schedule)   # this process only
    shared = MT2I30Candidate.build(track, manifest, predictor, args.inference_mode, args.schedule)
    for v in track['variants']:
        r = mt_prompt.check_instruction(v['id'], v['instruction'])
        if not r['matches_official']:
            print('WARNING_INSTRUCTION_DIFFERS_FROM_TRAINING', json.dumps(r), flush=True)
    warm_up(shared, track)
    (OUT / 'obslog').mkdir(exist_ok=True)
    log = (OUT / 'obslog' / f'{args.key}.jsonl').open('a')
    handle = connection_handler(shared, log, time.strftime('%Y%m%dT%H%M%S', time.gmtime()))
    from websockets.asyncio.server import serve
    async with serve(handle, '127.0.0.1', args.port, compression=None, max_size=A.MAX_BYTES, ping_timeout=None):
        print('READY_LOCALHOST', args.port, manifest['policy_id'], args.inference_mode, 'exec=' + TAGS[args.schedule],
              'dt=' + repr(track['action_dt_s']), manifest['artifact_identity'][:23], 'run=' + predictor.name,
              'step=' + str(predictor.step), 'variants=' + ','.join(manifest['track_variants']), flush=True)
        await asyncio.Future()


if __name__ == '__main__':
    asyncio.run(main())
