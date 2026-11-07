"""Thread-inversion runtime for the compiled program (rax-policy-20261024). Shared by the rehearsal runner and the
tower-infer-v1 shim, so the program runs the same way in both.

The program (controller.main(ctx)) is written as a blocking script: ctx.step(rows) executes rows, ctx.observe()
returns the current official observation. The evaluator instead calls us with one observation and expects at most
16 rows back. ProgramRunner turns one into the other: the program runs in its own thread; each request() hands it the
newest observation and returns the next chunk of <= CHUNK rows the program has produced. While the program computes
(perception, IK) the evaluator waits for the reply, i.e. simulated time is paused. The observation may be given lazily
(a zero-argument callable, used by the rehearsal runner so that it renders only when the program actually looks); the
callable is always evaluated on the driver's thread. When the program finishes or raises, every later request returns
a hold of the last commanded row (legal rows, never an exception to the evaluator). One runner per episode; nothing
survives a reset. No randomness, no external API.
"""
import queue
import threading
import time
import traceback

import numpy as np

CHUNK = 16


class _Ctx:
    def __init__(self, runner):
        self._r = runner

    def observe(self, images=True):
        """images=False (rax-t5): the caller needs no images; a lazy observation source (rehearsal) may then skip the
        render. A dict source (the tower-infer-v1 shim: the evaluator's observation) is returned as it is."""
        r = self._r
        if r._obs_cache is None or (images and 'images' not in r._obs_cache):
            if callable(r._obs_src):
                r._out.put(('need_obs', None if images else False))
                kind, obs = r._in.get()
                if kind == 'stop':
                    raise SystemExit('runner stopped')
                assert kind == 'obs_value'
                r._obs_cache = obs
            else:
                r._obs_cache = r._obs_src
            r.observations_read += 1
        return r._obs_cache

    def step(self, rows):
        rows = np.asarray(rows, np.float64)
        assert rows.ndim == 2 and rows.shape[1] == 16 and np.isfinite(rows).all(), 'program produced invalid rows'
        for i in range(0, len(rows), CHUNK):
            chunk = rows[i:i + CHUNK]
            self._r._out.put(('rows', chunk))
            kind, src = self._r._in.get()
            if kind == 'stop':
                raise SystemExit('runner stopped')
            assert kind == 'obs'
            self._r._obs_src, self._r._obs_cache = src, None
            self._r.executed += len(chunk)
            self._r.last_row = chunk[-1].copy()

    def last_command(self):
        return self._r.last_row.copy()

    @property
    def executed(self):
        return self._r.executed

    def log(self, **rec):
        rec['executed_rows'] = self._r.executed
        rec['t_wall'] = round(time.time() - self._r.t0, 3)
        self._r.records.append(rec)


class ProgramRunner:
    def __init__(self, main, wait_s=150.0):
        self.main, self.wait_s = main, wait_s
        self._in, self._out = queue.Queue(), queue.Queue()
        self._thread = None
        self._obs_src, self._obs_cache = None, None
        self.executed, self.last_row = 0, None
        self.records, self.result, self.error, self.finished = [], None, None, False
        self.observations_read, self.n_requests, self.hold_requests = 0, 0, 0
        self.t0 = time.time()

    def _run(self):
        try:
            self.result = self.main(_Ctx(self))
        except SystemExit:
            self.result = dict(ok=False, why='stopped')
        except Exception:  # noqa: BLE001  (fail-safe: the evaluator gets hold rows, the error is recorded)
            self.error = traceback.format_exc()[-4000:]
        self._out.put(('done', None))

    def _hold(self, kind):
        self.hold_requests += 1
        return np.repeat(self.last_row[None], CHUNK, 0), dict(kind=kind)

    def request(self, obs, current_row):
        """obs: the official observation of NOW (dict) or a zero-argument callable returning it (evaluated here, on the
        caller's thread, only if the program looks); current_row: measured state as a 16-column command (the hold before
        the program produced any row). Returns (rows [<=16, 16], info)."""
        self.n_requests += 1
        if self.last_row is None:
            self.last_row = np.asarray(current_row, np.float64).copy()
        if self.finished:
            return self._hold('hold_after_done')
        if self._thread is None:
            self._obs_src, self._obs_cache = obs, None
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            self._in.put(('obs', obs))
        deadline = time.time() + self.wait_s
        while True:
            try:
                kind, payload = self._out.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                self.error = (self.error or '') + f'program did not answer within {self.wait_s} s; holding'
                self.finished = True
                self._in.put(('stop', None))
                return self._hold('hold_timeout')
            if kind == 'need_obs':
                # payload False: the program needs no images (rax-t5); a callable source takes it as its argument
                val = (obs(payload) if payload is False else obs()) if callable(obs) else obs
                self._in.put(('obs_value', val))
                continue
            if kind == 'done':
                self.finished = True
                return self._hold('hold_after_done')
            return payload, dict(kind='program')

    def close(self):
        if self._thread is not None and self._thread.is_alive():
            self._in.put(('stop', None))
            self._thread.join(timeout=5)
