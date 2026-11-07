"""mt_phase-3 (2026-10-24, native 30 Hz Task5 model, user decision ~06:30Z): mt_phase-2 (t45_20261023/mt_phase2.py,
user-chosen for the 10 Hz T5 model on 2026-10-24 ~04:4xZ) with the SAME TIME semantics on the 30 Hz command stream:
every "step" / "command" below is ONE 30 Hz control command (1/30 s), so EVENT_CAP = 1800 steps (= 60 s, as the 600
10 Hz steps of mt_phase-2); VERSION = 'mt_phase-3'. Everything else is mt_phase-2 / mt_phase-1 unchanged: GRIP_DIMS, the
hysteresis thresholds (init closed < 0.06 m, close < 0.05 m, open > 0.07 m), RELEASE_CAP {left: 4, back: 3}, the three
features and their scaling (since / 1800 * 2 - 1, releases_left / 4 * 2 - 1, releases_back / 3 * 2 - 1).
Training (train_t45.py --rate 30 --phase-input events3): row t = features after the recorded 30 Hz commands 0..t-1.
Serving at 30 Hz: push every command the official worker executed (one per 1/30 s step). Demonstration facts (Task5 at
30 Hz, 2026-10-24, see N30_SPEC.md): longest stretch without an event < 1800, release counts at most left 2 / back 2,
so nothing saturates. A server must load THIS file for such a model (check_constants refuses mt_phase-1 / mt_phase-2).
The mt_phase-2 docstring follows (its "steps" are 10 Hz steps).
-----------------------------------------------------------------------------------------------------------------------
mt_phase-2 (PROPOSED 2026-10-23 for Task5, NOT approved): comparison_mt/mt_phase.py (mt_phase-1, sha256 4e799428...)
with exactly two differences: EVENT_CAP = 600 (60 s at 10 Hz) instead of 300, and VERSION = 'mt_phase-2'.
Reason (Gate A audit, AUDIT_T45.md): in Task5-3 the stretch from the grasp to the first release of each block (carry +
insertion) lasts ~381 steps, so mt_phase-1's since-counter saturates at 300 for the last ~8 s of every insertion;
Task5-2 reaches 284 (< 300, 16 steps margin). Release counts (max left 2 / back 2) stay within RELEASE_CAP 4 / 3, which is
unchanged. A server must load THIS file for a model trained with --phase-input events2 (check_constants refuses
mt_phase-1 constants). Text below is mt_phase-1's docstring, unchanged except where it says 300 (now 600).
-----------------------------------------------------------------------------------------------------------------------
Multi-arm gripper-event counters for the multi-task pi0.5 policy (Task1-3, 2026-10-19).

Generalises pi05_v3_phase.EventCounter ('events', used by E1/E2 on Task3-2) from the back gripper to both grippers.
Computed ONLY from gripper commands the policy itself has already had executed:
  * training (train_mt_v2.py --phase-input events): the recorded demonstration commands BEFORE the observation frame
    (row t of episode_features(actions) = counters after actions[0..t-1]; row 0 = nothing executed yet);
  * serving: the commands this connection returned and the simulator executed since the last reset, committed by
    EpisodeHistory.sync(step_index) (the official worker reports how many control steps have run).
No simulator state, demonstration files, scene identity, task id, timing constant or pose is read. Identical command
streams give identical features in both modes (same EventCounters.push arithmetic). numpy only, so a server can
import this file as is.

Exact feature definition (FEATURE_NAMES, appended after the 18 normalised state values, then tokenised with them):
  command      a control command of >= 16 values; only GRIP_DIMS = {left: 7, back: 15} are read: the commanded full
               gripper opening width in metres (float64 arithmetic).
  arm state    per arm, set by the FIRST executed command: closed iff width < INIT_CLOSED_BELOW (0.06 m); afterwards
               hysteresis: open -> closed when width < CLOSE_BELOW (0.05 m), closed -> open when width > OPEN_ABOVE
               (0.07 m); widths inside [0.05, 0.07] never change the state.
  event        a state change of either arm at an executed command (the first command is never an event).
  since        executed commands since the last event on EITHER arm, or since the first executed command if there
               was none: 0 before any command and at the first command, then +1 per command without an event, reset
               to 0 at a command with an event; capped at EVENT_CAP = 600 (60 s at 10 Hz; mt_phase-1: 300).
  releases_a   closed -> open events of arm a, capped at RELEASE_CAP = {left: 4, back: 3}.
  features     float32 [since / 300 * 2 - 1, releases_left / 4 * 2 - 1, releases_back / 3 * 2 - 1], each in [-1, 1]
               (the scaling of pi05_v3_phase: there releases - 1 = releases / 2 * 2 - 1 with cap 2); row 0 = [-1,-1,-1].
Demonstration facts (comparison_mt/prepared, verified 2026-10-19 with exactly this rule): final releases left/back per
episode task1-2 2/2, task1-3 4/2, task2-2 1/1, task2-3 1/2, task3-2 0/2, task3-3 0/3 (the caps are the largest
counts, so no demonstration saturates a cap before its end); longest stretch without an event 199 steps (< 300); 87-104
steps from the last event to the end of every demonstration.
On Task3-2 (left gripper constant 0.1 m) since and releases_back equal pi05_v3_phase.EventCounter's since / releases
(cap 2) step by step; only the scaling of releases_back differs (/3 instead of /2).
"""
import numpy as np

GRIP_DIMS = {'left': 7, 'back': 15}
ARMS = ('left', 'back')
INIT_CLOSED_BELOW = 0.06                 # m; pi05_v3_phase.OPEN, used only for the first command
CLOSE_BELOW, OPEN_ABOVE = 0.05, 0.07     # m; pi05_v3_phase.CLOSE_BELOW / OPEN_ABOVE
RELEASE_CAP = {'left': 4, 'back': 3}
EVENT_CAP = 1800                         # 30 Hz steps = 60 s; mt_phase-3 (mt_phase-2: 600 at 10 Hz; mt_phase-1: 300)
FEATURES = 3
FEATURE_NAMES = ('since_last_gripper_event', 'releases_left', 'releases_back')
VERSION = 'mt_phase-3'


def constants():
    """Recorded in a run's config; a server must refuse a run whose recorded constants differ from this module's."""
    return dict(VERSION=VERSION, GRIP_DIMS=dict(GRIP_DIMS), INIT_CLOSED_BELOW=INIT_CLOSED_BELOW,
                CLOSE_BELOW=CLOSE_BELOW, OPEN_ABOVE=OPEN_ABOVE, RELEASE_CAP=dict(RELEASE_CAP), EVENT_CAP=EVENT_CAP,
                FEATURES=FEATURES, FEATURE_NAMES=list(FEATURE_NAMES))


def check_constants(recorded):
    """Raise if a run's recorded constants (config.json 'phase_constants') differ from this module's."""
    mine = constants()
    if recorded != mine:
        raise ValueError(f'mt_phase constants differ: run {recorded} != module {mine}')


class EventCounters:
    """Both arms' hysteresis state, release counts and the shared steps-since-last-event clock."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.closed = None                      # {arm: bool} after the first command
        self.releases = {a: 0 for a in ARMS}
        self.since = 0
        self.pushed = 0

    def push(self, command):
        c = np.asarray(command, dtype=np.float64).reshape(-1)
        width = {a: float(c[GRIP_DIMS[a]]) for a in ARMS}
        self.pushed += 1
        if self.closed is None:
            self.closed = {a: width[a] < INIT_CLOSED_BELOW for a in ARMS}
            self.since = 0
            return
        event = False
        for a in ARMS:
            if not self.closed[a] and width[a] < CLOSE_BELOW:
                self.closed[a], event = True, True
            elif self.closed[a] and width[a] > OPEN_ABOVE:
                self.closed[a], event = False, True
                self.releases[a] = min(self.releases[a] + 1, RELEASE_CAP[a])
        self.since = 0 if event else min(self.since + 1, EVENT_CAP)

    def features(self):
        return np.array([self.since / EVENT_CAP * 2 - 1,
                         self.releases['left'] / RELEASE_CAP['left'] * 2 - 1,
                         self.releases['back'] / RELEASE_CAP['back'] * 2 - 1], dtype=np.float32)

    def raw(self):
        """Unscaled counters (for logs and tests)."""
        return {'since': self.since, 'releases_left': self.releases['left'],
                'releases_back': self.releases['back'], 'pushed': self.pushed,
                'closed': None if self.closed is None else dict(self.closed)}


def episode_features(actions):
    """Training: row t = features after the recorded commands actions[0..t-1] (row 0: nothing executed yet).
    actions [n, >=16] -> float32 [n + 1, FEATURES]. Row t never depends on actions[t:]."""
    counter = EventCounters()
    out = np.empty((len(actions) + 1, FEATURES), np.float32)
    out[0] = counter.features()
    for t, a in enumerate(actions):
        counter.push(a)
        out[t + 1] = counter.features()
    return out


def features_after(commands):
    """Features after exactly these executed commands (reference implementation for tests)."""
    counter = EventCounters()
    for a in commands:
        counter.push(a)
    return counter.features()


class EpisodeHistory:
    """Serving: commands one connection returned and the simulator executed since the last reset.

    Per inference request: sync(obs['step_index']) BEFORE features(), then returned(<the chunk sent back, after any
    clipping>). sync commits the first (step_index - previous step_index) commands of the previously returned chunk:
    exactly the commands the worker executed. step_index 0, or a step_index below the previous one, starts a new
    episode. Same rule as pi05_v3_phase.EpisodeHistory, plus anomaly counting:
      * a gap larger than the returned chunk (only the chunk is committed),
      * a request at a later step with no returned chunk recorded (nothing committed),
      * a first request of an episode at step_index > 0 (the commands before it are unknown).
    After every sync, executed == step_index unless an anomaly was counted for this episode."""

    def __init__(self):
        self.counter = EventCounters()
        self.anomalies = 0
        self.reset()

    def reset(self):
        self.counter.reset()
        self.pending, self.last_step, self.executed, self.last_command = None, None, 0, None

    def sync(self, step_index):
        step_index = int(step_index)
        if step_index < 0:
            raise ValueError(f'step_index {step_index} < 0')
        if self.last_step is None or step_index == 0 or step_index < self.last_step:
            if self.last_step is not None:
                self.reset()
            if step_index != 0:
                self.anomalies += 1
        elif step_index > self.last_step:
            n = step_index - self.last_step
            if self.pending is None:
                self.anomalies += 1
                n = 0
            elif n > len(self.pending):
                self.anomalies += 1
                n = len(self.pending)
            for a in (self.pending[:n] if n else ()):
                self.counter.push(a)
                self.last_command = np.array(a, dtype=np.float32)
            self.executed += n
        self.pending, self.last_step = None, step_index

    def returned(self, actions):
        self.pending = np.array(actions, dtype=np.float32, copy=True)

    def features(self):
        return self.counter.features()
