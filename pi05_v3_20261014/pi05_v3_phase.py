"""Per-episode phase counters and the release-while-moving check (2026-10-14, round 3).

Everything here is computed only from back-arm commands the policy itself has already had executed:
during training from the recorded demonstration commands before the current frame, at inference from the
commands this connection returned since the last reset. No simulator state, demonstration files, scene
identity, timing constants or task-specific poses are read. Training, local evaluation and the public
server import this one file, so the three use the same arithmetic.

still     consecutive executed steps whose 7 back-arm joint commands each changed by less than half a state
          token (0.5/128 of the run's action normalization scale) from the previous command; capped at 40 (4 s).
releases  how many times the back-gripper command crossed from below 60 mm to 60 mm or more; capped at 2.
Model features (appended after the 18 normalized state values): [still / 40 * 2 - 1, releases - 1].
"""
import numpy as np

OPEN = 0.06          # m; the gripper threshold used by every Task3-2 analysis in this project
STILL_CAP = 40
RELEASE_CAP = 2
STILL_TOKENS = 0.5
ARM = slice(8, 15)
GRIP = 15
FEATURES = 2


def still_threshold(action_scale):
    return np.asarray(action_scale, dtype=np.float64)[ARM] * STILL_TOKENS / 128


class PhaseCounter:
    def __init__(self, action_scale):
        self.threshold = still_threshold(action_scale)
        self.reset()

    def reset(self):
        self.prev, self.still, self.releases = None, 0, 0

    def push(self, command):
        a = np.asarray(command, dtype=np.float64)
        if self.prev is not None:
            moving = bool((np.abs(a[ARM] - self.prev[ARM]) >= self.threshold).any())
            self.still = 0 if moving else min(self.still + 1, STILL_CAP)
            if self.prev[GRIP] < OPEN <= a[GRIP]:
                self.releases = min(self.releases + 1, RELEASE_CAP)
        self.prev = a

    def features(self):
        return np.array([self.still / STILL_CAP * 2 - 1, self.releases - 1], dtype=np.float32)


CLOSE_BELOW, OPEN_ABOVE = 0.05, 0.07   # m; hysteresis on the back-gripper command for the event counters
EVENT_CAP = 300                         # steps (30 s); above every close/open interval of the training demonstrations


class EventCounter:
    """'events' mode (replaces 'counters', whose still count cannot accumulate on model commands at inference).

    since     executed steps since the last back-gripper event (closed: command below 50 mm after being open;
              opened: command above 70 mm after being closed), or since the episode start; capped at 300.
    releases  closed -> opened events, capped at 2.
    Gripper commands are bimodal, so neither feature depends on the small step-to-step jitter of the arm commands.
    Features: [since / 300 * 2 - 1, releases - 1].
    """
    def __init__(self, action_scale=None):
        self.reset()

    def reset(self):
        self.closed, self.since, self.releases = None, 0, 0

    def push(self, command):
        g = float(np.asarray(command, dtype=np.float64)[GRIP])
        if self.closed is None:
            self.closed = g < OPEN
            self.since = 0
            return
        event = False
        if not self.closed and g < CLOSE_BELOW:
            self.closed, event = True, True
        elif self.closed and g > OPEN_ABOVE:
            self.closed, event = False, True
            self.releases = min(self.releases + 1, RELEASE_CAP)
        self.since = 0 if event else min(self.since + 1, EVENT_CAP)

    def features(self):
        return np.array([self.since / EVENT_CAP * 2 - 1, self.releases - 1], dtype=np.float32)


COUNTERS = {'counters': PhaseCounter, 'events': EventCounter}


def constants():
    """Recorded in a run's config; V3Predictor refuses to serve a run whose constants differ from this module's."""
    return dict(OPEN=OPEN, STILL_CAP=STILL_CAP, RELEASE_CAP=RELEASE_CAP, STILL_TOKENS=STILL_TOKENS,
                CLOSE_BELOW=CLOSE_BELOW, OPEN_ABOVE=OPEN_ABOVE, EVENT_CAP=EVENT_CAP, FEATURES=FEATURES)


def episode_features(actions, action_scale, mode='counters'):
    """Row t = features after the commands 0..t-1 were executed (row 0: nothing executed yet). Shape [len+1, 2]."""
    counter = COUNTERS[mode](action_scale)
    out = np.empty((len(actions) + 1, FEATURES), np.float32)
    out[0] = counter.features()
    for t, a in enumerate(actions):
        counter.push(a)
        out[t + 1] = counter.features()
    return out


def release_motion(history, chunk, window=10):
    """First opening command in a candidate chunk and the back-arm motion just before it.

    history: executed commands before the chunk ([n, >=16], may be empty); chunk: [16, >=16].
    Returns (k, motion): k = index in the chunk of the first command that crosses to open (None if the chunk does
    not open the gripper); motion = largest per-step change of any back-arm joint (rad) over the `window` steps
    ending at that command (fewer at the start of an episode), leaving out the step from the last history command
    into the chunk's first command: at inference that step is the jump between two separately sampled chunks,
    which the recorded demonstrations do not contain (so it is left out there too, by the same rule).
    """
    chunk = np.asarray(chunk, dtype=np.float64)
    history = np.asarray(history, dtype=np.float64).reshape(-1, chunk.shape[1])[-window:]
    seq = np.concatenate([history, chunk])
    off = len(history)
    for k in range(len(chunk)):
        i = off + k
        if i == 0 or not seq[i - 1, GRIP] < OPEN <= seq[i, GRIP]:
            continue
        lo = max(1, i - window + 1)
        steps = np.abs(np.diff(seq[lo - 1:i + 1, ARM], axis=0)).max(1)   # row m: transition (lo-1+m) -> (lo+m)
        if off > 0 and 0 <= off - lo < len(steps):
            steps[off - lo] = 0.0
        return k, float(steps.max())
    return None, 0.0


def acceptable(history, chunk, threshold, window=10):
    """(accepted, opens): a chunk is rejected only if it opens the gripper after more than `threshold` arm motion."""
    k, motion = release_motion(history, chunk, window)
    return k is None or motion <= threshold, k is not None


def medoid_index(chunks):
    """Index of the sample closest to the samples' mean (equivalently, least total squared distance to the others).

    Distance over the 16-step back-arm joint commands (rad) and the back-gripper command (m, x10). Deterministic;
    ties go to the lower index, so with identical samples it returns 0.
    """
    c = np.asarray(chunks, dtype=np.float64)
    x = np.concatenate([c[:, :, ARM].reshape(len(c), -1), c[:, :, GRIP] * 10], axis=1)
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
    return int(np.argmin(d.sum(1)))


class EpisodeHistory:
    """Commands one connection returned and the simulator executed since the last reset.

    sync(step_index) is called at every inference request before predicting: the official worker reports how many
    control steps have run, so exactly that many commands of the previously returned chunk are committed.
    """
    def __init__(self, action_scale, mode='counters'):
        self.counter = COUNTERS[mode](action_scale)
        self.reset()

    def reset(self):
        self.counter.reset()
        self.executed, self.pending, self.last_step, self.anomalies = [], None, None, 0

    def sync(self, step_index):
        if step_index == 0 or (self.last_step is not None and step_index < self.last_step):
            if self.last_step is not None:
                self.reset()
        elif self.pending is not None:
            n = step_index - self.last_step
            if n > len(self.pending):
                self.anomalies += 1
                n = len(self.pending)
            for a in self.pending[:n]:
                self.counter.push(a)
                self.executed.append(np.asarray(a, dtype=np.float32))
            self.executed = self.executed[-64:]
        self.pending, self.last_step = None, step_index

    def returned(self, actions):
        self.pending = np.asarray(actions, dtype=np.float32).copy()

    def features(self):
        return self.counter.features()

    def recent(self, n=10):
        return np.asarray(self.executed[-n:], dtype=np.float64).reshape(-1, 16) if self.executed else np.zeros((0, 16))
