"""mt_phase-t4s1 (2026-10-26, Task4 native 30 Hz model, user decision: plan A "push-stroke counter"; t4-discussion-20261025).

Why: Task4 only pushes, the grippers stay closed for the whole episode, so the gripper-event counters of mt_phase-1/2/3
never change and the T4 model was trained with no phase input. In closed loop it lost track of which push comes next
(4-2: after push 1 it jumped to the pose after push 2; eval_latest_20261025/t4/RESULTS_T4.md). This module replaces the
gripper events by completed PUSH STROKES of each arm, computed ONLY from the joint commands the policy itself has already
had executed (AGENTS.md exception, item 3: quantities computed from the policy's own command history):
  * training (train_t45.py / train_t45_torch.py --phase-input strokes): row t of episode_features(actions) = counters
    after the recorded demonstration commands actions[0..t-1] (row 0 = nothing executed yet);
  * serving: the commands this connection returned and the simulator executed since the last reset, committed by
    EpisodeHistory.sync(step_index) (same rule as mt_phase-3).
No simulator state, demonstration file, scene identity, block pose, timing constant or task id is read at run time.
Identical command streams give identical features in both modes (the same StrokeCounters.push arithmetic). numpy only.

Exact feature definition (FEATURE_NAMES, appended after the 18 normalised state values, then tokenised with them):
  command      a control command of >= 16 values; only JOINT_COLS = {left: 0..6, back: 8..14} are read (commanded arm
               joint angles, rad, float64 arithmetic). Lifters (dims 16, 17) and grippers are not read.
  tool point   forward kinematics of the commanded joints with the fixed robot-model chains kin_t4/nero_{arm}_chain.json
               (exported from the official station model; sha256 pinned in CHAIN_SHA256), tool = gripper centre.
  u_a          the tool point projected on the arm's push axis PUSH_AXIS (world frame, m): left +x, back +y.
  arm state    per arm 'idle' or 'out'. The FIRST executed command sets idle and anchor = u. Then per command:
               idle: anchor = min(anchor, u); if u - anchor > ADVANCE_M (0.12 m): state out, peak = u.
               out:  peak = max(peak, u); if peak - u > RETURN_M (0.12 m): one completed stroke of this arm, state
                     idle, anchor = u.
  event        a completed stroke of either arm at an executed command (the first command is never an event).
  since        executed commands since the last event on EITHER arm, or since the first executed command if there was
               none: 0 before any command and at the first command, then +1 per command without an event, reset to 0
               at a command with an event; capped at EVENT_CAP = 1800 (30 Hz steps = 60 s, as mt_phase-3).
  strokes_a    completed strokes of arm a, capped at STROKE_CAP = {left: 6, back: 3} (the largest per-arm counts of the
               Task4 demonstrations: 4-3 has 6 left and 3 back pushes, 4-2 3 and 3).
  features     float32 [since / 1800 * 2 - 1, strokes_left / 6 * 2 - 1, strokes_back / 3 * 2 - 1], each in [-1, 1];
               row 0 = [-1, -1, -1]. Feature 0 == -1 marks "right after an event", as in mt_phase.
Demonstration facts behind the constants (train split, 2026-10-26 exploration of 2 demos per variant; the offline gate
gate_strokes_t4.py checks every train and validation demo): each push is one arm moving its commanded tool point 225-250
mm along its push axis and back to the same point (the other arm still); 4-2 = back x3 then left x3, 4-3 = left x3, back
x3, left x3. ADVANCE_M and RETURN_M are about half the shortest stroke.
GRIP_DIMS / ARMS exist only so that train_t45.phase_parity (which reports the gripper width range) runs unchanged.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ('left', 'back')
JOINT_COLS = {'left': slice(0, 7), 'back': slice(8, 15)}
GRIP_DIMS = {'left': 7, 'back': 15}                      # reporting only (train_t45.phase_parity); never read here
CHAIN_FILES = {a: HERE / 'kin_t4' / f'nero_{a}_chain.json' for a in ARMS}
CHAIN_SHA256 = {'left': '6a9d8cf809647eaefd340c38c5ce731f4baaf517eb7bee31bc5c8138de35ac1e',
                'back': '43e89c41e18b730646ec76270e3d4be445bdda02c05f23b830104d6fd55bb17c'}
PUSH_AXIS = {'left': (1.0, 0.0, 0.0), 'back': (0.0, 1.0, 0.0)}
ADVANCE_M, RETURN_M = 0.12, 0.12
STROKE_CAP = {'left': 6, 'back': 3}
EVENT_CAP = 1800                                         # 30 Hz steps = 60 s (mt_phase-3)
FEATURES = 3
FEATURE_NAMES = ('since_last_stroke', 'strokes_left', 'strokes_back')
VERSION = 'mt_phase-t4s1'


def constants():
    """Recorded in a run's config; a server must refuse a run whose recorded constants differ from this module's."""
    return dict(VERSION=VERSION, JOINT_COLS={a: [s.start, s.stop] for a, s in JOINT_COLS.items()},
                CHAIN_SHA256=dict(CHAIN_SHA256), PUSH_AXIS={a: list(v) for a, v in PUSH_AXIS.items()},
                ADVANCE_M=ADVANCE_M, RETURN_M=RETURN_M, STROKE_CAP=dict(STROKE_CAP), EVENT_CAP=EVENT_CAP,
                FEATURES=FEATURES, FEATURE_NAMES=list(FEATURE_NAMES))


def check_constants(recorded):
    """Raise if a run's recorded constants (config.json 'phase_constants') differ from this module's."""
    mine = constants()
    if recorded != mine:
        raise ValueError(f'mt_phase constants differ: run {recorded} != module {mine}')


def _quat_wxyz_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Chain:
    """Batched forward kinematics of one arm (same arithmetic as rax_policy_20261024/program/kin2.Arm.fk)."""

    def __init__(self, arm):
        raw = CHAIN_FILES[arm].read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != CHAIN_SHA256[arm]:
            raise ValueError(f'{CHAIN_FILES[arm]}: sha256 {sha} != pinned {CHAIN_SHA256[arm]}')
        d = json.loads(raw)
        assert d['meta']['side'] == arm
        self.base_R, self.base_p = np.array(d['base_world']['R'], float), np.array(d['base_world']['p'], float)
        self.links = [dict(pos=np.array(L['pos'], float), R=_quat_wxyz_to_mat(L['quat']),
                           axis=None if L.get('axis') is None else np.array(L['axis'], float) / np.linalg.norm(L['axis']),
                           jnt_pos=None if L.get('axis') is None else np.array(L['jnt_pos'], float),
                           qpos0=None if L.get('axis') is None else float(L['qpos0'])) for L in d['links']]
        assert sum(L['axis'] is not None for L in self.links) == 7
        self.gc = np.array(d['tool']['gc_in_gripper_base'], float)

    def tool(self, q7):
        """q7 [..., 7] (rad) -> tool point [..., 3] (world, m)."""
        q7 = np.asarray(q7, np.float64)
        lead = q7.shape[:-1]
        R = np.broadcast_to(self.base_R, lead + (3, 3)).copy()
        p = np.broadcast_to(self.base_p, lead + (3,)).copy()
        j = 0
        for L in self.links:
            p = p + np.einsum('...ij,j->...i', R, L['pos'])
            R = R @ L['R']
            if L['axis'] is not None:
                k = L['axis']
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                a = (q7[..., j] - L['qpos0'])[..., None, None]
                Rj = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
                jp = L['jnt_pos']
                p = p + np.einsum('...ij,...j->...i', R, jp - np.einsum('...ij,j->...i', Rj, jp))
                R = R @ Rj
                j += 1
        return p + np.einsum('...ij,j->...i', R, self.gc)


_CHAINS = None


def chains():
    global _CHAINS
    if _CHAINS is None:
        _CHAINS = {a: Chain(a) for a in ARMS}
    return _CHAINS


def axis_positions(commands):
    """commands [n, >=16] -> {arm: u [n]}: the commanded tool point on the arm's push axis (m)."""
    c = np.asarray(commands, np.float64).reshape(-1, np.shape(commands)[-1])
    return {a: chains()[a].tool(c[:, JOINT_COLS[a]]) @ np.asarray(PUSH_AXIS[a]) for a in ARMS}


class StrokeCounters:
    """Both arms' idle/out state, anchors, peaks, stroke counts and the shared steps-since-last-event clock."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.out = None                         # {arm: bool} after the first command
        self.anchor, self.peak = {}, {}
        self.strokes = {a: 0 for a in ARMS}
        self.since = 0
        self.pushed = 0
        self.last_events = []                   # arms that completed a stroke at the last pushed command

    def push_u(self, u):
        """One executed command, given as its push-axis positions {arm: float} (axis_positions of that command)."""
        self.pushed += 1
        self.last_events = []
        if self.out is None:
            self.out = {a: False for a in ARMS}
            self.anchor = {a: float(u[a]) for a in ARMS}
            self.peak = {a: float(u[a]) for a in ARMS}
            self.since = 0
            return
        for a in ARMS:
            x = float(u[a])
            if not self.out[a]:
                self.anchor[a] = min(self.anchor[a], x)
                if x - self.anchor[a] > ADVANCE_M:
                    self.out[a], self.peak[a] = True, x
            else:
                self.peak[a] = max(self.peak[a], x)
                if self.peak[a] - x > RETURN_M:
                    self.out[a], self.anchor[a] = False, x
                    self.strokes[a] = min(self.strokes[a] + 1, STROKE_CAP[a])
                    self.last_events.append(a)
        self.since = 0 if self.last_events else min(self.since + 1, EVENT_CAP)

    def push(self, command):
        u = axis_positions(np.asarray(command, np.float64).reshape(1, -1))
        self.push_u({a: u[a][0] for a in ARMS})

    def features(self):
        return np.array([self.since / EVENT_CAP * 2 - 1,
                         self.strokes['left'] / STROKE_CAP['left'] * 2 - 1,
                         self.strokes['back'] / STROKE_CAP['back'] * 2 - 1], dtype=np.float32)

    def raw(self):
        """Unscaled counters (for logs and tests)."""
        return {'since': self.since, 'strokes_left': self.strokes['left'], 'strokes_back': self.strokes['back'],
                'pushed': self.pushed, 'out': None if self.out is None else dict(self.out)}


def episode_features(actions, events=None):
    """Training: row t = features after the recorded commands actions[0..t-1] (row 0: nothing executed yet).
    actions [n, >=16] -> float32 [n + 1, FEATURES]. Row t never depends on actions[t:]. If events is a list, the
    (command index, arm) of every completed stroke is appended to it (for the offline gate)."""
    u = axis_positions(actions)
    counter = StrokeCounters()
    out = np.empty((len(actions) + 1, FEATURES), np.float32)
    out[0] = counter.features()
    for t in range(len(actions)):
        counter.push_u({a: u[a][t] for a in ARMS})
        out[t + 1] = counter.features()
        if events is not None:
            events.extend((t, a) for a in counter.last_events)
    return out


def features_after(commands):
    """Features after exactly these executed commands (reference implementation for tests: one command at a time)."""
    counter = StrokeCounters()
    for a in commands:
        counter.push(a)
    return counter.features()


class EpisodeHistory:
    """Serving: commands one connection returned and the simulator executed since the last reset.

    Same rule as mt_phase-3's EpisodeHistory (only the counter differs). Per inference request: sync(obs['step_index'])
    BEFORE features(), then returned(<the chunk sent back, after any clipping>). sync commits the first
    (step_index - previous step_index) commands of the previously returned chunk: exactly the commands the worker
    executed. step_index 0, or a step_index below the previous one, starts a new episode. Anomalies counted:
      * a gap larger than the returned chunk (only the chunk is committed),
      * a request at a later step with no returned chunk recorded (nothing committed),
      * a first request of an episode at step_index > 0 (the commands before it are unknown).
    After every sync, executed == step_index unless an anomaly was counted for this episode."""

    def __init__(self):
        self.counter = StrokeCounters()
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
