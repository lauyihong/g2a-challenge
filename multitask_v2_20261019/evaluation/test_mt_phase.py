"""CPU test (b) of comparison_mt/mt_phase.py on every prepared Task1-3 demonstration (numpy only, read only).

  b1  final counters per variant == the verified release counts (left/back: task1-2 2/2, task1-3 4/2, task2-2 1/1,
      task2-3 1/2, task3-2 0/2, task3-3 0/3) for EVERY episode; an independent uncapped re-count agrees (no cap truncation);
  b2  no future: row t of episode_features == features_after(actions[:t]) and is unchanged when every command at
      index >= t is replaced by adversarial values (gripper toggles, NaN-free garbage), for all event frames +-1 and
      10 random frames per episode;
  b3  serving replay (EpisodeHistory with step_index sync, random executed lengths 1..16 per chunk, the unexecuted
      rest of each returned chunk = garbage, resets between episodes on one history object) == training rows at every
      request; no anomalies; executed == step_index;
  b4  Task3-2: since and releases_back equal pi05_v3_phase.EventCounter (E1/E2 'events') step by step;
  b5  ranges: features in [-1, 1], row 0 = [-1, -1, -1], max since in the demos, feature value sets.
Usage: comparison/vendor/openpi/.venv/bin/python -B evaluation/mt_v2_20261019/test_mt_phase.py
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/nvme4/tower-challenge-training')
MT = ROOT / 'comparison_mt'
OUT = ROOT / 'evaluation/mt_v2_20261019/results'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ph = load('mt_phase', MT / 'mt_phase.py')
v3 = load('pi05_v3_phase', ROOT / 'pi05_v3_phase.py')
EXPECTED = {'task1-2_tower_transfer_2': (2, 2), 'task1-3_tower_transfer_3': (4, 2),
            'task2-2_cross_tower_transfer_2': (1, 1), 'task2-3_cross_tower_transfer_3': (1, 2),
            'task3-2_vertical_stacking_2': (0, 2), 'task3-3_vertical_stacking_3': (0, 3)}
protocol = json.loads((MT / 'data_protocol_mt.json').read_text())
rng = np.random.default_rng(20261019)
results, details = {}, {}


def check(name, cond, info=None):
    results[name] = bool(cond)
    if info is not None:
        details[name] = info
    print(('PASS ' if cond else 'FAIL ') + name + ('' if info is None else ' ' + json.dumps(info)), flush=True)


def garbage_like(a):
    """Adversarial future commands: arm joints random, both grippers toggling 0.0 / 0.1 every step."""
    g = rng.normal(size=a.shape).astype(np.float32)
    tog = np.where(np.arange(len(a)) % 2 == 0, 0.0, 0.1).astype(np.float32)
    for d in ph.GRIP_DIMS.values():
        g[:, d] = tog
    return g


t0 = time.time()
final_bad, cap_early, nofuture_bad, nofuture_checked, replay_bad, replay_requests = [], 0, [], 0, [], 0
v3_bad, max_since, n_eps, frames = [], 0, 0, 0
value_sets = {k: set() for k in ph.FEATURE_NAMES}
range_ok, row0_ok = True, True
history = ph.EpisodeHistory()           # ONE object for all episodes: resets come from step_index 0
for task in sorted(protocol['tasks']):
    for ep in protocol['tasks'][task]['episodes']:
        acts = np.load(MT / 'prepared' / task / ep / 'actions.npy')
        n = len(acts)
        n_eps += 1
        frames += n
        feats = ph.episode_features(acts)
        range_ok &= bool(np.all(np.abs(feats) <= 1) and feats.dtype == np.float32 and feats.shape == (n + 1, 3))
        row0_ok &= bool(np.all(feats[0] == -1))
        c = ph.EventCounters()
        raws = []
        for a in acts:
            c.push(a)
            raws.append(c.raw())
        rel = (raws[-1]['releases_left'], raws[-1]['releases_back'])
        if rel != EXPECTED[task]:
            final_bad.append([task, ep, rel])
        # independent reference (uncapped, written here): the caps never truncated a demonstration's count
        for arm, d in ph.GRIP_DIMS.items():
            g = acts[:, d].astype(np.float64)
            closed, opens = g[0] < 0.06, 0
            for x in g[1:]:
                if not closed and x < 0.05:
                    closed = True
                elif closed and x > 0.07:
                    closed, opens = False, opens + 1
            if opens != raws[-1]['releases_' + arm] or opens > ph.RELEASE_CAP[arm]:
                cap_early += 1
        max_since = max(max_since, max(r['since'] for r in raws))
        for j, k in enumerate(ph.FEATURE_NAMES):
            value_sets[k].update(np.unique(feats[:, j]).tolist())
        # b2: no future
        events = [i + 1 for i in range(1, n) if raws[i]['since'] == 0]       # rows right after an event command
        cand = {t for e in events for t in range(e - 1, e + 2) if 0 <= t <= n} | set(rng.integers(0, n + 1, 10).tolist())
        for t in sorted(cand):
            altered = acts.copy()
            altered[t:] = garbage_like(acts[t:])
            ok = (np.array_equal(ph.features_after(acts[:t]), feats[t])
                  and np.array_equal(ph.episode_features(altered)[t], feats[t]))
            nofuture_checked += 1
            if not ok:
                nofuture_bad.append([task, ep, int(t)])
        # b3: serving replay with random executed lengths; the rest of each returned chunk is garbage
        s = 0
        while s < n:
            history.sync(s)
            replay_requests += 1
            if not (np.array_equal(history.features(), feats[s]) and history.executed == s):
                replay_bad.append([task, ep, s])
                break
            k = int(rng.integers(1, 17))
            chunk = np.concatenate([acts[s:s + k], garbage_like(np.zeros((16, acts.shape[1]), np.float32))])[:16]
            history.returned(chunk[:, :16])                # the official track's 16 action dims
            s += min(k, n - s)
        history.sync(s)                                   # final sync after the last executed command
        if not (np.array_equal(history.features(), feats[n]) and history.executed == n):
            replay_bad.append([task, ep, 'end'])
        # b4: Task3-2 vs pi05_v3_phase.EventCounter (back gripper only, cap 2)
        if task == 'task3-2_vertical_stacking_2':
            ec = v3.EventCounter()
            for i, a in enumerate(acts):
                ec.push(a)
                if ec.since != raws[i]['since'] or ec.releases != min(raws[i]['releases_back'], v3.RELEASE_CAP):
                    v3_bad.append([ep, i])
                    break
check('b1_final_release_counts_all_episodes', not final_bad, {'episodes': n_eps, 'mismatches': final_bad[:5]})
check('b1_independent_uncapped_counts_equal_and_within_caps', cap_early == 0 and max_since < ph.EVENT_CAP,
      {'mismatches': cap_early, 'max_since_in_demos': max_since, 'event_cap': ph.EVENT_CAP})
check('b2_no_future_dependence', not nofuture_bad and nofuture_checked > 5000,
      {'frames_checked': nofuture_checked, 'failures': nofuture_bad[:5]})
check('b3_serving_replay_equals_training', not replay_bad and history.anomalies == 0,
      {'requests': replay_requests, 'episodes': n_eps, 'failures': replay_bad[:5], 'anomalies': history.anomalies})
check('b4_task3_2_equals_pi05_v3_phase_events', not v3_bad, {'failures': v3_bad[:5]})
check('b5_ranges_and_row0', range_ok and row0_ok,
      {'value_counts': {k: len(v) for k, v in value_sets.items()},
       'releases_left_values': sorted(value_sets['releases_left']),
       'releases_back_values': sorted(value_sets['releases_back'])})

# b6: EpisodeHistory edge cases (anomaly counting, repeated request, reset by step_index going back)
h = ph.EpisodeHistory()
a = np.zeros((16, 16), np.float32)
a[:, 7] = a[:, 15] = 0.1
h.sync(0); h.returned(a); h.sync(16)
ok_basic = h.executed == 16 and h.anomalies == 0
h.sync(16)                         # repeated request at the same step: nothing committed, pending dropped
ok_repeat = h.executed == 16 and h.anomalies == 0
h.sync(20)                         # later step without a returned chunk -> anomaly, nothing committed
ok_missing = h.executed == 16 and h.anomalies == 1
h.returned(a); h.sync(60)          # gap of 40 > 16 -> anomaly, only the chunk committed
ok_gap = h.executed == 32 and h.anomalies == 2
h.sync(5)                          # going back: new episode (step_index > 0 -> anomaly, history unknown)
ok_back = h.executed == 0 and h.anomalies == 3 and np.array_equal(h.features(), [-1, -1, -1])
check('b6_episode_history_edge_cases', ok_basic and ok_repeat and ok_missing and ok_gap and ok_back,
      {'basic': ok_basic, 'repeat': ok_repeat, 'missing_chunk': ok_missing, 'gap': ok_gap, 'back': ok_back})

summary = {'test': 'test_mt_phase', 'mt_phase_sha256': __import__('hashlib').sha256((MT / 'mt_phase.py').read_bytes()).hexdigest(),
           'episodes': n_eps, 'frames': frames, 'seconds': round(time.time() - t0, 1), 'results': results,
           'details': details, 'all_passed': all(results.values())}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'test_mt_phase.json').write_text(json.dumps(summary, indent=1))
print('SUMMARY', json.dumps({k: summary[k] for k in ('episodes', 'frames', 'seconds', 'all_passed')}), flush=True)
sys.exit(0 if summary['all_passed'] else 1)
