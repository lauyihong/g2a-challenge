"""Round-3 final checks (2026-10-14). CPU, read-only, local proxy only.

1. Fisher exact tests (one-sided) on the local 15 mm task success of the final parameters, seeds 0 and 42-53
   (91 calibrated rollouts per model): each G seed against A and against S43, pooled G against pooled A+S43.
2. Counters the G models actually saw in closed loop, recomputed from their executed commands with the same code
   (pi05_v3_phase.episode_features, 'events'): 'since' at the request containing each release versus the
   training demonstrations, release count at the end of each rollout.
"""
import sys
import json
import glob
import pathlib
import numpy as np
from math import comb
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import episode_features, EVENT_CAP, OPEN

P = pathlib.Path(__file__).resolve().parent
S = json.loads((P / 'round3_summary.json').read_text())['models']


def fisher_greater(a, n1, c, n2):
    """P(X >= a) for the first group's successes under the hypergeometric null (one-sided Fisher)."""
    k, n = a + c, n1 + n2
    return sum(comb(k, x) * comb(n - k, n1 - x) for x in range(a, min(k, n1) + 1)) / comb(n, n1)


def succ(tag):
    m = S[tag]['all']
    return m['15mm']['task_success'], m['rollouts']


A, S43 = succ('pi05v2_A_long_s42_20261013__final'), succ('pi05v3_S43_long_s43_20261014__final')
out = {'counts': {t: succ(t) for t in S if S[t]['all'] and t.endswith('__final')}}
tests = {}
for g in ('pi05v3_G_events_s42_20261014__final', 'pi05v3_G_events_s43_20261014__final'):
    G = succ(g)
    tests[f'{g} > A'] = fisher_greater(G[0], G[1], A[0], A[1])
    tests[f'{g} > S43'] = fisher_greater(G[0], G[1], S43[0], S43[1])
G1, G2 = succ('pi05v3_G_events_s42_20261014__final'), succ('pi05v3_G_events_s43_20261014__final')
tests['pooled G > pooled A+S43'] = fisher_greater(G1[0] + G2[0], G1[1] + G2[1], A[0] + S43[0], A[1] + S43[1])
out['one_sided_fisher_p'] = {k: round(v, 6) for k, v in tests.items()}
out['note'] = ('rollouts share 7 scenes x 13 seeds, so they are clustered; the p-values are optimistic. Training seeds per recipe: '
               'A-recipe 2 (A, S43), G 2 (G42, G43).')

q = dict(np.load(B / 'comparison/runs/pi05v2_A_long_s42_20261013/pi_normalization.npz'))
demo = []
for ep in json.loads((B / 'comparison/data_protocol.json').read_text())['split']['train']:
    a = np.load(B / 'comparison/prepared' / ep / 'actions.npy')[:, :16]
    f = episode_features(a, q['action_scale'], 'events')
    for i in range(1, len(a)):
        if a[i - 1, 15] < OPEN <= a[i, 15]:
            demo.append((f[i, 0] + 1) / 2 * EVENT_CAP)
seen = {}
for g in ('pi05v3_G_events_s42_20261014__final', 'pi05v3_G_events_s43_20261014__final'):
    at_release, end_releases = [], []
    for path in glob.glob(str(P / 'closed_loop' / g / 'calibrated' / 's*' / '*' / 'requests.json')):
        req = json.load(open(path))
        cmds = np.concatenate([np.asarray(r['action_chunk'], dtype=float)[:, :16] for r in req])
        f = episode_features(cmds, q['action_scale'], 'events')
        for i in range(1, len(cmds)):
            if cmds[i - 1, 15] < OPEN <= cmds[i, 15]:
                t0 = i - i % 16          # the request whose chunk contains this release
                at_release.append((f[t0, 0] + 1) / 2 * EVENT_CAP)
        end_releases.append(int(round(f[-1, 1] + 1)))
    seen[g] = dict(since_at_release_request_p10_p50_p90=np.round(np.percentile(at_release, [10, 50, 90]), 1).tolist(),
                   releases_at_end={str(k): end_releases.count(k) for k in sorted(set(end_releases))})
out['counters_in_closed_loop'] = dict(demo_since_at_release_p10_p50_p90=np.round(np.percentile(demo, [10, 50, 90]), 1).tolist(),
                                      models=seen,
                                      note='closed loop sees the counter at the request before the release (up to 15 steps earlier than the release itself)')
(P / 'round3_checks.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
