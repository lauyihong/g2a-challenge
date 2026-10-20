"""D0 self-tests (CPU, simulation venv). usage: d0_selftest.py [--labels labels/d0_labels_v1.npz] [--dumps dumps/*.npz]

1. Split guard: every test-split episode is refused by Split.allowed/hdf5/prepared before any path is opened;
   an unknown episode is refused too.
2. Labels and dumps: the recorded opened-episode lists contain no test episode; label rows reference train/validation only.
3. Estimator: on synthetic pairs with known slopes (y = 0.7 * d_src + 0.2 * d_tcp + noise) the through-origin g, the
   partial coefficients and the two-way cluster bootstrap CI behave as intended; NaN for draws without data.
4. Post-convergence guard: d0_labels.parse_windows refuses windows that reach converged frames.
Prints SELFTEST_PASS / SELFTEST_FAIL per check and exits non-zero on any failure.
"""
import sys
import json
import argparse
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from d0_common import HERE, Split, PROTOCOL

ap = argparse.ArgumentParser()
ap.add_argument('--labels', default=str(HERE / 'labels/d0_labels_v1.npz'))
ap.add_argument('--dumps', nargs='*', default=[])
args = ap.parse_args()
fails = 0


def check(name, ok, detail=''):
    global fails
    print('SELFTEST_PASS' if ok else 'SELFTEST_FAIL', name, detail, flush=True)
    fails += not ok


# 1. split guard
s = Split()
test_eps = json.loads(PROTOCOL.read_text())['split']['test']
refused = 0
for e in test_eps:
    for fn in (s.allowed, s.hdf5, s.prepared):
        try:
            fn(e)
        except PermissionError:
            refused += 1
check('split_guard_refuses_test', refused == 3 * len(test_eps) and not s.opened, f'{refused}/{3 * len(test_eps)} refusals, opened={s.opened}')
try:
    s.allowed('episode_999999_unknown')
    check('split_guard_refuses_unknown', False)
except PermissionError:
    check('split_guard_refuses_unknown', True)
check('train_ref_subset_in_train', set(s.episode_set('train_ref')) <= set(s.train) and len(s.episode_set('train_ref')) == 8,
      str([e[8:14] for e in s.episode_set('train_ref')]))

# 2. labels / dumps
z = np.load(args.labels)
meta = json.loads(pathlib.Path(args.labels).with_suffix('.json').read_text())
eps = [str(e) for e in z['episodes']]
check('labels_no_test', not (set(eps) & set(test_eps)) and not (set(meta['opened_episodes']) & set(test_eps)),
      f"{len(eps)} label episodes, {len(meta['opened_episodes'])} opened")
check('labels_windows_pre_convergence', not any(w['post_convergence'] for w in meta['windows']), str([(w['label'], w['lo'], w['hi']) for w in meta['windows']]))
for dp in args.dumps:
    dm = json.loads(pathlib.Path(dp).with_suffix('.json').read_text())
    used = set(sum(dm['sets'].values(), []))
    ok = not (used & set(test_eps)) and not (set(dm['opened_episodes']) & set(test_eps))
    if 'validation' in dm['sets']:
        ok = ok and set(dm['sets']['validation']) == set(s.validation)
    if 'train_ref' in dm['sets']:
        ok = ok and set(dm['sets']['train_ref']) <= set(s.train)
    check(f'dump_no_test:{pathlib.Path(dp).name}', ok, f"opened {len(dm['opened_episodes'])}")

# 3. estimator on synthetic data
import d0_analyze as A   # noqa: E402  (loads the MuJoCo proxy model; not used here)
rng = np.random.default_rng(0)
n = 7
G = A.Group(n, 3)
raw_rows = []
src = rng.normal(0, 1.6, (n, 2))
for r in range(n):
    for d_ in range(n):
        if r == d_:
            continue
        for k in range(11):
            ds = src[d_] - src[r] + rng.normal(0, 0.1, 2)
            dt = rng.normal(0, 2.0, 2)
            dg = rng.normal(0, 1.5, 2)
            y = 0.7 * ds + 0.2 * dt + rng.normal(0, 0.3, 2)
            G.add(np.array([r]), np.array([d_]), y[None], np.stack([ds, dg, dt])[None])
            raw_rows.append((y, np.stack([ds, dg, dt])))
W = A.boot_weights(n, 500, np.random.default_rng(1))
est = G.stats(W)
summ = A.summarize(est, ['src', 'goal', 'tcp'])
gp = summ['g_pooled']
check('estimator_g_recovers_0.7', abs(gp['est'] - 0.7) < 0.05 and gp['ci95'][0] < 0.7 < gp['ci95'][1], json.dumps(gp))
px = summ['partial']['x']
check('estimator_partial_recovers', abs(px['src']['est'] - 0.7) < 0.05 and abs(px['tcp']['est'] - 0.2) < 0.05 and abs(px['goal']['est']) < 0.05,
      json.dumps({k: v['est'] for k, v in px.items()}))
check('estimator_simple_col0_equals_g', np.allclose(est['simple_pooled'][:, 0], est['g_pooled'], equal_nan=True)
      and np.allclose(est['simple'][:, :, 0], est['g'], equal_nan=True))
# columns of this synthetic X are [d src, d goal, d tcp] = A.SIMPLE, so summarize_simple applies directly
assert A.SIMPLE == ['src', 'goal', 'tcp']
ss = A.summarize_simple(est)
Yr = np.array([r_[0] for r_ in raw_rows])           # [N, axis]
Xr = np.array([r_[1] for r_ in raw_rows])           # [N, k, axis]
direct = (Yr[:, None, :] * Xr).sum((0, 2)) / (Xr ** 2).sum((0, 2))   # pooled through-origin slope per regressor, computed directly
check('estimator_simple_slopes_match_direct', np.allclose(est['simple_pooled'][0], direct, atol=1e-9), f'{est["simple_pooled"][0]} vs {direct}')
# one-regressor slopes are not controlled for the other regressors, so only loose population checks here
check('estimator_simple_slopes_plausible', abs(ss['src']['pooled']['est'] - 0.7) < 0.05 and abs(ss['goal']['pooled']['est']) < 0.15
      and abs(ss['tcp']['pooled']['est'] - 0.2) < 0.1, json.dumps({k: v['pooled']['est'] for k, v in ss.items()}))
W0 = np.zeros((1, n, n))
e0 = G.stats(W0)
check('estimator_empty_draw_is_nan', np.isnan(e0['g_pooled'][0]) and np.isnan(e0['partial'][0]).all() and np.isnan(e0['simple_pooled'][0]).all())

# 4. post-convergence guard
import d0_labels as Lb   # noqa: E402
try:
    Lb.parse_windows(['transport:2.0:4.0'], allow_post=False)
    check('post_convergence_refused', False)
except SystemExit as ex:
    check('post_convergence_refused', 'post-convergence' in str(ex), str(ex)[:120])
w = Lb.parse_windows(['transport:2.0:4.0'], allow_post=True)
check('post_convergence_labelled_when_allowed', w[0]['post_convergence'] and w[0]['label'] == 'transport_2_4', str(w))
check('default_windows_accepted', all(not x['post_convergence'] for x in Lb.parse_windows(['approach:2.5:4.5', 'transport:5.5:7.5'], False)))

print('SELFTEST_DONE failures=%d' % fails, flush=True)
sys.exit(1 if fails else 0)
