"""E5 offline gate, stage 2 (CPU, simulation venv for MuJoCo FK): metrics and gate from e5_offline_dump.py (2026-10-19).

usage: e5_offline_fk.py DUMP.npz [--out-prefix PATH]
FK: MuJoCo proxy model (evaluation/simulation/converted/scene.mjb), world frame, back-gripper centre = mean of
back_gripper_link1/link2 positions, as evaluation/pi05_v3_20261014/sampling_fk.py. Commands are clipped to the
published action bounds as the server's bounded() does (means are taken before clipping, as V3Candidate does).

Modes per window: m128 (mean of 128 independent sample10 draws: the reference), zero1, steps1_mean (mean over 16
seeds of steps1), and per seed (16) plain sample10, steps1, mean8; plus the recorded demonstration command.
Primary position metric: FK at the recorded event index of the chunk (`back`; the command at which the recording
crosses the EventCounter threshold), 3D distance in mm. Also reported: xy distance, FK at each mode's own first
event of the window's kind, and the chunk-wide max/RMS distance.
Events: EventCounter (close < 50 mm after open, open > 70 mm after closed) continued from its recorded state at the
chunk start, pushed over the 16 commands; a window's event list is [(chunk index, close|open)]. 'Identical' means
the same list (same kinds, same order, same indices); also reported: same kinds only, and indices within +-1.
GATE (pre-registered in PLACEMENT_PRECISION_PLAN_20261019.md and the task): median |FK(zero1) - FK(m128)| <= 0.5 mm
at release windows AND at grasp-close windows, AND zero1 events identical to m128 events in >= 95% of all windows.
"""
import sys
sys.dont_write_bytecode = True
import json
import hashlib
import argparse
import pathlib
import numpy as np
import mujoco
B = pathlib.Path('/nvme4/tower-challenge-training')
sys.path.insert(0, str(B))
from pi05_v3_phase import EventCounter, CLOSE_BELOW, OPEN_ABOVE

ap = argparse.ArgumentParser()
ap.add_argument('dump')
ap.add_argument('--out-prefix', default=None)
ap.add_argument('--gate-mm', type=float, default=0.5)
ap.add_argument('--gate-events', type=float, default=0.95)
args = ap.parse_args()
TRACK = json.loads((B / 'closed_loop_20261012/task3-2_track_10hz.json').read_text())
LO, HI = (np.asarray(TRACK[k], dtype=np.float32) for k in ['action_lower', 'action_upper'])
m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]


def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2 * 1000   # mm, world frame


def clip(x):
    return np.clip(np.asarray(x, np.float32), LO, HI)


def events(chunk, c0):
    c = EventCounter()
    c.closed = None if c0[0] < 0 else bool(c0[0])
    c.since, c.releases = int(c0[1]), int(c0[2])
    out = []
    for k, x in enumerate(chunk):
        before = c.closed
        c.push(x)
        if before is not None and c.closed != before:
            out.append((k, 'close' if c.closed else 'open'))
    return out


def ev_cmp(x, y):
    exact = x == y
    kinds = [k for _, k in x] == [k for _, k in y]
    near = kinds and all(abs(i - j) <= 1 for (i, _), (j, _) in zip(x, y))
    return exact, kinds, near


def first_of(evs, kind):
    for k, e in evs:
        if e == kind:
            return k
    return None


z = np.load(args.dump)
meta, S = z['meta'], int(z['seeds'])
episodes = [str(e) for e in z['episodes']]
rows = []
for w in range(len(meta)):
    ei, kc, block, back, t, r = (int(x) for x in meta[w])
    kind = 'grasp' if kc == 0 else 'release'
    ev_kind = 'close' if kc == 0 else 'open'
    c0 = z['counter0'][w]
    s8 = z['s8'][w].astype(np.float64)                 # [S, 8, 16, 16]
    cm = dict(m128=clip(z['m128'][w].mean(0)), zero1=clip(z['zero1'][w]), steps1_mean=clip(z['steps1'][w].mean(0)))
    per_seed = dict(plain=[clip(x) for x in s8[:, 0]], steps1=[clip(x) for x in z['steps1'][w]], mean8=[clip(x) for x in s8.mean(1)])
    rec = np.asarray(z['rec'][w], np.float32)
    P = {k: fk(v[back]) for k, v in cm.items()}
    Prec = fk(rec[back])
    Ps = {k: np.array([fk(x[back]) for x in v]) for k, v in per_seed.items()}
    P128 = np.array([fk(x[back]) for x in clip(z['m128'][w])])
    ref = P['m128']
    dist = lambda a_, b_: float(np.linalg.norm(a_ - b_))
    dxy = lambda a_, b_: float(np.linalg.norm((a_ - b_)[:2]))
    E = {k: events(v, c0) for k, v in cm.items()}
    Erec = events(rec, c0)
    Es = {k: [events(x, c0) for x in v] for k, v in per_seed.items()}
    own = {}
    for k, v in cm.items():
        i = first_of(E[k], ev_kind)
        own[k] = None if i is None else fk(v[i])
    row = dict(w=w, episode=episodes[ei][8:14], kind=kind, block=block, back=back, t=t, event_index=r,
               zero1_vs_m128_mm=dist(P['zero1'], ref), zero1_vs_m128_xy_mm=dxy(P['zero1'], ref),
               steps1mean_vs_m128_mm=dist(P['steps1_mean'], ref), steps1mean_vs_m128_xy_mm=dxy(P['steps1_mean'], ref),
               zero1_vs_steps1mean_mm=dist(P['zero1'], P['steps1_mean']),
               m128_split_half_mm=dist(fk(clip(z['m128'][w][:len(z['m128'][w]) // 2].mean(0))[back]),
                                       fk(clip(z['m128'][w][len(z['m128'][w]) // 2:].mean(0))[back])),
               m128_se_mm=float(np.sqrt(P128.var(0, ddof=1).sum() / len(P128))), m128_sample_sd_mm=float(np.sqrt(P128.var(0, ddof=1).sum())),
               zero1_vs_m128_vec_mm=np.round(P['zero1'] - ref, 3).tolist(),
               zero1_vs_m128_chunk_max_mm=float(max(dist(fk(cm['zero1'][k]), fk(cm['m128'][k])) for k in range(16))),
               zero1_vs_m128_own_event_mm=None if own['zero1'] is None or own['m128'] is None else dist(own['zero1'], own['m128']),
               bias_vs_recorded_mm={k: dist(v, Prec) for k, v in P.items()},
               bias_vs_recorded_vec_mm={k: np.round(v - Prec, 3).tolist() for k, v in P.items()})
    for k, v in Ps.items():
        row[f'{k}_seed_spread_mm'] = float(np.sqrt(v.var(0, ddof=1).sum()))
        row[f'{k}_seed_spread_xy_mm'] = float(np.sqrt(v[:, :2].var(0, ddof=1).sum()))
        row[f'{k}_vs_m128_median_mm'] = float(np.median(np.linalg.norm(v - ref, axis=1)))
        row['bias_vs_recorded_mm'][f'{k}_seedmean'] = dist(v.mean(0), Prec)
    row['events'] = dict(m128=E['m128'], zero1=E['zero1'], steps1_mean=E['steps1_mean'], recorded=Erec)
    ex, kinds, near = ev_cmp(E['zero1'], E['m128'])
    row['zero1_events_identical'], row['zero1_events_same_kinds'], row['zero1_events_within1'] = ex, kinds, near
    row['zero1_events_identical_recorded'] = E['zero1'] == Erec
    row['m128_events_identical_recorded'] = E['m128'] == Erec
    row['steps1mean_events_identical'] = E['steps1_mean'] == E['m128']
    for k, v in Es.items():
        row[f'{k}_events_identical_frac'] = float(np.mean([x == E['m128'] for x in v]))
        row[f'{k}_events_within1_frac'] = float(np.mean([ev_cmp(x, E['m128'])[2] for x in v]))
        row[f'{k}_events_identical_recorded_frac'] = float(np.mean([x == Erec for x in v]))
    row['m128_has_event'] = first_of(E['m128'], ev_kind) is not None
    row['zero1_has_event'] = first_of(E['zero1'], ev_kind) is not None
    rows.append(row)


def stat(vals):
    v = np.array([x for x in vals if x is not None], dtype=float)
    if not len(v):
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), 3), mean=round(float(v.mean()), 3), p90=round(float(np.quantile(v, .9)), 3),
                max=round(float(v.max()), 3))


def summarize(sel):
    R_ = [r for r in rows if sel(r)]
    out = dict(windows=len(R_))
    for key in ['zero1_vs_m128_mm', 'zero1_vs_m128_xy_mm', 'steps1mean_vs_m128_mm', 'steps1mean_vs_m128_xy_mm', 'm128_se_mm', 'm128_sample_sd_mm',
                'zero1_vs_steps1mean_mm', 'm128_split_half_mm',
                'zero1_vs_m128_chunk_max_mm', 'zero1_vs_m128_own_event_mm',
                'plain_vs_m128_median_mm', 'steps1_vs_m128_median_mm', 'mean8_vs_m128_median_mm',
                'plain_seed_spread_mm', 'steps1_seed_spread_mm', 'mean8_seed_spread_mm',
                'plain_seed_spread_xy_mm', 'steps1_seed_spread_xy_mm', 'mean8_seed_spread_xy_mm']:
        out[key] = stat([r[key] for r in R_])
    out['bias_vs_recorded_mm'] = {k: stat([r['bias_vs_recorded_mm'][k] for r in R_]) for k in R_[0]['bias_vs_recorded_mm']} if R_ else None
    out['bias_vs_recorded_mean_vec_mm'] = {k: np.round(np.mean([r['bias_vs_recorded_vec_mm'][k] for r in R_], 0), 3).tolist()
                                           for k in R_[0]['bias_vs_recorded_vec_mm']} if R_ else None
    out['zero1_vs_m128_mean_vec_mm'] = np.round(np.mean([r['zero1_vs_m128_vec_mm'] for r in R_], 0), 3).tolist() if R_ else None
    for key in ['zero1_events_identical', 'zero1_events_same_kinds', 'zero1_events_within1', 'zero1_events_identical_recorded',
                'm128_events_identical_recorded', 'steps1mean_events_identical', 'm128_has_event', 'zero1_has_event']:
        out[key + '_frac'] = round(float(np.mean([r[key] for r in R_])), 4) if R_ else None
    for k in ['plain', 'steps1', 'mean8']:
        for suffix in ['events_identical_frac', 'events_within1_frac', 'events_identical_recorded_frac']:
            out[f'{k}_{suffix}'] = round(float(np.mean([r[f'{k}_{suffix}'] for r in R_])), 4) if R_ else None
    return out


summary = {kind: summarize(lambda r, k=kind: r['kind'] == k) for kind in ('release', 'grasp')}
for kind in ('release', 'grasp'):
    for b in (1, 2):
        summary[f'{kind}_block{b}'] = summarize(lambda r, k=kind, bb=b: r['kind'] == k and r['block'] == bb)
summary['all'] = summarize(lambda r: True)
gate = dict(
    median_zero1_vs_m128_release_mm=summary['release']['zero1_vs_m128_mm']['median'],
    median_zero1_vs_m128_grasp_mm=summary['grasp']['zero1_vs_m128_mm']['median'],
    zero1_events_identical_all_frac=summary['all']['zero1_events_identical_frac'],
    threshold_mm=args.gate_mm, threshold_events=args.gate_events)
gate['fk_pass'] = bool(gate['median_zero1_vs_m128_release_mm'] <= args.gate_mm and gate['median_zero1_vs_m128_grasp_mm'] <= args.gate_mm)
gate['events_pass'] = bool(gate['zero1_events_identical_all_frac'] >= args.gate_events)
gate['passed'] = gate['fk_pass'] and gate['events_pass']
dump_sha = hashlib.sha256(pathlib.Path(args.dump).read_bytes()).hexdigest()
res = dict(scope='offline teacher-forced study on the 7 validation demonstrations; not a closed-loop result',
           dump=pathlib.Path(args.dump).name, dump_sha256=dump_sha, run=str(z['run']), checkpoint=str(z['checkpoint']), step=int(z['step']),
           episodes=episodes, seeds=S, mean_draws=int(z['mean_draws']), backs=z['backs'].tolist(),
           zero1_deterministic_all_windows=bool(z['zero1_det'].all()),
           event_thresholds_m=dict(close_below=CLOSE_BELOW, open_above=OPEN_ABOVE), gate=gate, summary=summary, windows=rows)
prefix = pathlib.Path(args.out_prefix) if args.out_prefix else pathlib.Path(args.dump).with_suffix('')
prefix.parent.mkdir(parents=True, exist_ok=True)
jpath = prefix.parent / (prefix.name + '_results.json')
jpath.write_text(json.dumps(res, indent=1))


def fmt(s, key):
    x = s.get(key)
    return '-' if x is None else f"{x['median']:.2f} / {x['mean']:.2f} / {x['p90']:.2f}"


lines = [f"# E5 offline gate: {res['run']} ({res['checkpoint']}, step {res['step']})", '',
         f'Offline, teacher-forced, {len(episodes)} validation demos, {summary["all"]["windows"]} windows, {S} seeds per stochastic mode; '
         'not a closed-loop result. Positions: MuJoCo proxy FK of the back-gripper',
         f'centre (world frame) at the recorded event index of each 16-step chunk; m128 = mean of {int(z["mean_draws"])} independent sample10 draws.', '',
         f"**GATE {'PASSED' if gate['passed'] else 'FAILED'}**: median |FK(zero1)-FK(m128)| release {gate['median_zero1_vs_m128_release_mm']:.3f} mm, "
         f"grasp {gate['median_zero1_vs_m128_grasp_mm']:.3f} mm (<= {args.gate_mm}); zero1 events identical to m128 in "
         f"{gate['zero1_events_identical_all_frac'] * 100:.1f}% of {summary['all']['windows']} windows (>= {args.gate_events * 100:.0f}%).", '',
         '| metric (mm; median / mean / p90 over windows) | release | grasp | release b1 | release b2 | grasp b1 | grasp b2 |', '|---|---|---|---|---|---|---|']
cols = ['release', 'grasp', 'release_block1', 'release_block2', 'grasp_block1', 'grasp_block2']
for key, label in [('zero1_vs_m128_mm', '|zero1 - m128| 3D'), ('zero1_vs_m128_xy_mm', '|zero1 - m128| xy'),
                   ('steps1mean_vs_m128_mm', '|steps1 mean(16) - m128| 3D'), ('zero1_vs_steps1mean_mm', '|zero1 - steps1 mean(16)| 3D'),
                   ('m128_se_mm', 'm128 standard error (noise floor)'), ('m128_split_half_mm', '|mean(draws 1-64) - mean(draws 65-128)|'),
                   ('zero1_vs_m128_own_event_mm', '|zero1 - m128| at own event step'), ('zero1_vs_m128_chunk_max_mm', '|zero1 - m128| chunk max'),
                   ('plain_vs_m128_median_mm', 'plain sample10 seed vs m128 (median over seeds)'),
                   ('mean8_vs_m128_median_mm', 'mean8 seed vs m128 (median over seeds)'), ('steps1_vs_m128_median_mm', 'steps1 seed vs m128'),
                   ('plain_seed_spread_mm', 'seed spread plain (sqrt tr cov)'), ('mean8_seed_spread_mm', 'seed spread mean8'),
                   ('steps1_seed_spread_mm', 'seed spread steps1')]:
    lines.append(f'| {label} | ' + ' | '.join(fmt(summary[c], key) for c in cols) + ' |')
lines += ['', '| bias vs recorded command (3D mm, median / mean / p90) | release | grasp | release b1 | release b2 | grasp b1 | grasp b2 |', '|---|---|---|---|---|---|---|']
for k in summary['all']['bias_vs_recorded_mm']:
    lines.append(f'| {k} | ' + ' | '.join((lambda x: '-' if x is None else f"{x['median']:.2f} / {x['mean']:.2f} / {x['p90']:.2f}")(summary[c]['bias_vs_recorded_mm'][k]) for c in cols) + ' |')
lines += ['', 'Mean bias vector vs recorded (x, y, z mm, world): ' + '; '.join(f"{c}: zero1 {summary[c]['bias_vs_recorded_mean_vec_mm']['zero1']}, m128 {summary[c]['bias_vs_recorded_mean_vec_mm']['m128']}" for c in ('release_block1', 'release_block2', 'grasp_block1', 'grasp_block2')),
          '', '| events (fraction of windows) | release | grasp | all |', '|---|---|---|---|']
for key, label in [('zero1_events_identical_frac', 'zero1 identical to m128'), ('zero1_events_same_kinds_frac', 'zero1 same kinds as m128'),
                   ('zero1_events_within1_frac', 'zero1 within +-1 step of m128'), ('steps1mean_events_identical_frac', 'steps1 mean identical to m128'),
                   ('plain_events_identical_frac', 'plain seed identical to m128 (mean over seeds)'),
                   ('mean8_events_identical_frac', 'mean8 seed identical to m128'), ('steps1_events_identical_frac', 'steps1 seed identical to m128'),
                   ('zero1_events_identical_recorded_frac', 'zero1 identical to recorded'), ('m128_events_identical_recorded_frac', 'm128 identical to recorded'),
                   ('plain_events_identical_recorded_frac', 'plain identical to recorded'), ('m128_has_event_frac', 'm128 has the event in the chunk'),
                   ('zero1_has_event_frac', 'zero1 has the event in the chunk')]:
    lines.append(f'| {label} | ' + ' | '.join(f"{summary[c][key]:.3f}" for c in ('release', 'grasp', 'all')) + ' |')
mpath = prefix.parent / (prefix.name + '_summary.md')
mpath.write_text('\n'.join(lines) + '\n')
man = {p_.name: hashlib.sha256(p_.read_bytes()).hexdigest() for p_ in (jpath, mpath)}
man['dump'] = {pathlib.Path(args.dump).name: dump_sha}
man['code'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in [pathlib.Path(__file__).resolve(), B / 'pi05_v3_phase.py']}
(prefix.parent / (prefix.name + '_results.sha256.json')).write_text(json.dumps(man, indent=2))
print('E5_FK_DONE', jpath, json.dumps(gate), flush=True)
