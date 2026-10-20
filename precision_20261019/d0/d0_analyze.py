"""D0 image-swap gain g: FK + regression + bootstrap (CPU, simulation venv: mujoco for the proxy FK).

usage: d0_analyze.py --dumps dumps/A.npz [dumps/B.npz ...] [--reference TAG] [--out results/NAME] [--boot 2000]

Per dump (one model/checkpoint) and per evaluation set (validation; train_ref = reference only, trained on):
  dFK   = FK(chunk end | donor images, recipient state/prompt/phase) - FK(chunk end | recipient's own images)
          (back-gripper centre, MuJoCo proxy, world frame, mm; chunk end = the 16th action)
  g     = sum(dFK_a * dR_a) / sum(dR_a^2), through the origin, per world axis a in {x, y} and pooled over both axes,
          with dR the donor-minus-recipient difference of the window's primary regressor at the phase-aligned frame:
            approach  (t_grasp-4.5..-2.5 s):   dR = d src_xy  (the block about to be grasped; source following)
            transport (t_release-7.5..-5.5 s): dR = d goal_xy (the block's target, target_mapping)
  partial: per axis, OLS without intercept of dFK on [d src, d goal, d tcp] (approach) or [d goal, d inhand, d tcp]
          (transport); d tcp = the arm-pose difference the donor's images show, d inhand = carried-block offset.
  simple: through-origin slopes of dFK on each of d src, d goal and d tcp separately (both windows), so the slope on
          d source xy and on d goal xy is reported for every window, not only the primary one.
Gate (--gate-*): for every model other than --reference, g pooled of one group (default validation | approach |
both blocks | all cameras) against an absolute floor and a paired margin over the reference (plan section 1, AUX:
g >= 0.4 and >= g(E1) + 0.3); reported on the point estimate and, more strictly, on the 95% CI lower bounds.
95% CIs: demonstration-level (two-way cluster) bootstrap: demos are resampled with replacement and every ordered pair
of distinct draws enters with weight m_r*m_d; the same draws are used for every model, so model differences are
paired (reported against --reference).
References computed from the same labels: 'expert' = the recorded commands' chunk end across the same pairs
(teacher-forced expert following; ~1 means full following), 'model_consistent' = the model's own unswapped chunk
ends across pairs (image + state together), 'none_repeat' = the numerical noise floor (same inputs, other batch).
Offline, recorded data only; not a closed-loop result.
"""
import sys
import json
import argparse
import pathlib
import numpy as np
import mujoco

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from d0_common import B, HERE, Split, WINDOWS, sha256_file, write_manifest

m = mujoco.MjModel.from_binary_path(str(B / 'evaluation/simulation/converted/scene.mjb'))
d = mujoco.MjData(m)
jadr = [m.jnt_qposadr[m.joint(f'{a}_joint{j + 1}').id] for a in ['left', 'back'] for j in range(7)]


def fk(q):
    d.qpos[:] = m.qpos0
    for i, a in enumerate(jadr):
        d.qpos[a] = q[i if i < 7 else i + 1]
    mujoco.mj_kinematics(m, d)
    return (d.body('back_gripper_link1').xpos + d.body('back_gripper_link2').xpos) / 2


REGS = {'approach': ['src', 'goal', 'tcp'], 'transport': ['goal', 'inhand', 'tcp']}
SIMPLE = ['src', 'goal', 'tcp']     # one-regressor slopes reported for every window
AX = ('x', 'y')


def lab_vec(z, rows, name):
    if name == 'src':
        return z['src_xy'][rows]
    if name == 'goal':
        return z['goal_xy'][rows]
    if name == 'tcp':
        return z['tcp_now'][rows][:, :2]
    if name == 'inhand':
        return z['src_xy'][rows] - z['tcp_now'][rows][:, :2]
    raise KeyError(name)


class Group:
    """Rows of (recipient demo, donor demo, y[2], X[k,2]) aggregated per ordered pair for the cluster bootstrap."""

    def __init__(self, n, k):
        self.n, self.k = n, k
        self.sxy = np.zeros((n, n, 2))           # sum y_a * r_a (primary regressor = column 0 of X)
        self.sss = np.zeros((n, n, 2))           # sum r_a^2
        self.xtx = np.zeros((n, n, 2, k, k))
        self.xty = np.zeros((n, n, 2, k))
        self.yy = np.zeros((n, n, 2))
        self.cnt = np.zeros((n, n))

    def add(self, ri, di, y, X):
        """y [N,2], X [N,k,2]"""
        r = X[:, 0, :]
        np.add.at(self.sxy, (ri, di), y * r)
        np.add.at(self.sss, (ri, di), r * r)
        np.add.at(self.yy, (ri, di), y * y)
        np.add.at(self.xtx, (ri, di), np.einsum('nka,nla->nakl', X, X))
        np.add.at(self.xty, (ri, di), np.einsum('nka,na->nak', X, y))
        np.add.at(self.cnt, (ri, di), 1)

    def stats(self, W):
        """W [D,n,n] pair weights -> dict of [D,...] estimates."""
        sxy = np.einsum('drs,rsa->da', W, self.sxy)
        sss = np.einsum('drs,rsa->da', W, self.sss)
        yy = np.einsum('drs,rsa->da', W, self.yy)
        with np.errstate(invalid='ignore', divide='ignore'):   # a draw without any pair -> NaN (dropped from the CI)
            g = np.where(sss > 1e-9, sxy / sss, np.nan)
            gp = np.where(sss.sum(1) > 1e-9, sxy.sum(1) / sss.sum(1), np.nan)
        xtx = np.einsum('drs,rsakl->dakl', W, self.xtx)
        xty = np.einsum('drs,rsak->dak', W, self.xty)
        A = xtx + 1e-9 * np.eye(self.k)
        ok = (np.trace(xtx, axis1=-2, axis2=-1) > 1e-6) & (np.linalg.cond(A) < 1e10)   # draws without data -> NaN
        coef = np.full(xty.shape, np.nan)
        if ok.any():
            coef[ok] = np.linalg.solve(A[ok], xty[ok][..., None])[..., 0]
        r2 = 1 - (yy - 2 * g * sxy + g * g * sss) / np.maximum(yy, 1e-12)   # through-origin R2 of the simple fit
        diag = np.diagonal(xtx, axis1=-2, axis2=-1)                         # [D, axis, k] = sum X_j^2
        with np.errstate(invalid='ignore', divide='ignore'):
            simple = np.where(diag > 1e-9, xty / diag, np.nan)               # one-regressor through-origin slopes
            simple_p = np.where(diag.sum(1) > 1e-9, xty.sum(1) / diag.sum(1), np.nan)
        return dict(g=g, g_pooled=gp, partial=coef, r2=r2, simple=simple, simple_pooled=simple_p)


def boot_weights(n, nboot, rng):
    """Two-way cluster bootstrap weights: W[b, r, d] = m_r * m_d for r != d (m = multinomial demo counts)."""
    W = np.empty((nboot + 1, n, n))
    W[0] = 1 - np.eye(n)
    for b in range(nboot):
        mm = rng.multinomial(n, np.ones(n) / n).astype(float)
        W[b + 1] = np.outer(mm, mm) * (1 - np.eye(n))
    return W


def summarize(est, regs, ci=(2.5, 97.5)):
    def one(arr):
        pt = float(arr[0])
        bs = arr[1:][np.isfinite(arr[1:])]
        lo, hi = (np.percentile(bs, ci) if len(bs) else (np.nan, np.nan))
        return dict(est=round(pt, 3), ci95=[round(float(lo), 3), round(float(hi), 3)])
    out = dict(g={a: one(est['g'][:, i]) for i, a in enumerate(AX)}, g_pooled=one(est['g_pooled']),
               r2_through_origin={a: round(float(est['r2'][0, i]), 3) for i, a in enumerate(AX)},
               partial={a: {r: one(est['partial'][:, i, j]) for j, r in enumerate(regs)} for i, a in enumerate(AX)})
    return out


def summarize_simple(est):
    """One-regressor slopes from a Group built on SIMPLE: {reg: {pooled, x, y}}."""
    def one(arr):
        bs = arr[1:][np.isfinite(arr[1:])]
        lo, hi = (np.percentile(bs, (2.5, 97.5)) if len(bs) else (np.nan, np.nan))
        return dict(est=round(float(arr[0]), 3), ci95=[round(float(lo), 3), round(float(hi), 3)])
    return {r: dict(pooled=one(est['simple_pooled'][:, j]), **{a: one(est['simple'][:, i, j]) for i, a in enumerate(AX)})
            for j, r in enumerate(SIMPLE)}


def fit(n, W, ri, di, y, z, rec_rows, don_rows, regs):
    """(est for the window regressors, summary incl. one-regressor slopes on SIMPLE) for one set of pairs."""
    G = Group(n, len(regs))
    X = np.stack([lab_vec(z, don_rows, rg) - lab_vec(z, rec_rows, rg) for rg in regs], axis=1)   # [N,k,2]
    G.add(ri, di, y, X)
    est = G.stats(W)
    Gs = Group(n, len(SIMPLE))
    Gs.add(ri, di, y, np.stack([lab_vec(z, don_rows, rg) - lab_vec(z, rec_rows, rg) for rg in SIMPLE], axis=1))
    s = summarize(est, regs)
    s['simple'] = summarize_simple(Gs.stats(W))
    return est, s, X


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dumps', nargs='+', required=True)
    ap.add_argument('--labels', default=str(HERE / 'labels/d0_labels_v1.npz'))
    ap.add_argument('--reference', default=None, help='tag of the dump that paired differences are taken against (default: first)')
    ap.add_argument('--out', default=str(HERE / 'results/d0_results'))
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261019)
    ap.add_argument('--horizon', type=int, default=15, help='chunk index whose FK is used (15 = chunk end)')
    ap.add_argument('--cross-check-json', nargs='*', default=[], help='dump .json files of small check runs (e.g. --e5-check) to list in the report')
    ap.add_argument('--gate-set', default='validation')
    ap.add_argument('--gate-window', default='approach')
    ap.add_argument('--gate-block', default='both', choices=['1', '2', 'both'])
    ap.add_argument('--gate-variant', default='all')
    ap.add_argument('--gate-min', type=float, default=0.4, help='absolute floor on g pooled (plan: AUX g >= 0.4)')
    ap.add_argument('--gate-margin', type=float, default=0.3, help='paired margin over --reference (plan: >= g(E1) + 0.3)')
    args = ap.parse_args()
    split = Split()
    z = np.load(args.labels)
    lab_meta = json.loads(pathlib.Path(args.labels).with_suffix('.json').read_text())
    lab_eps = [str(e) for e in z['episodes']]
    for e in lab_eps:
        split.allowed(e)
    win_names = [str(w) for w in z['windows']]
    win_kind = [str(w) for w in z['window_kind']]
    post = {w['label']: w['post_convergence'] for w in lab_meta['windows']}
    rng_seed = args.seed

    dumps = []
    for pth in args.dumps:
        pth = pathlib.Path(pth)
        dz = np.load(pth)
        meta = json.loads(pth.with_suffix('.json').read_text())
        assert meta['labels_sha256'] == sha256_file(args.labels), f'{pth.name} was made from other labels'
        fkv = np.array([fk(c[args.horizon].astype(np.float64)) for c in dz['chunks']]) * 1000
        dumps.append(dict(path=pth, z=dz, meta=meta, fk=fkv, tag=meta['tag']))
        print('FK', meta['tag'], len(fkv), flush=True)
    ref_tag = args.reference or dumps[0]['tag']
    assert ref_tag in [x['tag'] for x in dumps], ref_tag

    results = dict(what='D0 image-swap gain g (offline, recorded demonstrations, zero1 inference; not a closed-loop result)',
                   labels=pathlib.Path(args.labels).name, labels_sha256=sha256_file(args.labels), protocol_sha256=split.sha256,
                   horizon_index=args.horizon, bootstrap=dict(draws=args.boot, seed=rng_seed, unit='demonstration (two-way cluster)'),
                   reference=ref_tag, windows={w: dict(kind=k, **{kk: lab_meta['windows'][i][kk] for kk in ('lo', 'hi', 'post_convergence')},
                                                     primary=WINDOWS[k]['primary'], regressors=REGS[k]) for i, (w, k) in enumerate(zip(win_names, win_kind))},
                   models={}, expert={}, paired_vs_reference={}, gate=None,
                   none_variant='variant none = the recipient\'s own images: dFK is identically 0 by construction (g = 0); '
                                'none_repeat (same inputs, reverse batch order) gives the measured numerical noise floor per model/set')
    assert args.gate_window in win_names, f'--gate-window {args.gate_window} not in label windows {win_names}'
    sets_all = sorted({s for x in dumps for s in x['z']['sets']})
    # The bootstrap draws are shared by all models (paired) per evaluation set.
    for sname in sets_all:
        x0 = next(x for x in dumps if sname in list(x['z']['sets']))
        eps = x0['meta']['sets'][sname]
        n = len(eps)
        eidx = {lab_eps.index(e): i for i, e in enumerate(eps)}
        W = boot_weights(n, args.boot, np.random.default_rng(rng_seed + sum(map(ord, sname))))
        est_store = {}
        for x in dumps:
            if sname not in list(x['z']['sets']):
                continue
            dz, fkv, tag = x['z'], x['fk'], x['tag']
            si_ = list(dz['sets']).index(sname)
            vnames = [str(v) for v in dz['variants']]
            sel = dz['set_idx'] == si_
            rec, don, var = dz['rec_row'][sel], dz['donor_row'][sel], dz['variant_idx'][sel]
            F = fkv[sel]
            base = {int(r): F[i] for i, (r, v) in enumerate(zip(rec, var)) if vnames[v] == 'none'}
            rep = {int(r): F[i] for i, (r, v) in enumerate(zip(rec, var)) if vnames[v] == 'none_repeat'}
            noise = np.array([rep[r] - base[r] for r in rep if r in base]) if rep else np.zeros((0, 3))
            mres = results['models'].setdefault(tag, dict(meta={k: x['meta'].get(k) for k in ('run', 'run_dir', 'checkpoint', 'step', 'mode', 'prompt', 'stride_s', 'determinism',
                                                                                               'parity', 'e5_check', 'gpu_seconds_loop', 'inputs_per_second', 'params_hash')},
                                                          dump=x['path'].name, dump_sha256=sha256_file(x['path']), sets={}))
            sres = mres['sets'].setdefault(sname, dict(episodes=eps, noise_floor=dict(
                inputs=int(len(noise)), max_abs_mm=round(float(np.abs(noise).max()), 4) if len(noise) else None,
                rms_xy_mm=round(float(np.sqrt((noise[:, :2] ** 2).sum(1).mean())), 4) if len(noise) else None), groups={}))
            for wi, wname in enumerate(win_names):
                kind = win_kind[wi]
                regs = REGS[kind]
                for blk in ('1', '2', 'both'):
                    for vname in vnames:
                        if vname in ('none', 'none_repeat'):
                            continue
                        vi = vnames.index(vname)
                        ms = (var == vi) & (z['window'][rec] == wi)
                        if blk != 'both':
                            ms &= z['block'][rec] == int(blk)
                        if not ms.any():
                            continue
                        r_, d_ = rec[ms], don[ms]
                        y = (F[ms] - np.array([base[int(r)] for r in r_]))[:, :2]
                        est, s, X = fit(n, W, np.array([eidx[int(z['ep'][r])] for r in r_]), np.array([eidx[int(z['ep'][dd])] for dd in d_]),
                                        y, z, r_, d_, regs)
                        est_store[(tag, wname, blk, vname)] = est
                        s.update(rows=int(ms.sum()), mean_abs_dfk_mm={a: round(float(np.abs(y[:, i]).mean()), 3) for i, a in enumerate(AX)},
                                 regressor_sd_mm={a: round(float(X[:, 0, i].std()), 3) for i, a in enumerate(AX)})
                        if blk == 'both':
                            prof = {}
                            for dl in sorted({round(float(v), 3) for v in z['delta'][r_]}):
                                k_ = np.abs(z['delta'][r_] - dl) < 1e-6
                                rr = X[k_, 0, :]
                                prof[f'{dl:.1f}'] = round(float((y[k_] * rr).sum() / max((rr * rr).sum(), 1e-12)), 3)
                            s['g_pooled_by_delta'] = prof
                        sres['groups'][f'{wname}|block{blk}|{vname}'] = s
                    # model_consistent: own (unswapped) predictions across pairs, same regressors
                    rows_b = [r for r in base if z['window'][r] == wi and (blk == 'both' or z['block'][r] == int(blk))]
                    key = {(int(z['ep'][r]), int(z['block'][r]), round(float(z['delta'][r]), 3)): r for r in rows_b}
                    rr_, dd_ = [], []
                    for (e1, b1, dl), r in key.items():
                        for (e2, b2, dl2), r2 in key.items():
                            if e2 != e1 and b2 == b1 and dl2 == dl:
                                rr_.append(r)
                                dd_.append(r2)
                    if rr_:
                        rr_, dd_ = np.array(rr_), np.array(dd_)
                        y = np.array([base[int(b)] - base[int(a)] for a, b in zip(rr_, dd_)])[:, :2]
                        _, s, _ = fit(n, W, np.array([eidx[int(z['ep'][r])] for r in rr_]), np.array([eidx[int(z['ep'][r])] for r in dd_]),
                                      y, z, rr_, dd_, regs)
                        s['rows'] = int(len(rr_))
                        sres['groups'][f'{wname}|block{blk}|model_consistent'] = s
        # expert reference on the same set (recorded commands), all deltas of the window at the same stride as x0
        stride = x0['meta']['stride_s']
        ex = results['expert'].setdefault(sname, {})
        for wi, wname in enumerate(win_names):
            kind = win_kind[wi]
            regs = REGS[kind]
            lo = lab_meta['windows'][wi]['lo']
            for blk in ('1', '2', 'both'):
                rows = [i for i in range(len(z['ep'])) if int(z['ep'][i]) in eidx and z['window'][i] == wi and (blk == 'both' or z['block'][i] == int(blk))
                        and abs(round((z['delta'][i] - lo) / 0.1) % round(stride / 0.1)) == 0]
                key = {(int(z['ep'][r]), int(z['block'][r]), round(float(z['delta'][r]), 3)): r for r in rows}
                rr_, dd_ = [], []
                for (e1, b1, dl), r in key.items():
                    for (e2, b2, dl2), r2 in key.items():
                        if e2 != e1 and b2 == b1 and dl2 == dl:
                            rr_.append(r)
                            dd_.append(r2)
                rr_, dd_ = np.array(rr_), np.array(dd_)
                y = (z['cmd_end'][dd_] - z['cmd_end'][rr_])[:, :2]
                _, s, _ = fit(n, W, np.array([eidx[int(z['ep'][r])] for r in rr_]), np.array([eidx[int(z['ep'][r])] for r in dd_]),
                              y, z, rr_, dd_, regs)
                s['rows'] = int(len(rr_))
                ex[f'{wname}|block{blk}'] = s
        # paired differences vs the reference model (same bootstrap draws)
        pv = results['paired_vs_reference'].setdefault(sname, {})
        for (tag, wname, blk, vname), est in est_store.items():
            if tag == ref_tag or (ref_tag, wname, blk, vname) not in est_store:
                continue
            r0 = est_store[(ref_tag, wname, blk, vname)]
            dg = est['g_pooled'] - r0['g_pooled']
            bs = dg[1:][np.isfinite(dg[1:])]
            pv[f'{tag}|{wname}|block{blk}|{vname}'] = dict(dg_pooled=round(float(dg[0]), 3), ci95=[round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])],
                                                           ci90=[round(float(v), 3) for v in np.percentile(bs, [5, 95])])
        # gate (plan section 1, AUX / E4-PC): g pooled >= gate_min and paired dg vs the reference >= gate_margin
        if sname == args.gate_set:
            gk = (args.gate_window, args.gate_block, args.gate_variant)
            gate = results['gate'] = dict(group=f'{sname}|{gk[0]}|block{gk[1]}|{gk[2]}', g_min=args.gate_min, margin_over_reference=args.gate_margin,
                                          reference=ref_tag, rule='pass_point: g.est >= g_min and dg.est >= margin; '
                                          'pass_ci: g.ci95[0] >= g_min and dg.ci95[0] >= margin (stricter)', models={})
            for x in dumps:
                key = (x['tag'],) + gk
                if key not in est_store:
                    continue
                est = est_store[key]
                gs = summarize(est, REGS[win_kind[win_names.index(gk[0])]])['g_pooled']
                row = dict(g_pooled=gs)
                if x['tag'] == ref_tag:
                    row['note'] = 'reference model (margin not applicable)'
                    row['pass_min_point'] = bool(gs['est'] >= args.gate_min)
                else:
                    dgv = est['g_pooled'] - est_store[(ref_tag,) + gk]['g_pooled']
                    bs = dgv[1:][np.isfinite(dgv[1:])]
                    lo95 = float(np.percentile(bs, 2.5))
                    row.update(dg_vs_reference=dict(est=round(float(dgv[0]), 3), ci95=[round(lo95, 3), round(float(np.percentile(bs, 97.5)), 3)]),
                               pass_point=bool(gs['est'] >= args.gate_min and dgv[0] >= args.gate_margin),
                               pass_ci=bool(gs['ci95'][0] >= args.gate_min and lo95 >= args.gate_margin))
                gate['models'][x['tag']] = row
    results['cross_checks'] = []
    for cj in args.cross_check_json:
        cm = json.loads(pathlib.Path(cj).read_text())
        results['cross_checks'].append(dict(file=pathlib.Path(cj).name, sha256=sha256_file(cj), **{k: cm.get(k) for k in ('tag', 'run', 'step', 'jobs', 'determinism', 'parity', 'e5_check')}))
    opened = split.assert_clean()
    results['opened_episodes_for_analysis'] = opened
    results['code'] = {f.name: sha256_file(f) for f in [HERE / 'd0_analyze.py', HERE / 'd0_common.py']}
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(results, indent=1))
    out.with_suffix('.md').write_text(markdown(results))
    write_manifest(out.parent / (out.name + '.sha256.json'), [out.with_suffix('.json'), out.with_suffix('.md')],
                   dict(labels_sha256=results['labels_sha256'], dumps={x['path'].name: sha256_file(x['path']) for x in dumps}))
    print('D0_ANALYZE_DONE', out.with_suffix('.json'), out.with_suffix('.md'), flush=True)


def fmt(s):
    return f"{s['est']:+.2f} [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]"


def markdown(res):
    L = ['# D0 image-swap gain g', '',
         'Offline, recorded demonstrations, zero1 inference (one Euler step, zero noise). Not a closed-loop result.',
         f"Labels `{res['labels']}` (sha256 {res['labels_sha256'][:12]}), chunk index {res['horizon_index']} FK (MuJoCo proxy, world, mm). "
         f"95% CIs: {res['bootstrap']['draws']} demonstration-level (two-way cluster) bootstrap draws. "
         'g = through-origin slope of dFK on the window\'s primary regressor (approach: d source xy; transport: d goal xy); '
         'pooled = both world axes together. Expert = recorded commands across the same pairs (teacher-forced; ~1 = full following).', '']
    for w, wi in res['windows'].items():
        L.append(f"- window `{w}`: {wi['kind']} t_event-{wi['hi']}..-{wi['lo']} s, primary regressor `{wi['primary']}`"
                 + (' **POST-CONVERGENCE: diagnostic only**' if wi['post_convergence'] else ''))
    L.append(f"- {res['none_variant']}")
    L.append('')
    sets = sorted({s for m_ in res['models'].values() for s in m_['sets']}, key=lambda s: (s != 'validation', s))
    # ---- summary: g pooled per variant (both blocks), per window, per set
    L += ['## Summary: g pooled (both blocks, both axes) with 95% CI', '']
    for sname in sets:
        vs = []
        for m_ in res['models'].values():
            for key in m_['sets'].get(sname, {}).get('groups', {}):
                v = key.split('|')[2]
                if v != 'model_consistent' and v not in vs:
                    vs.append(v)
        L += [f'Set `{sname}`' + (' (held out)' if sname == 'validation' else ' (reference only: trained on)') + ':', '',
              '| model | window | ' + ' | '.join(vs) + ' | none | expert (recorded) |', '|---|---|' + '---|' * (len(vs) + 2)]
        for w in res['windows']:
            exs = res['expert'].get(sname, {}).get(f'{w}|blockboth')
            for tag, m_ in res['models'].items():
                S = m_['sets'].get(sname)
                if not S:
                    continue
                cells = [fmt(S['groups'][f'{w}|blockboth|{v}']['g_pooled']) if f'{w}|blockboth|{v}' in S['groups'] else '-' for v in vs]
                L.append(f'| {tag} | {w} | ' + ' | '.join(cells) + f" | 0 (noise floor {S['noise_floor']['max_abs_mm']} mm) | "
                         + (fmt(exs['g_pooled']) if exs else '-') + ' |')
        L.append('')
    if res.get('gate'):
        gt = res['gate']
        L += ['## Gate', '', f"Group `{gt['group']}`: g pooled >= {gt['g_min']} and paired dg vs `{gt['reference']}` >= {gt['margin_over_reference']}. "
              f"{gt['rule']}.", '', '| model | g pooled [95% CI] | dg vs reference [95% CI] | pass (point) | pass (CI lower bounds) |', '|---|---|---|---|---|']
        for tag, row in gt['models'].items():
            if 'dg_vs_reference' in row:
                L.append(f"| {tag} | {fmt(row['g_pooled'])} | {fmt(row['dg_vs_reference'])} | {'PASS' if row['pass_point'] else 'fail'} | "
                         f"{'PASS' if row['pass_ci'] else 'fail'} |")
            else:
                L.append(f"| {tag} | {fmt(row['g_pooled'])} | (reference) | - | - |")
        L.append('')
    # ---- one-regressor slopes on d src, d goal, d tcp for every window
    L += ['## One-regressor slopes (both blocks, pooled over axes): dFK on d src / d goal / d tcp', '',
          'g on d src is the source-following slope and g on d goal the goal-following slope; both are given for both windows. '
          'd tcp = the arm-pose difference that the donor images show (a confound for the full and wrist swaps).', '']
    for sname in sets:
        L += [f'Set `{sname}`:', '', '| model | window | variant | g on d src | g on d goal | g on d tcp |', '|---|---|---|---|---|---|']
        for tag, m_ in res['models'].items():
            S = m_['sets'].get(sname)
            if not S:
                continue
            for key, s in S['groups'].items():
                w, blk, v = key.split('|')
                if blk == 'blockboth' and 'simple' in s:
                    L.append(f"| {tag} | {w} | {v} | " + ' | '.join(fmt(s['simple'][r]['pooled']) for r in ('src', 'goal', 'tcp')) + ' |')
        for key, s in res['expert'].get(sname, {}).items():
            w, blk = key.split('|')
            if blk == 'blockboth' and 'simple' in s:
                L.append(f"| expert (recorded) | {w} | - | " + ' | '.join(fmt(s['simple'][r]['pooled']) for r in ('src', 'goal', 'tcp')) + ' |')
        L.append('')
    L += ['## Detailed tables', '']
    for sname in sets:
        L += [f'### Set `{sname}`' + (' (reference only: these demonstrations were trained on)' if sname != 'validation' else ' (held out; = the 7 v007 scenes)'), '']
        L += ['| model | window | variant | g_x | g_y | g pooled | partial on primary (| d tcp ...) x / y | mean abs dFK x/y mm |',
              '|---|---|---|---|---|---|---|---|']
        for tag, m_ in res['models'].items():
            S = m_['sets'].get(sname)
            if not S:
                continue
            for key, s in S['groups'].items():
                w, blk, v = key.split('|')
                if blk != 'blockboth':
                    continue
                prim = res['windows'][w]['primary']
                part = f"{fmt(s['partial']['x'][prim])} / {fmt(s['partial']['y'][prim])}"
                if v == 'model_consistent':
                    L.append(f"| {tag} | {w} | (own images+state across pairs) | {fmt(s['g']['x'])} | {fmt(s['g']['y'])} | {fmt(s['g_pooled'])} | {part} | |")
                else:
                    L.append(f"| {tag} | {w} | {v} | {fmt(s['g']['x'])} | {fmt(s['g']['y'])} | {fmt(s['g_pooled'])} | {part} | "
                             f"{s['mean_abs_dfk_mm']['x']:.2f}/{s['mean_abs_dfk_mm']['y']:.2f} |")
        ex = res['expert'].get(sname, {})
        for key, s in ex.items():
            w, blk = key.split('|')
            if blk == 'blockboth':
                prim = res['windows'][w]['primary']
                L.append(f"| expert (recorded) | {w} | - | {fmt(s['g']['x'])} | {fmt(s['g']['y'])} | {fmt(s['g_pooled'])} | "
                         f"{fmt(s['partial']['x'][prim])} / {fmt(s['partial']['y'][prim])} | |")
        L.append('')
        L += ['Per block (g pooled over axes; swap variants and expert):', '', '| model | window | block | variant | g pooled | partial on primary x / y |', '|---|---|---|---|---|---|']
        for tag, m_ in res['models'].items():
            S = m_['sets'].get(sname)
            if not S:
                continue
            for key, s in S['groups'].items():
                w, blk, v = key.split('|')
                if blk == 'blockboth':
                    continue
                prim = res['windows'][w]['primary']
                L.append(f"| {tag} | {w} | {blk[-1]} | {v} | {fmt(s['g_pooled'])} | {fmt(s['partial']['x'][prim])} / {fmt(s['partial']['y'][prim])} |")
        for key, s in ex.items():
            w, blk = key.split('|')
            if blk != 'blockboth':
                prim = res['windows'][w]['primary']
                L.append(f"| expert | {w} | {blk[-1]} | recorded | {fmt(s['g_pooled'])} | {fmt(s['partial']['x'][prim])} / {fmt(s['partial']['y'][prim])} |")
        L.append('')
        L += ['Noise floor (same inputs, other batch order):', '']
        for tag, m_ in res['models'].items():
            S = m_['sets'].get(sname)
            if S:
                L.append(f"- {tag}: max |dFK| {S['noise_floor']['max_abs_mm']} mm, RMS xy {S['noise_floor']['rms_xy_mm']} mm over {S['noise_floor']['inputs']} inputs")
        pv = res['paired_vs_reference'].get(sname, {})
        if pv:
            L += ['', f"Paired difference in pooled g vs `{res['reference']}` (same bootstrap draws), both blocks:", '',
                  '| model | window | variant | dg | 95% CI | 90% CI |', '|---|---|---|---|---|---|']
            for key, s in pv.items():
                tag, w, blk, v = key.split('|')
                if blk == 'blockboth':
                    L.append(f"| {tag} | {w} | {v} | {s['dg_pooled']:+.2f} | [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}] | [{s['ci90'][0]:+.2f}, {s['ci90'][1]:+.2f}] |")
        L.append('')
    L += ['## Model runs', '']
    for tag, m_ in res['models'].items():
        mt = m_['meta']
        ph = mt.get('params_hash') or {}
        L.append(f"- `{tag}`: run {mt['run']} step {mt['step']} ({mt['checkpoint']}), mode zero1, prompt {mt['prompt']}, stride {mt['stride_s']} s, "
                 f"GPU loop {mt['gpu_seconds_loop']} s ({mt['inputs_per_second']} inputs/s), first batch bitwise repeatable: {mt['determinism']['first_batch_bitwise_equal']}, "
                 f"params sha256-of-entries {str(ph.get('sha256_of_entries'))[:12]}, parity {mt.get('parity')}"
                 + (f", E5 zero1 cross-check {mt['e5_check']}" if mt.get('e5_check') else ''))
    extra = res.get('cross_checks')
    if extra:
        L += ['', 'Cross-checks from separate runs (not part of the dumps above):', '']
        L += [f"- `{c['file']}` (run {c['run']} step {c['step']}, {c['jobs']} jobs): determinism {c['determinism']}, "
              f"parity {c['parity']}, E5 zero1 cross-check {c['e5_check']}" for c in extra]
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
