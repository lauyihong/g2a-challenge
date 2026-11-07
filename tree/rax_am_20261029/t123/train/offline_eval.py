"""Offline metrics of RAX-AM Task1-3 on HELD-OUT demos (validation split; never trained on). numpy inference with the
exported npz models exactly as the delivered controller runs them (am_core.MLP, am_core features).

  1. executor, teacher forced: next-16-row joint error (mrad) and tool-point error after 16 rows (mm), per skill;
  2. selector, closed decoding on the demo's observations: the decoder (once per 16 rows, monotone, as in
     controller_am) is run on each held-out trajectory; per true skill boundary the decision lag in rows, plus the
     share of trajectories whose decoded skill sequence equals the label sequence and that reach 'done';
  3. executor rollout (kinematic, own commands fed back, skills scheduled by the labels): tool-point error vs the
     demo / RAX-retargeted teacher at each op's close start (grasp) and release start (placement), in the source-block
     and goal frames (mm), and the yaw error (deg).
usage: python -I -B offline_eval.py MODEL_DIR DATA_DIR OUT_JSON [--max-traj N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'bundle_src'))
import am_core as C  # noqa: E402


def pct(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=int(len(x)), median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()),
                mean=float(x.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models')
    ap.add_argument('data')
    ap.add_argument('out')
    ap.add_argument('--split', default='validation')
    ap.add_argument('--max-traj', type=int, default=1000)
    ap.add_argument('--ablate', default='', help="'no_cond': zero source offset / landing shift (perception ablation)")
    a = ap.parse_args()
    M = Path(a.models)
    sel, exe = C.MLP(M / 'selector.npz'), C.MLP(M / 'executor.npz')
    st = {k: v.astype(np.float64) for k, v in np.load(M / 'stats.npz').items()}
    res = {}
    for vi, v in enumerate(C.VARIANTS):
        z = dict(np.load(Path(a.data) / f'{a.split}_{v}.npz'))
        if a.ablate == 'no_cond':  # as the no_perception ablation bundle: the models get zero offsets everywhere
            z['csrc'] = np.zeros_like(z['csrc'])
            z['cdst'] = np.zeros_like(z['cdst'])
        cmd, q = z['cmd'].astype(np.float64), z['q'].astype(np.float64)
        R = dict(tf_joint_mrad={}, tf_tool_mm={}, lag_rows=[], seq_ok=0, done_ok=0, n_traj=0, grasp_mm=[], grasp_yaw_deg=[],
                 place_mm=[], place_xy_mm=[], late_or_missed=0)
        # ---- 1. teacher-forced executor
        idx = np.where((z['skill'] < C.N_EXEC_SKILL) & (z['t'] >= 1) & (z['t'] % 4 == 0))[0]
        s_tr = np.zeros(len(cmd), int)
        e_tr = np.zeros(len(cmd), int)
        for s0, T in z['traj']:
            s_tr[s0:s0 + T], e_tr[s0:s0 + T] = s0, s0 + T
        arm = z['arm_cur'][idx]
        cols = np.where(arm[:, None] == 0, np.arange(8)[None], np.arange(8, 16)[None])
        last8 = np.take_along_axis(cmd[idx - 1], cols, 1)
        fut = np.minimum(idx[:, None] + np.arange(C.H)[None], e_tr[idx][:, None] - 1)
        tgt = np.take_along_axis(cmd[fut], np.repeat(cols[:, None, :], C.H, 1), 2)
        X = C.exec_features(np.full(len(idx), vi), z['k_cur'][idx], arm, z['skill'][idx], z['ts'][idx], last8,
                            z['csrc'][idx].astype(float), z['cdst'][idx].astype(float), z['ref'][idx].astype(float),
                            z['goal'][idx].astype(float), st)
        pred = np.concatenate([exe(X[i:i + 20000]) for i in range(0, len(X), 20000)]).reshape(-1, C.H, 8) + last8[:, None]
        jerr = np.abs(pred[:, :, :7] - tgt[:, :, :7]).mean((1, 2)) * 1000
        pt, _ = C.fk_both(arm, tgt[:, -1, :7])
        pp, _ = C.fk_both(arm, pred[:, -1, :7])
        terr = np.linalg.norm(pt - pp, axis=1) * 1000
        for sk in range(C.N_EXEC_SKILL):
            m = z['skill'][idx] == sk
            R['tf_joint_mrad'][C.SKILLS[sk]] = pct(jerr[m])
            R['tf_tool_mm'][C.SKILLS[sk]] = pct(terr[m])
        # ---- 2. selector decoding and 3. executor rollout, per trajectory
        for ti, (s0, T) in enumerate(z['traj'][:a.max_traj]):
            R['n_traj'] += 1
            sk_lab = z['skill'][s0:s0 + T]
            n_ops = int(z['n_rel'][s0 + T - 1])
            # true boundaries
            tb = [(t, int(sk_lab[t])) for t in range(1, T) if sk_lab[t] != sk_lab[t - 1]]
            # decoder
            skill, ts, n_rel, dec = C.SK['approach'], 0, 0, []
            t = 0
            while t < T:
                k = n_rel if skill <= C.SK['release'] else n_rel - 1
                k = int(min(max(k, 0), n_ops - 1))
                rowk = s0 + int(np.where(z['k_cur'][s0:s0 + T] == k)[0][0])
                armk = int(z['arm_cur'][rowk])
                last = cmd[s0 + t - 1] if t > 0 else cmd[s0]
                prev16 = cmd[s0 + max(t - 1 - C.H, 0)]
                xs = C.selector_features(np.array([vi]), np.array([n_rel]), np.array([skill]), np.array([ts]), q[s0 + t][None],
                                         last[None], prev16[None], np.array([armk]), z['csrc'][rowk][None].astype(float),
                                         z['cdst'][rowk][None].astype(float), z['ref'][rowk][None].astype(float),
                                         z['goal'][rowk][None].astype(float), st)
                ps = C.softmax(sel(xs)[0][:C.N_SKILL])
                name = C.SKILLS[skill]
                allowed = [name] + [s for s in C.NEXT[name] if not (s == 'approach' and n_rel >= n_ops)
                                    and not (s == 'done' and n_rel < n_ops)]
                new = C.SK[max(allowed, key=lambda s: ps[C.SK[s]])]
                if new != skill:
                    dec.append((t, new))
                    if skill == C.SK['release']:
                        n_rel += 1
                    skill, ts = new, 0
                    if skill == C.SK['done']:
                        break
                t += C.H
                ts += C.H
            seq_lab = [s for _, s in tb]
            seq_dec = [s for _, s in dec]
            R['seq_ok'] += int(seq_dec == seq_lab)
            R['done_ok'] += int(bool(dec) and dec[-1][1] == C.SK['done'])
            j = 0
            for tt, s in tb:  # match boundaries in order
                while j < len(dec) and dec[j][1] != s:
                    j += 1
                if j < len(dec):
                    R['lag_rows'].append(dec[j][0] - tt)
                    j += 1
                else:
                    R['late_or_missed'] += 1
            # ---- executor rollout on the label schedule
            last = cmd[s0].copy()
            roll = [last.copy()]
            t = 1
            while t < T - C.H:
                sk = int(sk_lab[t])
                if sk >= C.N_EXEC_SKILL:
                    break
                r = s0 + t
                armr = int(z['arm_cur'][r])
                cols_r = C.WCOLS[armr]
                xe = C.exec_features(np.array([vi]), np.array([z['k_cur'][r]]), np.array([armr]), np.array([sk]),
                                     np.array([z['ts'][r]]), last[cols_r][None], z['csrc'][r][None].astype(float),
                                     z['cdst'][r][None].astype(float), z['ref'][r][None].astype(float),
                                     z['goal'][r][None].astype(float), st)
                d = exe(xe)[0].reshape(C.H, 8)
                rows = np.repeat(last[None], C.H, 0)
                rows[:, cols_r] = last[cols_r][None] + d
                roll.extend(list(rows))
                last = rows[-1]
                t += C.H
            roll = np.array(roll)
            for kk in range(n_ops):
                rk = np.where(z['k_cur'][s0:s0 + T] == kk)[0]
                armk = int(z['arm_cur'][s0 + rk[0]])
                cl = rk[sk_lab[rk] == C.SK['close']]
                rl = rk[sk_lab[rk] == C.SK['release']]
                for rows_, key in ((cl, 'grasp'), (rl, 'place')):
                    if not len(rows_) or rows_[0] >= len(roll):
                        continue
                    r0 = rows_[0]
                    pa, ya = C.tool_pose(armk, roll[r0][C.WCOLS[armk][:7]][None])
                    pb, yb = C.tool_pose(armk, cmd[s0 + r0][C.WCOLS[armk][:7]][None])
                    e = (pa - pb)[0] * 1000
                    if key == 'grasp':
                        R['grasp_mm'].append(float(np.linalg.norm(e)))
                        R['grasp_yaw_deg'].append(float(np.degrees(abs(np.angle(np.exp(1j * (ya - yb)[0]))))))
                    else:
                        R['place_mm'].append(float(np.linalg.norm(e)))
                        R['place_xy_mm'].append(float(np.linalg.norm(e[:2])))
        for key in ('lag_rows', 'grasp_mm', 'grasp_yaw_deg', 'place_mm', 'place_xy_mm'):
            R[key] = pct(R[key])
        res[v] = R
        print(v, json.dumps(dict(tf_tool_mm_place=R['tf_tool_mm']['place'], lag=R['lag_rows'], seq_ok=R['seq_ok'],
                                 done_ok=R['done_ok'], n=R['n_traj'], missed=R['late_or_missed'], grasp_mm=R['grasp_mm'],
                                 place_xy_mm=R['place_xy_mm'])), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
