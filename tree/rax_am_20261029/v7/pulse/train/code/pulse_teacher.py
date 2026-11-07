"""[v7t4 pulse] TRAINING-TIME TEACHER ONLY (not part of the served bundle). Edits a demonstration so that the push of selected targets is a 'raise, then segment' stroke, and the executor / selector are retrained on the edited rows and labels.
Edit, in the tool frame of the pushing arm (damped least squares, orientation held), on the demo's own command rows:
  phases: {"op":"adv","to":S_mm,"zr":mm_per_row}  nominal rows advance until the label s reaches S_mm (null: stroke end); height offset grows by zr per row
          {"op":"adv","to":S_mm,"zto":mm}         same, but the height offset is linear in the label s and reaches zto at s = S_mm
          {"op":"move","n":N,"dd":mm,"dz":mm}     nominal rows frozen; over N rows the along-push offset goes to dd, the height offset to dz (omitted: unchanged)
          {"op":"wait","n":N}                     nominal rows frozen, offsets held
  label s = (FK(cmd).xy - target centre at the push's approach start) . d - A_CMD, the commanded tool position along the push relative to first contact.
After the phases the nominal rows run to the stroke end with the offsets held, and the offsets fade over FADE rows into what follows. Everything later is the demo, shifted in time.
Measured q of the edited rows: delayed command + the demo's slowly varying tracking residual at the same nominal row, qin[t] = cmd_new[t-D] + (qpos[tau(t)] - cmd[tau(t)-D]). Outside an edit this returns the demo's qpos exactly. Gripper columns keep the demo's.
Block poses, phase frames and row bounds follow the time map tau, so labels(), offsets() and the retargeting of build_data.py work on the edited demo unchanged."""
import numpy as np

from kin2 import Arm

ARMS = {0: Arm('left'), 1: Arm('back')}
A_CMD = {1: -0.079, 0: -0.110}
LAM = 1e-4
D = 7
FADE = 30
EZ = np.r_[0, 0, 1.0, 0, 0, 0]


def dirs(arm, q7, d):
    J, _, _ = arm.jacobian(q7)
    A = J @ J.T + LAM * np.eye(6)
    return J.T @ np.linalg.solve(A, EZ), J.T @ np.linalg.solve(A, np.r_[d, 0, 0, 0])


def smooth(x):
    return x * x * (3 - 2 * x)


def rule_for(rules, arm, layer, k):
    for r in rules:
        if r.get('arm') is not None and r['arm'] != arm:
            continue
        if r.get('layer') is not None and r['layer'] != layer:
            continue
        if r.get('ks') is not None and k not in r['ks']:
            continue
        return r
    return None


def edit(d, layers, rules):
    """-> new demo dict (same keys), info list per edited push. d is not changed."""
    cmd, qpos, blocks = d['cmd'], d['qpos'], d['blocks']
    n = len(cmd)
    out_cmd, out_tau = [], []
    info = []
    cur = 0

    def layer_of(b):
        return next(i for i, l in enumerate(layers) if b in l)

    for sg in d['segs']:
        r = rule_for(rules, sg['arm'], layer_of(sg['block_index']), sg['k'])
        if r is None:
            continue
        arm = ARMS[sg['arm']]
        dv = np.array(sg['direction'], float)
        dv[2] = 0
        dv /= np.linalg.norm(dv)
        c0 = blocks[sg['row0'], sg['block_index'], :2]
        t0, t1 = sg['row0'], sg['row1']
        s = np.array([(arm.fk(cmd[t, arm.cols])[0][:2] - c0) @ dv[:2] for t in range(t0, t1)]) - A_CMD[sg['arm']]
        t_end = t0 + int(np.argmax(s))
        t_a = t0 + int(np.argmax(s >= r.get('s_start', -14.0) / 1000))
        assert t_a >= cur

        def lab(tau):
            return float(s[min(tau - t0, len(s) - 1)])
        for t in range(cur, t_a):
            out_cmd.append(cmd[t])
            out_tau.append(t)
        tau, dz, dd = t_a, 0.0, 0.0
        i_row = len(out_cmd)

        def emit():
            q = cmd[tau].copy()
            if dz != 0.0 or dd != 0.0:
                a, b = dirs(arm, q[arm.cols], dv)
                q[arm.cols] += dz * a + dd * b
            out_cmd.append(q)
            out_tau.append(tau)
        catch = None
        for ph in r['phases']:
            if ph['op'] == 'adv':
                to, zr, zto = ph.get('to'), ph.get('zr', 0.0) / 1000, ph.get('zto')
                s0_, dz0_ = lab(tau), dz
                while tau < t_end and (to is None or lab(tau) < to / 1000):
                    tau += 1
                    if zto is None:
                        dz += zr
                    else:  # height offset linear in the label s, reaches zto (mm) at s = to
                        dz = dz0_ + (zto / 1000 - dz0_) * float(np.clip((lab(tau) - s0_) / max(to / 1000 - s0_, 1e-6), 0.0, 1.0))
                    emit()
            elif ph['op'] == 'move':
                if catch is None:
                    catch = len(out_cmd)
                nn = ph['n']
                dd0, dz0 = dd, dz
                dd1 = ph['dd'] / 1000 if 'dd' in ph else None
                dz1 = ph['dz'] / 1000 if 'dz' in ph else None
                for i in range(1, nn + 1):
                    x = smooth(i / nn)
                    if dd1 is not None:
                        dd = dd0 + (dd1 - dd0) * x
                    if dz1 is not None:
                        dz = dz0 + (dz1 - dz0) * x
                    emit()
            elif ph['op'] == 'wait':
                for _ in range(ph['n']):
                    emit()
        peak = dz
        while tau < t_end:
            tau += 1
            emit()
        dz0, dd0 = dz, dd
        for i in range(1, FADE + 1):
            tau += 1
            dz, dd = dz0 * (1 - i / FADE), dd0 * (1 - i / FADE)
            emit()
        cur = tau + 1
        info.append(dict(k=sg['k'], t_a=int(t_a), t_end=int(t_end), push_frame=int(sg['frames']['push']), first_new=int(i_row), catch_new=None if catch is None else int(catch), s_end=float(s[t_end - t0]), n_added=len(out_cmd) - cur))
    for t in range(cur, n):
        out_cmd.append(cmd[t])
        out_tau.append(t)
    cmd2 = np.array(out_cmd)
    tau = np.array(out_tau)
    assert (np.diff(tau) >= 0).all() and tau[0] == 0 and tau[-1] == n - 1
    N = len(cmd2)
    q2 = qpos[tau].copy()
    j = np.r_[0:7, 8:15]
    for t in range(D, N):
        q2[t, j] = cmd2[t - D, j] + qpos[tau[t], j] - cmd[max(tau[t] - D, 0), j]

    def mp(f):
        return int(min(np.searchsorted(tau, f), N - 1))
    segs = []
    for sg in d['segs']:
        s2 = dict(sg)
        s2['frames'] = {p: mp(v) for p, v in sg['frames'].items()}
        s2['row0'] = mp(sg['row0'])
        s2['row1'] = mp(sg['row1']) if sg['row1'] < n else N
        segs.append(s2)
    for x, sg0, sg1 in ((x, d['segs'][x['k']], segs[x['k']]) for x in info):
        x['push_new'] = sg1['frames']['push']
    out = dict(d)
    out.update(cmd=cmd2, qpos=q2, blocks=blocks[tau], segs=segs, tau=tau, pulse_info=info)
    return out
