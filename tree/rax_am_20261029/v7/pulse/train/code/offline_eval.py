"""RAX-AM Task4 offline metrics on the held-out VALIDATION demos (6 per variant; never trained on). Uses the numpy
inference path (t4am_feat.NumpyMLP), i.e. exactly what the server runs.

Executor: per skill, RMS joint error (rad) of the 16-row chunk vs the demo commands, and working-arm tool-point error
(mm, FK) at chunk rows 0 / 7 / 15; features use the demo's true target offsets (privileged, offline only).
Selector: per-row boundary-class accuracy (exact and within +-2 rows), next-skill accuracy at true boundaries, and an
open-loop schedule rollout from t=0 in 16-row steps (selector state only; q from the demo): per-row skill/push label
accuracy and boundary timing error; compared to the fixed-duration schedule (mean train durations per (k, skill)).
usage: python offline_eval.py DATA_DIR/<variant> MODEL_DIR/<variant> OUT.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'rax_lib'))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from kin2 import Arm  # noqa: E402
from t4am_feat import CHUNK, N_BOUND, SKILLS, NumpyMLP, features  # noqa: E402

ARMS = {0: Arm('left'), 1: Arm('back')}


def main(data, model, outp):
    data, model = Path(data), Path(model)
    V = np.load(data / 'validation.npz')
    V = {k: V[k] for k in V.files}
    T = np.load(data / 'train.npz')
    T = {k: T[k] for k in ('skill', 'k', 'progress', 'aug', 'traj', 'bound', 'next')}
    pc = json.loads((data / 'percept.json').read_text())
    arm_of = [p["arm"] for p in pc["pushes"]]
    npush = pc["n_push"]
    LEGAL = {0: {1}, 1: {2}, 2: {3, 4}, 3: {4, 1, 5}, 4: {3, 1, 5}}
    ex, se = NumpyMLP(model / 'executor.npz'), NumpyMLP(model / 'selector.npz')
    qm, qs, ysc = ex.extra['q_mean'], ex.extra['q_std'], ex.extra['y_scale']
    res = dict(variant=pc['variant'], executor={}, selector={})
    # ---------------- executor
    idx = np.arange(0, len(V['cmd']), 4)
    X = features(V['qin'][idx], V['skill'][idx], V['k'][idx], V['progress'][idx], V['offset'][idx], qm, qs)
    P = (ex(X) * ysc).reshape(len(idx), CHUNK, 16) + V['qin'][idx, None]
    w = np.minimum(idx[:, None] + np.arange(CHUNK)[None], V['ep_end'][idx, None] - 1)
    Y = V['cmd'][w]
    jerr = P - Y
    joints = np.r_[0:7, 8:15]
    for s in range(5):
        m = V['skill'][idx] == s
        if not m.any():
            continue
        e = jerr[m][:, :, joints]
        tool = []
        for j in np.nonzero(m)[0][::4]:
            a = ARMS[arm_of[V['k'][idx[j]]]]
            tool.append([1000 * np.linalg.norm(a.fk(P[j, r, a.cols])[0] - a.fk(Y[j, r, a.cols])[0]) for r in (0, 7, 15)])
        tool = np.array(tool)
        res['executor'][SKILLS[s]] = dict(n=int(m.sum()), rms_rad=float(np.sqrt((e ** 2).mean())),
                                          max_abs_rad=float(np.abs(e).max()), p95_abs_rad=float(np.quantile(np.abs(e), 0.95)),
                                          tool_mm_mean_r0_r7_r15=tool.mean(0).round(3).tolist(),
                                          tool_mm_p95_r15=float(np.quantile(tool[:, 2], 0.95)), tool_mm_max=float(tool.max()))
    # ---------------- selector (per-row)
    X = features(V['qin'], V['skill'], V['k'], V['progress'], V['offset'], qm, qs)
    O = se(X)
    pb = O[:, :N_BOUND].argmax(1)
    pn = O[:, N_BOUND:].argmax(1)
    b = V['bound']
    res['selector']['bound_acc'] = float((pb == b).mean())
    res['selector']['bound_acc_pm2'] = float((np.abs(pb - b) <= 2).mean())
    mb = b > 0
    res['selector']['bound_change_rows'] = int(mb.sum())
    res['selector']['bound_acc_on_change_rows'] = float((pb[mb] == b[mb]).mean())
    res['selector']['next_acc_on_change_rows'] = float((pn[mb] == V['next'][mb]).mean())
    # ---------------- open-loop schedule rollout per validation demo
    # fixed-duration baseline: mean train-demo duration per (k, skill)
    dur = {}
    Td = T['aug'] == 0
    for tr in np.unique(T['traj'][Td]):
        m = (T['traj'] == tr)
        sk, kk, pr = T['skill'][m], T['k'][m], T['progress'][m]
        ch = np.nonzero(np.diff(kk * 10 + sk) != 0)[0]
        ends = list(ch) + [len(sk) - 1]
        for e in ends:
            dur.setdefault((int(kk[e]), int(sk[e])), []).append(int(pr[e]) + 1)
    dur = {k: float(np.mean(v)) for k, v in dur.items()}
    order_by_k = {}
    for (kk, sk) in dur:
        order_by_k.setdefault(kk, []).append(sk)
    roll = []
    for tr in np.unique(V['traj']):
        m = np.nonzero(V['traj'] == tr)[0]
        q, lab_true = V['qin'][m], V['k'][m] * 10 + V['skill'][m]
        n = len(m)
        for mode in ('learned', 'fixed'):
            s, k, p, t = 0, 0, 0, 0
            visited = set()
            pred = np.zeros(n, int)
            fixed_seq = None
            if mode == 'fixed':
                # the demo-mean schedule in the true phase order of the first validation trajectory (order is fixed)
                seq = []
                lt = lab_true
                for i in range(n):
                    if i == 0 or lt[i] != lt[i - 1]:
                        seq.append((int(lt[i] // 10), int(lt[i] % 10)))
                fixed_seq = seq
                fi = 0
            done_at = None
            while t < n:
                if mode == 'learned':
                    x = features(q[t], s, k, p, V['offset'][m[t]], qm, qs)
                    o = se(x)[0]
                    bi = int(o[:N_BOUND].argmax())
                    # same legal-order constraint as the served policy (policy_t4am.select)
                    legal = set(LEGAL[s]) - (visited & {3, 4})
                    if s != 0:
                        legal = {c for c in legal if not (c == 1 and k + 1 >= npush) and not (c == 5 and k + 1 < npush)}
                    nx = max(legal, key=lambda c: o[N_BOUND + c]) if legal else None
                    if nx is None:
                        bi = 0
                else:
                    kk, sk = fixed_seq[fi]
                    L = dur.get((kk, sk), 1e9) if sk != 0 else dur.get((0, 0), 93)
                    bi = int(np.ceil(L - p)) if L - p <= CHUNK else 0
                    bi = min(max(bi, 1), CHUNK) if L - p <= CHUNK else 0
                    nx = fixed_seq[fi + 1][1] if fi + 1 < len(fixed_seq) else 5
                pred[t:t + CHUNK] = k * 10 + s
                if bi > 0:
                    if bi < CHUNK:
                        pred[t + bi:t + CHUNK] = (k + (nx == 1 and s != 0)) * 10 + nx
                    if nx == 5:
                        done_at = t + bi
                        pred[t + bi:] = 99
                        break
                    if nx == 1 and s != 0:
                        visited = set()
                        k += 1
                    s, p = nx, CHUNK - bi
                    visited.add(nx)
                    if mode == 'fixed':
                        fi += 1
                else:
                    p += CHUNK
                t += CHUNK
            pred = pred[:n]
            # boundary timing errors
            tb = [i for i in range(1, n) if lab_true[i] != lab_true[i - 1]]
            pbd = [i for i in range(1, n) if pred[i] != pred[i - 1]]
            errs = []
            for i in tb:
                lab = lab_true[i]
                cand = [j for j in pbd if pred[j] == lab]
                errs.append(min((abs(j - i) for j in cand), default=999))
            roll.append(dict(traj=int(tr), mode=mode, label_acc=float((pred == lab_true).mean()),
                             boundary_err_rows_mean=float(np.mean(errs)), boundary_err_rows_max=int(np.max(errs)),
                             n_boundaries=len(tb), done_at=done_at, demo_len=n))
    res['selector']['rollout'] = roll
    for mode in ('learned', 'fixed'):
        r = [x for x in roll if x['mode'] == mode]
        res['selector'][f'rollout_{mode}'] = dict(label_acc=float(np.mean([x['label_acc'] for x in r])),
                                                  boundary_err_mean=float(np.mean([x['boundary_err_rows_mean'] for x in r])),
                                                  boundary_err_max=int(max(x['boundary_err_rows_max'] for x in r)))
    Path(outp).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(executor=res['executor'], selector={k: v for k, v in res['selector'].items() if k != 'rollout'}), indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
