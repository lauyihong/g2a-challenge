"""RAX-AM Task1-3 feature/label builder (CPU). Reads ONLY the lowdim_v1 export of the official demos (train split for
training; validation split with --split validation for held-out offline metrics; the test split is never opened).

Per demo (one trajectory = the demo itself, copy 0) plus M augmented copies (copy 1..M):
  * labels per row from the demo's sim/task_phase + sim/active_block (training-only privileged labels, AGENTS exception 2):
    skill (approach, close, lift, transport, place, release, retreat, settle, park, done), rows since the skill began
    (ts), completed releases (n_rel), current op (k_cur), arm of the current op and arm of the next op to run;
  * conditioning per op: source offset (dx, dy, dyaw) of the target block at its approach start vs the template's
    reference pose (the quantity RAX perceive_source measures at inference) and the hindsight landing shift (the block's
    xy at the end of its op minus the template goal; at inference the measured destination foundation shift);
  * augmented copies: RAX's own rigid retargeting + IK (rax_t123 controller_t123.retarget, copied maths) of every op's
    working-arm path onto a random source offset (+-22 mm / +-12 deg; half the draws Gaussian 7 mm / 4 deg) and one
    random destination shift per copy (+-8 mm), as teacher samples for offsets the demos rarely show. The observed
    joints of a copy are the demo's plus the command change (the demo's tracking error is kept).
  * teacher relabel (RAX v4, constants LEFT_GRIP_HOLD_M): while the LEFT arm holds a block (lift start to release) its
    gripper command is at most 30 mm (cosine ramp 0.5 s) in every copy including copy 0.
  * 64 hold rows labelled 'done' are appended after the demo's end.
Output: OUT/<split>_<variant>.npz (float32 arrays, row-aligned) + OUT/<split>_<variant>.json (provenance, sha256).
usage: python -I -B build_data.py LOWDIM PERCREF_JSON OUT --split train|validation [--copies 8] [--workers 48]
"""
import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'bundle_src'))
import am_core as C  # noqa: E402
from geom import yaw_of  # noqa: E402
from kin2 import Arm  # noqa: E402

PH = dict(approach=1, close=3, lift=5, transport=6, place=7, release=8, retreat=9, settle=10, park=12)
ARMS = {0: Arm('left'), 1: Arm('back')}
N_DONE = 64
BLEND_IN_ROWS, END_RAMP_MIN_ROWS, IK_MAX_ERR_M = 30, 30, 0.0005
LEFT_GRIP_HOLD_M, LEFT_GRIP_RAMP_ROWS = 0.030, 15
NULL_PULL = 0.3


def op_frames(ph, ab, bi):  # copied from rax_t123_20261027/export/prior_plan_t123.py
    idx = np.arange(len(ph))
    c = int(np.where((ph == PH['close']) & (ab == bi))[0][0])
    a = c
    while a > 0 and ph[a - 1] == PH['approach']:
        a -= 1
    f = dict(approach=a, close=c)
    for n in ('lift', 'transport', 'place', 'release'):
        f[n] = int(np.where((ph == PH[n]) & (ab == bi) & (idx >= c))[0][0])
    r = f['release']
    nxt = np.where((ph == PH['close']) & (idx > r))[0]
    for n in ('retreat', 'settle', 'park'):
        j = np.where((ph == PH[n]) & (idx > r))[0]
        if len(j) and (not len(nxt) or j[0] < nxt[0]):
            f[n] = int(j[0])
    return f


def _ramp(i, a, b):
    if b <= a:
        return (i >= a).astype(float)
    w = np.clip((i - a) / (b - a), 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * w)


def weights(f, r0, r1):  # rax_t123 controller_t123.weights
    n = r1 - r0
    i = np.arange(n)
    a, c, tr, pl = f['approach'] - r0, f['close'] - r0, f['transport'] - r0, f['place'] - r0
    end = f.get('park', f.get('settle', r1 - 1)) - r0
    pk = min(end, n - 1 - END_RAMP_MIN_ROWS)
    w_in = _ramp(i, a, c - BLEND_IN_ROWS)
    alpha = _ramp(i, tr, pl)
    return w_in * (1 - alpha), alpha * (1 - _ramp(i, pk, n - 1))


def retarget(rows, arm_id, f, r0, r1, ref, dxy, dyaw, dst):
    """rax_t123 controller_t123.retarget on an arbitrary demo segment: tool path moved with the source block (planar
    shift dxy + yaw dyaw about the block's own position ref) up to the lift, blended to the destination shift dst over
    the transport, held through place / release / retreat, removed before the next op; IK seeded at the demo row."""
    arm = ARMS[arm_id]
    rows = rows.copy()
    c, s = np.cos(dyaw), np.sin(dyaw)
    Rz2 = np.array([[c, -s], [s, c]])
    sh_d = np.r_[dst[0], dst[1], 0.0]
    w_src, w_dst = weights(f, r0, r1)
    carry = np.zeros(7)
    rej = 0
    for i in range(len(rows)):
        ws, wd = w_src[i], w_dst[i]
        if ws < 1e-6 and wd < 1e-6:
            carry = np.zeros(7)
            continue
        qt = rows[i, arm.cols].copy()
        p, Rt = arm.fk(qt)
        ps = p.copy()
        ps[:2] = Rz2 @ (p[:2] - ref[:2]) + ref[:2] + dxy
        p2 = p + ws * (ps - p) + wd * sh_d
        a = ws * dyaw
        Rw = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]]) @ Rt
        qn, info = arm.ik(qt + carry, p2, Rw, iters=60)
        if info['err_p'] > IK_MAX_ERR_M:
            qn, info = arm.ik(qt + carry, p2, Rw, iters=200)
        if info['err_p'] > IK_MAX_ERR_M:
            rej += 1
            qn = qt + carry
        else:  # (rax-am addition) pull the 7-dof arm's null-space drift back toward the demo row, then re-solve: RAX's
            # carried seed lets the redundant arm drift (up to 0.2 rad) and its carry reset at the segment end jumps
            J, _, _ = arm.jacobian(qn)
            N = np.eye(7) - np.linalg.pinv(J) @ J
            q2 = np.clip(qn + NULL_PULL * (N @ (qt - qn)), arm.lo, arm.hi)
            q3, i3 = arm.ik(q2, p2, Rw, iters=30)
            if i3['err_p'] <= IK_MAX_ERR_M:
                qn = q3
        carry = qn - qt
        rows[i, arm.cols] = qn
    return rows, rej


def hold_tight(rows, f, r0):  # rax_t123 v4 (left arm only)
    a, b = f['lift'] - r0, f['release'] - r0
    tpl = rows[a:b, 7].copy()
    w = _ramp(np.arange(a, b), a, a + LEFT_GRIP_RAMP_ROWS)
    rows[a:b, 7] = np.minimum(tpl, tpl + w * (LEFT_GRIP_HOLD_M - tpl))
    return rows


def labels(ph, ab, ops):
    T = len(ph)
    sk = np.zeros(T, int)
    prev = C.SK['approach']
    for t in range(T):
        p = int(ph[t])
        if p in C.PHASE2SKILL:
            prev = C.SK[C.PHASE2SKILL[p]]
        sk[t] = prev  # phase 0 (one-row op boundary marker) keeps the previous skill
    ts = np.zeros(T, int)
    for t in range(1, T):
        ts[t] = ts[t - 1] + 1 if sk[t] == sk[t - 1] else 0
    rel_done = [o['f']['retreat'] for o in ops]
    n_rel = np.searchsorted(np.sort(rel_done), np.arange(T), side='right')
    bounds = [o['r0'] for o in ops] + [T]
    k_cur = np.searchsorted(np.array(bounds[1:]), np.arange(T), side='right')
    k_cur = np.minimum(k_cur, len(ops) - 1)
    arms = [o['arm'] for o in ops]
    arm_cur = np.array([arms[k] for k in k_cur])
    arm_next = np.array([arms[n] if n < len(ops) else 2 for n in n_rel])
    return sk, ts, n_rel, k_cur, arm_cur, arm_next


def process(job):
    f, split, variant, vi, percref, copies, seed = job
    A = json.loads(Path(f).read_text())
    assert A['split'] == split and split in ('train', 'validation')
    z = np.load(Path(f).with_suffix('.npz'))
    cmd0, q, B = z['cmd'].astype(np.float64), z['qpos'].astype(np.float64), z['block_poses'].astype(np.float64)
    ph, ab = z['task_phase'], z['active_block']
    T = len(cmd0)
    PR = percref[variant]
    ops = []
    for k, t in enumerate(A['target_mapping']):
        bi = int(t['block_index'])
        op = PR['ops'][k]
        assert op['block_index'] == bi and op['arm'] == int(t['arm'])
        fr = op_frames(ph, ab, bi)
        ops.append(dict(bi=bi, arm=int(t['arm']), f=fr, r0=fr['approach'] if k else 0))
    for k, o in enumerate(ops):
        o['r1'] = ops[k + 1]['r0'] if k + 1 < len(ops) else T
        o['pose'] = B[o['f']['approach'], o['bi']]
        o['land'] = B[o['r1'] - 1, o['bi'], :2]
    sk, ts, n_rel, k_cur, arm_cur, arm_next = labels(ph, ab, ops)
    ref = np.array([PR['ops'][k]['ref'] for k in range(len(ops))])
    goal = np.array([PR['ops'][k]['goal'] for k in range(len(ops))])
    out = []
    rng = np.random.default_rng(seed)
    for m in range(copies + 1):
        cmd = cmd0.copy()
        if m == 0:
            dd = np.zeros(2)
        else:
            dd = rng.uniform(-0.008, 0.008, 2)
        csrc, cdst, rejs = [], [], []
        for k, o in enumerate(ops):
            if m == 0:
                dxy, dyaw = np.zeros(2), 0.0
            elif rng.random() < 0.5:
                dxy = np.clip(rng.normal(0, 0.007, 2), -0.022, 0.022)
                dyaw = float(np.clip(rng.normal(0, np.radians(4)), -np.radians(12), np.radians(12)))
            else:
                dxy = rng.uniform(-0.022, 0.022, 2)
                dyaw = float(rng.uniform(-np.radians(12), np.radians(12)))
            seg = cmd[o['r0']:o['r1']]
            rej = 0
            if m > 0:
                seg, rej = retarget(seg, o['arm'], o['f'], o['r0'], o['r1'], o['pose'], dxy, dyaw, dd)
            if o['arm'] == 0:
                seg = hold_tight(seg, o['f'], o['r0'])
            cmd[o['r0']:o['r1']] = seg
            pose_y = yaw_of(o['pose'][3:])
            dy_ = np.arctan2(np.sin(pose_y + dyaw - ref[k, 3]), np.cos(pose_y + dyaw - ref[k, 3]))
            csrc.append([o['pose'][0] + dxy[0] - ref[k, 0], o['pose'][1] + dxy[1] - ref[k, 1], dy_])
            cdst.append((o['land'] + dd - goal[k, :2]).tolist())
            rejs.append(rej)
        qa = q.copy()
        jc = np.r_[0:7, 8:15]
        qa[:, jc] = q[:, jc] + (cmd[:, jc] - cmd0[:, jc])
        # append the 'done' hold rows
        cmd_e = np.concatenate([cmd, np.repeat(cmd[-1:], N_DONE, 0)])
        q_e = np.concatenate([qa, np.repeat(qa[-1:], N_DONE, 0)])
        sk_e = np.r_[sk, np.full(N_DONE, C.SK['done'])]
        ts_e = np.r_[ts, (ts[-1] + 1 + np.arange(N_DONE)) if sk[-1] == C.SK['done'] else np.arange(N_DONE)]
        nrel_e = np.r_[n_rel, np.full(N_DONE, len(ops))]
        kc_e = np.r_[k_cur, np.full(N_DONE, len(ops) - 1)]
        ac_e = np.r_[arm_cur, np.full(N_DONE, ops[-1]['arm'])]
        an_e = np.r_[arm_next, np.full(N_DONE, 2)]
        csrc, cdst = np.array(csrc), np.array(cdst)
        bad_op = np.array([r > 5 for r in rejs])
        out.append(dict(cmd=cmd_e, q=q_e, skill=sk_e, ts=ts_e, n_rel=nrel_e, k_cur=kc_e, arm_cur=ac_e, arm_next=an_e,
                        csrc=csrc[kc_e], cdst=cdst[kc_e], ref=ref[kc_e], goal=goal[kc_e],
                        valid=~bad_op[kc_e], copy=np.full(len(cmd_e), m), rej=rejs,
                        src_all=csrc, dst_all=cdst))
    return Path(f).stem, vi, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lowdim')
    ap.add_argument('percref')
    ap.add_argument('out')
    ap.add_argument('--split', required=True, choices=['train', 'validation'])
    ap.add_argument('--copies', type=int, default=8)
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--variants', default=','.join(C.VARIANTS))
    ap.add_argument('--limit', type=int, default=0, help='debug: demos per variant')
    ap.add_argument('--val-copies', type=int, default=0, help='validation only: RAX-retargeted held-out copies (offline metrics)')
    a = ap.parse_args()
    percref = json.loads(Path(a.percref).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    copies = a.copies if a.split == 'train' else a.val_copies
    for v in a.variants.split(','):
        vi = C.VARIANTS.index(v)
        files = []
        for f in sorted((Path(a.lowdim) / v).glob('episode_*.json')):
            if json.loads(f.read_text())['split'] == a.split:  # the export holds train + validation only (test_opened 0)
                files.append(str(f))
        if a.limit:
            files = files[:a.limit]
        seeds = [int(hashlib.sha256(f'{v}/{Path(f).stem}'.encode()).hexdigest()[:8], 16) for f in files]
        with Pool(min(a.workers, len(files))) as pool:
            res = pool.map(process, [(f, a.split, v, vi, percref, copies, s) for f, s in zip(files, seeds)])
        cols = {}
        tid, demo_names, rejs = [], [], []
        n = 0
        for di, (stem, _, trajs) in enumerate(res):
            demo_names.append(stem)
            for tr in trajs:
                T = len(tr['cmd'])
                for key in ('cmd', 'q', 'skill', 'ts', 'n_rel', 'k_cur', 'arm_cur', 'arm_next', 'csrc', 'cdst', 'ref',
                            'goal', 'valid', 'copy'):
                    cols.setdefault(key, []).append(tr[key])
                cols.setdefault('demo', []).append(np.full(T, di))
                cols.setdefault('t', []).append(np.arange(T))
                tid.append((n, T))
                n += T
                rejs.append(tr['rej'])
        arrs = {k: np.concatenate(v_) for k, v_ in cols.items()}
        for k in ('cmd', 'q', 'csrc', 'cdst', 'ref', 'goal'):
            arrs[k] = arrs[k].astype(np.float32)
        arrs['traj'] = np.array(tid)
        p = out / f'{a.split}_{v}.npz'
        np.savez(p, **arrs)
        rj = np.array([r for rr in rejs for r in rr])
        info = dict(variant=v, split=a.split, demos=demo_names, n_traj=len(tid), rows=int(n), copies=copies,
                    ik_rejected_rows_per_op=dict(max=int(rj.max()), mean=float(rj.mean()), ops_over5=int((rj > 5).sum()),
                                                 ops=int(len(rj))),
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(), lowdim_manifest='lowdim_v1 707195ad')
        (out / f'{a.split}_{v}.json').write_text(json.dumps(info, indent=1))
        print('BUILT', v, a.split, info['n_traj'], info['rows'], info['ik_rejected_rows_per_op'], flush=True)


if __name__ == '__main__':
    main()
