"""Export the back-arm kinematic chain from the MuJoCo proxy to nero_back_chain.json and verify kin_np against it.

Runs on Aliyun with the simulation venv (mujoco 3.15); read-only on scene.mjb, writes only into this directory.
  /nvme4/tower-challenge-training/evaluation/simulation/.venv/bin/python -I export_chain.py
Acceptance: over 2000 random in-limit configurations, |p_gc(numpy) - p_gc(mujoco)| < 1e-6 m and rotation error
< 1e-6 rad; analytic Jacobian matches mj_jac/mj_jacBody < 1e-6.  gc == E6 relabel_v6.kin gripper centre.
"""
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MJB = Path('/nvme4/tower-challenge-training/evaluation/simulation/converted/scene.mjb')
MJB_SHA = 'f283cf93'
OUT = HERE / 'nero_back_chain.json'

m = mujoco.MjModel.from_binary_path(str(MJB))
d = mujoco.MjData(m)
sha = hashlib.sha256(MJB.read_bytes()).hexdigest()
assert sha.startswith(MJB_SHA), sha
bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
JN = [f'back_joint{i}' for i in range(1, 8)]
QADR = [int(m.jnt_qposadr[jid(n)]) for n in JN]
DADR = [int(m.jnt_dofadr[jid(n)]) for n in JN]

# chain bodies from back_base_link (exclusive) to back_gripper_base (inclusive)
chain = []
b = bid('back_gripper_base')
base = bid('back_base_link')
while b != base:
    chain.append(b)
    b = int(m.body_parentid[b])
    assert b > 0, 'back_gripper_base is not below back_base_link'
chain = chain[::-1]

links = []
for b in chain:
    js = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b]
    L = dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), pos=m.body_pos[b].tolist(),
             quat=m.body_quat[b].tolist(), axis=None)
    if js:
        assert len(js) == 1 and m.jnt_type[js[0]] == mujoco.mjtJoint.mjJNT_HINGE, L['name']
        j = js[0]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        assert name in JN, name
        L.update(axis=m.jnt_axis[j].tolist(), jnt_pos=m.jnt_pos[j].tolist(), qpos0=float(m.qpos0[m.jnt_qposadr[j]]),
                 joint=name)
    links.append(L)
assert [L.get('joint') for L in links if L['axis'] is not None] == JN

mujoco.mj_kinematics(m, d)
base_R = d.xmat[base].reshape(3, 3).copy()
base_p = d.xpos[base].copy()
gb = bid('back_gripper_base')
gc_world = (d.xpos[bid('back_gripper_link1')] + d.xpos[bid('back_gripper_link2')]) / 2
gc_local = d.xmat[gb].reshape(3, 3).T @ (gc_world - d.xpos[gb])
lo = np.array([m.jnt_range[jid(n)][0] for n in JN])
hi = np.array([m.jnt_range[jid(n)][1] for n in JN])
assert all(m.jnt_limited[jid(n)] for n in JN)

OUT.write_text(json.dumps(dict(
    meta=dict(source=str(MJB), source_sha256=sha, mujoco=mujoco.__version__, frame='proxy world == v007 env, m',
              tool='gc = mean(back_gripper_link1/2 origins) at default finger qpos, in back_gripper_base frame',
              note='non-back joints at model qpos0 (lifter 0); left arm does not affect the back chain'),
    base_world=dict(R=base_R.tolist(), p=base_p.tolist()), links=links,
    tool=dict(gc_in_gripper_base=gc_local.tolist()), limits=dict(lo=lo.tolist(), hi=hi.tolist())), indent=1))

# ---- verification ---------------------------------------------------------------------------------------------------
from kin_np import BackArm, rot_log  # noqa: E402

arm = BackArm(OUT)
rng = np.random.default_rng(0)
worst = dict(p=0.0, r=0.0, J=0.0)
jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
for i in range(2000):
    q7 = lo + (hi - lo) * rng.random(7)
    d.qpos[:] = m.qpos0
    d.qpos[QADR] = q7
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    pg_mj = (d.xpos[bid('back_gripper_link1')] + d.xpos[bid('back_gripper_link2')]) / 2
    R_mj = d.xmat[gb].reshape(3, 3)
    J, pg, R = arm.jacobian(q7)
    worst['p'] = max(worst['p'], float(np.linalg.norm(pg - pg_mj)))
    worst['r'] = max(worst['r'], float(np.linalg.norm(rot_log(R @ R_mj.T))))
    if i < 200:
        mujoco.mj_jac(m, d, jacp, None, pg_mj, gb)
        mujoco.mj_jacBody(m, d, None, jacr, gb)
        Jmj = np.vstack([jacp[:, DADR], jacr[:, DADR]])
        worst['J'] = max(worst['J'], float(np.abs(J - Jmj).max()))
print(json.dumps(dict(chain=[L['name'] for L in links], gc_local=gc_local.tolist(), worst=worst)))
assert worst['p'] < 1e-6 and worst['r'] < 1e-6 and worst['J'] < 1e-6, worst

# IK round trip
fails = 0
for i in range(300):
    q_true = lo + (hi - lo) * (0.2 + 0.6 * rng.random(7))
    p_t, R_t = arm.fk(q_true)
    q_seed = np.clip(q_true + rng.normal(0, 0.05, 7), lo, hi)
    q_ik, info = arm.ik(q_seed, p_t, R_t)
    p2, R2 = arm.fk(q_ik)
    fails += not (np.linalg.norm(p2 - p_t) < 1e-4 and np.linalg.norm(rot_log(R2 @ R_t.T)) < 1e-3)
print('ik_roundtrip_failures', fails, '/ 300')
assert fails <= 3
print('EXPORT_OK', OUT, hashlib.sha256(OUT.read_bytes()).hexdigest())
