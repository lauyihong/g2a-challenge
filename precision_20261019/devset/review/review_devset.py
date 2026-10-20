"""Independent adversarial re-derivation of the devset_pose_v1 scenes (reviewer; does not import the generator)."""
import hashlib, json, pathlib, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = pathlib.Path('/root/autodl-tmp/tower_sim/precision_20261019/devset')
V = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
S = D / 'scenes'
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
fails = []


def chk(c, msg):
    if not c:
        fails.append(msg)
        print('FAIL', msg)


raw = (S / 'MANIFEST.json').read_bytes()
msha = hashlib.sha256(raw).hexdigest()
man = json.loads(raw)
print('manifest sha', msha)
chk(msha == 'e96fb204b4392bd184bb95cdc0a83139366251d9f66c437a6d7a7a4c4c2f1a07', 'manifest pinned sha')
chk((S / 'MANIFEST.json.sha256').read_text().split()[0] == msha, 'sidecar')
vman = json.loads((V / 'scenes' / 'MANIFEST.json').read_text())
dp = json.loads(pathlib.Path('/root/autodl-tmp/tower_sim/reference/protocol/data_protocol.json').read_text())['split']
val = sorted(e.split('_')[1] for e in dp['validation'])
test = sorted(e.split('_')[1] for e in dp['test'])
train = sorted(e.split('_')[1] for e in dp['train'])
print('val', val)
cfg = json.loads((V / 'official_config_v007.json').read_text())['official']['block']
fixed = np.array(cfg['block_fixed_on_table'], bool)
RANGES = {'shifted': (15, 10, 'assembly'), 'irregular': (8, 5, 'layer'), 'combined': (10, 8, 'assembly')}
CASE_ORDER = ['shifted', 'irregular', 'combined']
BASES = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
chk(BASES == val, 'bases == validation split')
chk(not set(BASES) & set(test) and not set(BASES) & set(train), 'disjoint')
hm = np.array([0.150, 0.050, 0.030]) / 2
seeds = []
stats = {c: {'maxxy': 0, 'maxyaw': 0, 'min_margin_mm': 1e9, 'max_dz_mm': 0, 'max_pos_err': 0, 'max_q_err': 0} for c in RANGES}


def top_h(pose, xy):
    R = Rot.from_quat(pose[3:]).as_matrix()
    n = R[:, 2]
    p0 = np.asarray(pose[:3]) + R @ [0, 0, hm[2]]
    return p0[2] - (n[0] * (xy[0] - p0[0]) + n[1] * (xy[1] - p0[1])) / n[2]


def margin_on(upper, lower, half_l):
    R = Rot.from_quat(lower[3:]).as_matrix()
    loc = R.T @ (np.asarray(upper[:3]) - np.asarray(lower[:3]))
    return min(half_l[0] - abs(loc[0]), half_l[1] - abs(loc[1]))


n_ok = 0
for ln in (S / 'SHA256SUMS').read_text().split('\n'):
    if not ln.strip():
        continue
    h, name = ln.split(None, 1)
    name = name.strip()
    chk(sha(S / name) == h, f'SHA256SUMS {name}')
    n_ok += 1
print('SHA256SUMS entries verified', n_ok)
for sid, rec in sorted(man['scenes'].items()):
    p = S / f'{sid}.json'
    chk(sha(p) == rec['sha256'], f'{sid} sha')
    s = json.loads(p.read_text())
    _, base_id, case = sid.split('_')
    braw = (V / 'scenes' / f'{base_id}.json').read_bytes()
    chk(hashlib.sha256(braw).hexdigest() == vman[base_id]['sha256'] == man['bases'][base_id]['sha256'], f'{sid} base sha')
    b = json.loads(braw)
    for k in ('qpos0', 'cmd0', 'target_mapping', 'block_ids'):
        chk(s[k] == b[k], f'{sid} {k} equal base')
    P0 = np.array(b['block_poses0'])
    P = np.array(s['block_poses0'])
    chk(np.array_equal(P[fixed], P0[fixed]), f'{sid} fixed equal')
    d = s['dev']
    slot = 3 * BASES.index(base_id) + CASE_ORDER.index(case)
    chk(d['seed'] == 910000 + 100 * slot + d['attempt'], f'{sid} seed rule')
    seeds.append(d['seed'])
    r_xy, r_yaw, mode = RANGES[case]
    rng = np.random.default_rng(d['seed'])
    mov = sorted(np.nonzero(~fixed)[0].tolist(), key=lambda i: P0[i, 2])
    E = P0.copy()
    if mode == 'assembly':
        dx, dy = rng.uniform(-r_xy, r_xy, 2)
        yaw = rng.uniform(-r_yaw, r_yaw)
        sa = d['sampled']['assembly']
        chk(np.allclose([dx, dy, yaw], [sa['dx_mm'], sa['dy_mm'], sa['yaw_deg']], atol=0, rtol=0), f'{sid} sampled reproduce')
        Rz = Rot.from_euler('z', yaw, degrees=True)
        piv = P0[mov, :2].mean(0)
        for i in mov:
            v = np.r_[P0[i, :2] - piv, 0]
            E[i, :2] = piv + Rz.apply(v)[:2] + np.array([dx, dy]) / 1000
            E[i, 3:] = (Rz * Rot.from_quat(P0[i, 3:])).as_quat()
        vals = [(dx, dy, yaw)]
    else:
        vals = []
        for i in mov:
            dx, dy = rng.uniform(-r_xy, r_xy, 2)
            yaw = rng.uniform(-r_yaw, r_yaw)
            sl = d['sampled']['layers'][str(i)]
            chk(np.allclose([dx, dy, yaw], [sl['dx_mm'], sl['dy_mm'], sl['yaw_deg']], atol=0, rtol=0), f'{sid} sampled reproduce L{i}')
            Rz = Rot.from_euler('z', yaw, degrees=True)
            E[i, :2] = P0[i, :2] + np.array([dx, dy]) / 1000
            E[i, 3:] = (Rz * Rot.from_quat(P0[i, 3:])).as_quat()
            vals.append((dx, dy, yaw))
        l1, l2 = mov
        E[l2, 2] = P0[l2, 2] + top_h(E[l1], E[l2, :2]) - top_h(P0[l1], P0[l2, :2])
    for (dx, dy, yaw) in vals:
        chk(abs(dx) <= r_xy and abs(dy) <= r_xy and abs(yaw) <= r_yaw, f'{sid} in range')
        st = stats[case]
        st['maxxy'] = max(st['maxxy'], abs(dx), abs(dy))
        st['maxyaw'] = max(st['maxyaw'], abs(yaw))
    pos_err = np.abs(E[:, :3] - P[:, :3]).max()
    qd = max(min(np.abs(E[i, 3:] - P[i, 3:]).max(), np.abs(E[i, 3:] + P[i, 3:]).max()) for i in range(8))
    st = stats[case]
    st['max_pos_err'] = max(st['max_pos_err'], pos_err)
    st['max_q_err'] = max(st['max_q_err'], qd)
    chk(pos_err < 1e-9 and qd < 1e-9, f'{sid} independent pose reconstruction ({pos_err:.2e}, {qd:.2e})')
    st['max_dz_mm'] = max(st['max_dz_mm'], abs(P[mov, 2] - P0[mov, 2]).max() * 1000)
    l1, l2 = mov
    m2 = margin_on(P[l2], P[l1], hm) * 1000
    srcb = [i for i in range(6) if b['block_ids'][i].startswith('source_base')]
    chk(all(np.allclose(P[i, 3:], [0, 0, 0, 1]) for i in srcb), f'{sid} source bases identity')
    xs, ys = P[srcb, 0], P[srcb, 1]
    xmin, xmax = xs.min() - hm[0], xs.max() + hm[0]
    ymin, ymax = ys.min() - hm[1], ys.max() + hm[1]
    m1 = min(P[l1, 0] - xmin, xmax - P[l1, 0], P[l1, 1] - ymin, ymax - P[l1, 1]) * 1000
    st['min_margin_mm'] = min(st['min_margin_mm'], m1, m2)
    dst = [i for i in range(6) if b['block_ids'][i].startswith('destination')]
    dmin = min(np.linalg.norm(P[l][:2] - P[j][:2]) for l in mov for j in dst) * 1000
    chk(dmin > 150, f'{sid} far from destination ({dmin:.0f} mm)')
    chk(all(tm['goal'] == btm['goal'] for tm, btm in zip(s['target_mapping'], b['target_mapping'])), f'{sid} goals')
chk(len(set(seeds)) == 21 and min(seeds) >= 910000 and max(seeds) <= 912099, 'seeds unique in range')
print('seeds', sorted(seeds))
print(json.dumps({c: {k: (round(float(v), 4) if v < 1e8 else v) for k, v in st.items()} for c, st in stats.items()}, indent=1))
st1 = json.loads((D / 'settle/round1.json').read_text())
for sid, rec in man['scenes'].items():
    r = st1['scenes'][sid]
    chk(r['scene_sha256'] == rec['sha256'] and r['pass'] and max(r['movable_max_disp_mm'].values()) < 1.0, f'{sid} settle')
print('settle summary', st1['summary'], 'steps', st1['steps_30hz'], 'args', st1['args'])
print('settle v007 code == manifest v007 code', st1['v007_code_sha256'] == man['v007_code_sha256'])
print('provenance hashes ok', all(sha(S / 'provenance' / n) == h for n, h in man['provenance_sha256'].items()))
print('generator in provenance == live == manifest', sha(S / 'provenance/gen_dev_scenes.py') == sha(D / 'gen_dev_scenes.py') == man['generator']['sha256'])
print('docs sha', man['docs_sha256'])
print('FAILS', len(fails))
