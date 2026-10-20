"""Pose-only dev evaluation set for the v007 replica (TOWER Task3-2), generator version devset_pose_v1.

What it does
- Bases: the 7 frozen v007 validation scenes (v007/scenes/0000{21,23,32,33,40,44,46}.json, read-only). The base list is
  built from data_protocol.json split['validation'] and asserted disjoint from split['test']; an audit hook refuses to
  open any demonstration HDF5, anything under tower_sim/data/, or any path naming a test-split episode.
- Cases (ranges ONLY from official_docs_20261015/text/task-prompts.md; full official ranges, uniform):
    shifted   - "Shifted assembly": movable assembly XY displacement up to 15 mm per axis; yaw up to 10 deg (l.68-69)
    irregular - "Irregular layers": supported movable-layer XY displacement up to 8 mm per axis; yaw up to 5 deg (l.71-72)
    combined  - "Combined", pose part only: assembly XY displacement up to 10 mm per axis, yaw up to 8 deg (l.77-78);
                its mass / friction / lighting parts are NOT applied (pose-only set, approval AGENTS.md 10-19 item 4).
  Foundation blocks, destination anchors and goals stay fixed (task-prompts.md:45, :80); robot state is the base qpos0/cmd0.
- Interpretation (documented, not tuned): the "movable assembly" is the set of non-fixed blocks (source_l1_center,
  source_l2_center) moved rigidly: rotate by yaw about the XY centroid of the movable blocks, then translate by (dx, dy).
  "Irregular layers" gives each supported movable layer its own independent (dx, dy, yaw) about its own centre,
  relative to its nominal pose. Starting heights follow the supporting surfaces (task-prompts.md:80): each moved block's
  z is shifted by the change of its supports' top-plane height between its old and new XY (zero for flat bases).
  Orientation = Rz(yaw) * frame-0 orientation (the settled frame-0 tilt is kept, rotated with the yaw).
- Checks per sample (task-prompts.md:80 "checked against support and collision constraints"):
    support  - each movable block's centre of mass lies inside the convex hull of (its bottom face) intersected with (its
               supports' top faces) with margin >= SUPPORT_MARGIN_MM; supports are the frame-0 stacking relations.
    stacking - the interpenetration depth with each support stays within the frame-0 value + STACK_TOL_MM.
    collision- every non-support pair involving a moved block is separated (3D OBB SAT with CLEARANCE_MM inflation).
  Robot contact and physical rest are checked separately in Isaac (settle_check.py).
- Seeds: slot = 3*base_index + case_index (bases in BASES order, cases in CASES order); seed = SEED_BASE + 100*slot +
  attempt, attempt 0..99; numpy.random.default_rng(seed). Range 910000..912099. An attempt is skipped when it fails the
  geometric checks or is listed in --reject (settle failures); every attempt is logged.

usage: python -I gen_dev_scenes.py --geometry probe/block_geometry.json --out candidates/round1 [--reject rejects.json]
"""
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

GENERATOR_VERSION = 'devset_pose_v1'
SEED_BASE = 910000
ATTEMPTS = 100
BASES = ['000021', '000023', '000032', '000033', '000040', '000044', '000046']
CASES = {
    'shifted': {'mode': 'assembly', 'xy_mm': 15.0, 'yaw_deg': 10.0,
                'doc': 'task-prompts.md:68-69 Shifted assembly: Movable assembly XY displacement up to 15 mm per axis; yaw up to 10 deg'},
    'irregular': {'mode': 'per_layer', 'xy_mm': 8.0, 'yaw_deg': 5.0,
                  'doc': 'task-prompts.md:71-72 Irregular layers: Supported movable-layer XY displacement up to 8 mm per axis; yaw up to 5 deg'},
    'combined': {'mode': 'assembly', 'xy_mm': 10.0, 'yaw_deg': 8.0,
                 'doc': 'task-prompts.md:77-78 Combined (pose part only): assembly XY displacement up to 10 mm per axis and yaw up to 8 deg'},
}
SUPPORT_MARGIN_MM = 2.0
STACK_TOL_MM = 0.3
CLEARANCE_MM = 1.0
SUPPORT_GAP_MM = 5.0  # frame-0 stacking relation: bottom face within this distance of a top face with overlapping footprints

V007_DIR = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
DATA_PROTOCOL = pathlib.Path('/root/autodl-tmp/tower_sim/reference/protocol/data_protocol.json')


# ---------------------------------------------------------------- split hygiene
def install_guard(test_ids):
    test_ids = [t.lower() for t in test_ids]

    def guard(event, params):
        if event == 'open' and params and isinstance(params[0], (str, bytes)):
            p = (params[0].decode() if isinstance(params[0], bytes) else params[0]).lower()
            if '.hdf5' in p or '/tower_sim/data/' in p or any(t in p for t in test_ids):
                raise PermissionError(f'devset generator: refused to open {p}')
    sys.addaudithook(guard)


# ---------------------------------------------------------------- geometry
def qmul(a, b):
    """Hamilton product, xyzw."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qz(yaw_rad):
    return np.array([0.0, 0.0, np.sin(yaw_rad / 2), np.cos(yaw_rad / 2)])


def rotm(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def face(pose, half, top):
    """Corners (4x3, CCW seen from above) of the top (+z local) or bottom (-z local) face."""
    R, c = rotm(pose[3:]), np.asarray(pose[:3], float)
    sz = half[2] if top else -half[2]
    loc = np.array([[-half[0], -half[1], sz], [half[0], -half[1], sz], [half[0], half[1], sz], [-half[0], half[1], sz]])
    pts = c + loc @ R.T
    return ccw(pts)


def ccw(pts):
    p2 = pts[:, :2]
    area = 0.5 * np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1])
    return pts if area > 0 else pts[::-1]


def clip(subject, clipper):
    """Sutherland-Hodgman: subject (Nx2) clipped by convex CCW clipper (Mx2)."""
    out = [tuple(p) for p in subject]
    for i in range(len(clipper)):
        a, b = clipper[i], clipper[(i + 1) % len(clipper)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        for j in range(len(inp)):
            p, q = np.array(inp[j]), np.array(inp[(j + 1) % len(inp)])
            sp, sq = side(p), side(q)
            if sp >= 0:
                out.append(tuple(p))
            if (sp >= 0) != (sq >= 0):
                t = sp / (sp - sq)
                out.append(tuple(p + t * (q - p)))
    return np.array(out).reshape(-1, 2)


def hull(points):
    pts = sorted(set(map(tuple, np.round(points, 12))))
    if len(pts) < 3:
        return np.array(pts)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def poly_area(p):
    if len(p) < 3:
        return 0.0
    return float(0.5 * abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])))


def inside_margin(pt, poly):
    """Signed distance from pt to the boundary of convex CCW poly (positive inside)."""
    if len(poly) < 3:
        return -np.inf
    d = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        d.append(((e[0]) * (pt[1] - a[1]) - (e[1]) * (pt[0] - a[0])) / np.linalg.norm(e))
    return float(min(d))


def plane_height(pose, half, xy):
    """z of the top-face plane of a block at horizontal position xy."""
    R = rotm(pose[3:])
    n = R[:, 2]
    p0 = np.asarray(pose[:3], float) + R @ np.array([0, 0, half[2]])
    return float(p0[2] - (n[0] * (xy[0] - p0[0]) + n[1] * (xy[1] - p0[1])) / n[2])


def bottom_height(pose, half, xy):
    R = rotm(pose[3:])
    n = R[:, 2]
    p0 = np.asarray(pose[:3], float) - R @ np.array([0, 0, half[2]])
    return float(p0[2] - (n[0] * (xy[0] - p0[0]) + n[1] * (xy[1] - p0[1])) / n[2])


def contact_region(upper, half_u, lower, half_l):
    """Intersection polygon (XY) of the upper block's bottom face with the lower block's top face."""
    return clip(face(upper, half_u, False)[:, :2], face(lower, half_l, True)[:, :2])


def stack_depth(upper, half_u, lower, half_l):
    """Max interpenetration (m) of the upper bottom face below the lower top plane over their overlap (nan if none)."""
    reg = contact_region(upper, half_u, lower, half_l)
    if len(reg) < 3:
        return float('nan')
    return float(max(plane_height(lower, half_l, p) - bottom_height(upper, half_u, p) for p in reg))


def obb_overlap(pa, ha, pb, hb):
    """Minimum overlap over the 15 SAT axes (m); < 0 means separated."""
    Ra, Rb = rotm(pa[3:]), rotm(pb[3:])
    t = np.asarray(pb[:3], float) - np.asarray(pa[:3], float)
    axes = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(Ra[:, i], Rb[:, j])
            if np.linalg.norm(c) > 1e-9:
                axes.append(c / np.linalg.norm(c))
    best = np.inf
    for ax in axes:
        ra = sum(ha[k] * abs(Ra[:, k] @ ax) for k in range(3))
        rb = sum(hb[k] * abs(Rb[:, k] @ ax) for k in range(3))
        best = min(best, ra + rb - abs(t @ ax))
    return float(best)


# ---------------------------------------------------------------- scene logic
def supports_of(poses, halves, movable):
    """Frame-0 stacking relations: for each movable block, the blocks whose top face lies within SUPPORT_GAP_MM of its
    bottom face over a non-empty footprint overlap."""
    sup = {}
    for b in movable:
        sup[b] = []
        for s in range(len(poses)):
            if s == b:
                continue
            reg = contact_region(poses[b], halves[b], poses[s], halves[s])
            if poly_area(reg) < 1e-6:  # < 1 cm^2
                continue
            gaps = [bottom_height(poses[b], halves[b], p) - plane_height(poses[s], halves[s], p) for p in reg]
            if abs(np.mean(gaps)) * 1000 <= SUPPORT_GAP_MM:
                sup[b].append(s)
    return sup


def support_height(poses, halves, sups, xy):
    """Top-plane height of the supports at xy: highest support whose top face contains xy, else highest support."""
    best_in, best_any = -np.inf, -np.inf
    for s in sups:
        h = plane_height(poses[s], halves[s], xy)
        best_any = max(best_any, h)
        if inside_margin(np.asarray(xy), face(poses[s], halves[s], True)[:, :2]) >= 0:
            best_in = max(best_in, h)
    return best_in if np.isfinite(best_in) else best_any


def checks(poses, halves, movable, sups, depth0, moved):
    res = {'support': {}, 'stacking': {}, 'collision': [], 'ok': True}
    for b in movable:
        regs = [contact_region(poses[b], halves[b], poses[s], halves[s]) for s in sups[b]]
        pts = np.concatenate([r for r in regs if len(r)], 0) if any(len(r) for r in regs) else np.zeros((0, 2))
        h = hull(pts) if len(pts) else pts
        margin = inside_margin(np.asarray(poses[b][:2]), h) * 1000 if len(h) >= 3 else -np.inf
        res['support'][str(b)] = {'supports': sups[b], 'com_margin_mm': round(margin, 3), 'area_cm2': round(poly_area(h) * 1e4, 2)}
        if not margin >= SUPPORT_MARGIN_MM:
            res['ok'] = False
        for s in sups[b]:
            d = stack_depth(poses[b], halves[b], poses[s], halves[s])
            d0 = depth0[(b, s)]
            # no overlap with this support any more -> nothing to interpenetrate (support itself is judged by the hull)
            ok = (not np.isfinite(d)) or (d - d0) * 1000 <= STACK_TOL_MM
            res['stacking'][f'{b}_on_{s}'] = {'depth_mm': None if not np.isfinite(d) else round(d * 1000, 4),
                                             'frame0_depth_mm': round(d0 * 1000, 4), 'ok': bool(ok)}
            if not ok:
                res['ok'] = False
    infl = CLEARANCE_MM / 2000
    n = len(poses)
    for i in range(n):
        for j in range(i + 1, n):
            if i not in moved and j not in moved:
                continue
            if (i in sups and j in sups[i]) or (j in sups and i in sups[j]):
                continue
            ov = obb_overlap(poses[i], halves[i] + infl, poses[j], halves[j] + infl)
            if ov > 0:
                res['collision'].append({'pair': [i, j], 'overlap_mm': round(ov * 1000, 4)})
                res['ok'] = False
    return res


def perturb(base_poses, halves, movable, sups, case, rng):
    spec = CASES[case]
    P = np.array(base_poses, float)
    out = P.copy()
    sampled = {}
    if spec['mode'] == 'assembly':
        dx, dy = rng.uniform(-spec['xy_mm'], spec['xy_mm'], size=2)
        yaw = rng.uniform(-spec['yaw_deg'], spec['yaw_deg'])
        pivot = P[movable, :2].mean(0)
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Rz = np.array([[c, -s], [s, c]])
        for b in movable:
            out[b, :2] = pivot + Rz @ (P[b, :2] - pivot) + np.array([dx, dy]) / 1000
            out[b, 3:] = qmul(qz(np.radians(yaw)), P[b, 3:])
        sampled = {'assembly': {'dx_mm': float(dx), 'dy_mm': float(dy), 'yaw_deg': float(yaw)},
                   'pivot_xy_m': [float(v) for v in pivot]}
    else:
        sampled = {'layers': {}}
        for b in movable:  # layer order (bottom-up)
            dx, dy = rng.uniform(-spec['xy_mm'], spec['xy_mm'], size=2)
            yaw = rng.uniform(-spec['yaw_deg'], spec['yaw_deg'])
            out[b, :2] = P[b, :2] + np.array([dx, dy]) / 1000
            out[b, 3:] = qmul(qz(np.radians(yaw)), P[b, 3:])
            sampled['layers'][str(b)] = {'dx_mm': float(dx), 'dy_mm': float(dy), 'yaw_deg': float(yaw)}
    # starting heights follow the supporting surfaces (bottom-up so a moved support is already final)
    dz = {}
    for b in movable:
        h_old = support_height(P, halves, sups[b], P[b, :2])
        h_new = support_height(out, halves, sups[b], out[b, :2])
        out[b, 2] = P[b, 2] + (h_new - h_old)
        dz[str(b)] = float((h_new - h_old) * 1000)
    sampled['height_follow_dz_mm'] = dz
    return out, sampled


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--geometry', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reject', default=None, help='json list of {"scene", "attempt", "reason"} to skip (settle failures)')
    ap.add_argument('--v007-dir', default=str(V007_DIR))
    ap.add_argument('--data-protocol', default=str(DATA_PROTOCOL))
    args = ap.parse_args()
    v007 = pathlib.Path(args.v007_dir)

    dp_bytes = pathlib.Path(args.data_protocol).read_bytes()
    split = json.loads(dp_bytes)['split']
    val = sorted(e[8:14] for e in split['validation'])
    test = sorted(e[8:14] for e in split['test'])
    train = sorted(e[8:14] for e in split['train'])
    assert val == sorted(BASES), (val, BASES)
    assert not set(BASES) & set(test) and not set(BASES) & set(train)
    install_guard(test)

    man_bytes = (v007 / 'scenes' / 'MANIFEST.json').read_bytes()
    man = json.loads(man_bytes)
    cfg = json.loads((v007 / 'official_config_v007.json').read_text())
    blk = cfg['official']['block']
    geo_bytes = pathlib.Path(args.geometry).read_bytes()
    geo = json.loads(geo_bytes)
    half_fixed = np.array(geo['blocks']['fixed_base']['size_mm']) / 2000
    half_mov = np.array(geo['blocks']['movable']['size_mm']) / 2000
    for k in ('fixed_base', 'movable'):
        assert max(abs(v) for v in geo['blocks'][k]['center_offset_mm']) < 1e-3
    rejects = json.loads(pathlib.Path(args.reject).read_text()) if args.reject else []
    reject_set = {(r['scene'], int(r['attempt'])) for r in rejects}

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=False)
    log = {'generator_version': GENERATOR_VERSION, 'generator_sha256': sha256_bytes(pathlib.Path(__file__).read_bytes()),
           'numpy': np.__version__, 'python': sys.version.split()[0], 'seed_base': SEED_BASE, 'attempts_per_slot': ATTEMPTS,
           'seed_range': [SEED_BASE, SEED_BASE + 100 * (len(BASES) * len(CASES) - 1) + ATTEMPTS - 1],
           'cases': CASES, 'thresholds': {'support_margin_mm': SUPPORT_MARGIN_MM, 'stack_tol_mm': STACK_TOL_MM,
                                           'clearance_mm': CLEARANCE_MM, 'support_gap_mm': SUPPORT_GAP_MM},
           'inputs': {'data_protocol_sha256': sha256_bytes(dp_bytes), 'v007_scene_manifest_sha256': sha256_bytes(man_bytes),
                      'geometry_sha256': sha256_bytes(geo_bytes), 'block_sizes_mm': {'fixed': list(half_fixed * 2000), 'movable': list(half_mov * 2000)}},
           'rejects_in': rejects, 'bases': {}, 'attempts': [], 'accepted': {}}
    files = {}
    for bi, eid in enumerate(BASES):
        p = v007 / 'scenes' / f'{eid}.json'
        raw = p.read_bytes()
        assert man[eid]['split'] == 'validation' and sha256_bytes(raw) == man[eid]['sha256'], eid
        base = json.loads(raw)
        assert base['split'] == 'validation' and base['episode'] == eid
        assert base['block_ids'] == blk['block_ids']
        fixed = np.array(blk['block_fixed_on_table'], bool)
        movable = [int(i) for i in np.nonzero(~fixed)[0]]
        P0 = np.array(base['block_poses0'], float)
        movable.sort(key=lambda i: P0[i, 2])  # bottom-up layer order
        halves = [half_fixed if f else half_mov for f in fixed]
        sups = supports_of(P0, halves, movable)
        depth0 = {(b, s): stack_depth(P0[b], halves[b], P0[s], halves[s]) for b in movable for s in sups[b]}
        nominal_checks = checks(P0, halves, movable, sups, depth0, set(movable))
        tilt = {str(b): float(np.degrees(np.arccos(np.clip(rotm(P0[b, 3:])[2, 2], -1, 1)))) for b in movable}
        log['bases'][eid] = {'sha256': man[eid]['sha256'], 'movable_bottom_up': movable, 'supports': {str(k): v for k, v in sups.items()},
                             'frame0_stack_depth_mm': {f'{b}_on_{s}': d * 1000 for (b, s), d in depth0.items()},
                             'frame0_tilt_deg': tilt, 'nominal_checks': nominal_checks}
        assert nominal_checks['ok'], (eid, nominal_checks)
        for ci, case in enumerate(CASES):
            slot = 3 * bi + ci
            sid = f'dev_{eid}_{case}'
            for attempt in range(ATTEMPTS):
                seed = SEED_BASE + 100 * slot + attempt
                entry = {'scene': sid, 'slot': slot, 'attempt': attempt, 'seed': seed}
                if (sid, attempt) in reject_set:
                    entry['status'] = 'rejected_by_settle'
                    log['attempts'].append(entry)
                    continue
                rng = np.random.default_rng(seed)
                poses, sampled = perturb(P0, halves, movable, sups, case, rng)
                assert np.array_equal(poses[fixed], P0[fixed])  # foundation / destination blocks untouched
                ck = checks(poses, halves, movable, sups, depth0, set(movable))
                entry.update({'sampled': sampled, 'checks': ck, 'status': 'accepted' if ck['ok'] else 'rejected_geometry'})
                log['attempts'].append(entry)
                if not ck['ok']:
                    continue
                scene = {'episode': sid, 'split': 'dev', 'qpos0': base['qpos0'], 'cmd0': base['cmd0'],
                         'block_poses0': [[float(v) for v in row] for row in poses], 'block_ids': base['block_ids'],
                         'target_mapping': base['target_mapping'],
                         'dev': {'generator_version': GENERATOR_VERSION, 'case': case, 'doc_range': CASES[case]['doc'],
                                 'base_episode': eid, 'base_scene_sha256': man[eid]['sha256'], 'seed': seed, 'attempt': attempt,
                                 'sampled': sampled}}
                text = json.dumps(scene, indent=1)
                (out_dir / f'{sid}.json').write_text(text)
                files[sid] = sha256_bytes(text.encode())
                log['accepted'][sid] = {'seed': seed, 'attempt': attempt, 'sha256': files[sid]}
                break
            else:
                raise RuntimeError(f'no valid sample for {sid} within {ATTEMPTS} attempts')
    (out_dir / 'generation_log.json').write_text(json.dumps(log, indent=1))
    (out_dir / 'CANDIDATES.sha256').write_text(''.join(f'{h}  {k}.json\n' for k, h in sorted(files.items())))
    n_geo = sum(a['status'] == 'rejected_geometry' for a in log['attempts'])
    n_set = sum(a['status'] == 'rejected_by_settle' for a in log['attempts'])
    print(f'{len(files)} scenes written to {out_dir}; attempts rejected: geometry {n_geo}, settle {n_set}')


if __name__ == '__main__':
    main()
