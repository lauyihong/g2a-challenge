"""CPU unit tests for the dev-set generator geometry and invariants (numpy only; no Isaac, no demonstrations).

usage: python -I test_devset.py [candidates_dir ...]
With candidate directories it also checks every generated scene against its base (fixed blocks / goals / robot state
unchanged, sampled values inside the official ranges, rigid-assembly invariants, recorded seed reproduces the poses).
"""
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_dev_scenes as G  # noqa: E402

N = 0


def check(cond, name):
    global N
    if not cond:
        raise AssertionError(name)
    N += 1
    print('PASS', name)


def unit():
    a, b = 0.3, -0.7
    check(np.allclose(G.qmul(G.qz(a), G.qz(b)), G.qz(a + b)), 'qmul composes yaw')
    q = G.qmul(G.qz(0.4), np.array([0.01, -0.02, 0.3, 0.95]) / np.linalg.norm([0.01, -0.02, 0.3, 0.95]))
    R = G.rotm(q)
    check(np.allclose(R @ R.T, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-12, 'rotm orthonormal')
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    check(abs(G.poly_area(G.clip(sq + [0.5, 0], sq)) - 0.5) < 1e-12, 'clip area')
    check(len(G.clip(sq + [2, 0], sq)) == 0, 'clip disjoint empty')
    check(abs(G.inside_margin(np.array([0.5, 0.5]), sq) - 0.5) < 1e-12, 'inside margin centre')
    check(G.inside_margin(np.array([1.5, 0.5]), sq) < 0, 'inside margin outside negative')
    check(abs(G.poly_area(G.hull(np.vstack([sq, [[0.5, 0.5]]]))) - 1) < 1e-12, 'hull ignores interior point')
    h = np.array([0.5, 0.5, 0.5])
    I = [0, 0, 0, 0, 0, 0, 1.0]
    check(abs(G.obb_overlap(I, h, [1.2, 0, 0, 0, 0, 0, 1], h) + 0.2) < 1e-12, 'obb separated')
    check(abs(G.obb_overlap(I, h, [0.8, 0, 0, 0, 0, 0, 1], h) - 0.2) < 1e-12, 'obb overlapping')
    r45 = [1.2, 0, 0, *G.qz(np.pi / 4)]
    check(G.obb_overlap(I, h, r45, h) > 0, 'obb rotated corner overlap')  # corner reaches 1.2 - 0.707 = 0.49 < 0.5
    hb = np.array([0.075, 0.025, 0.015])
    base = [0, 0, 0.015, 0, 0, 0, 1.0]
    up = [0, 0, 0.045 - 0.001, *G.qz(np.pi / 2)]
    check(abs(G.stack_depth(up, hb, base, hb) - 0.001) < 1e-9, 'stack depth 1 mm')
    check(abs(G.plane_height(base, hb, [0.03, 0.01]) - 0.03) < 1e-12, 'flat plane height')
    poses = np.array([base, up], float)
    sups = G.supports_of(poses, [hb, hb], [1])
    check(sups == {1: [0]}, 'support relation found')
    rng = np.random.default_rng(1)
    for case in G.CASES:
        for _ in range(50):
            out, s = G.perturb(poses, [hb, hb], [1], sups, case, rng)
            check_vals = list(s['assembly'].values()) if 'assembly' in s else [v for d in s['layers'].values() for v in d.values()]
            lim = G.CASES[case]
            for k, v in (s['assembly'] if 'assembly' in s else s['layers']['1']).items():
                assert abs(v) <= (lim['yaw_deg'] if k == 'yaw_deg' else lim['xy_mm'])
            assert abs(out[1, 2] - poses[1, 2]) < 1e-12  # flat support -> height unchanged
        check(True, f'perturb ranges + height follow on flat support ({case})')


def scenes(cdir):
    cdir = pathlib.Path(cdir)
    v007 = G.V007_DIR
    log = json.loads((cdir / 'generation_log.json').read_text())
    hb = np.array(log['inputs']['block_sizes_mm']['movable']) / 2000
    hf = np.array(log['inputs']['block_sizes_mm']['fixed']) / 2000
    files = sorted(cdir.glob('dev_*.json'))
    check(len(files) == 21, f'{cdir.name}: 21 scenes')
    ranges_hit = {c: {'xy': 0.0, 'yaw': 0.0} for c in G.CASES}
    for f in files:
        s = json.loads(f.read_text())
        d = s['dev']
        base = json.loads((v007 / 'scenes' / f'{d["base_episode"]}.json').read_text())
        P0, P = np.array(base['block_poses0']), np.array(s['block_poses0'])
        assert s['split'] == 'dev' and s['episode'] == f.stem
        assert s['qpos0'] == base['qpos0'] and s['cmd0'] == base['cmd0'] and s['target_mapping'] == base['target_mapping']
        assert s['block_ids'] == base['block_ids'] and np.array_equal(P[:6], P0[:6])
        mov = log['bases'][d['base_episode']]['movable_bottom_up']
        sups = {int(k): v for k, v in log['bases'][d['base_episode']]['supports'].items()}
        halves = [hf] * 6 + [hb] * 2
        rng = np.random.default_rng(d['seed'])
        Pr, sampled = G.perturb(P0, halves, mov, sups, d['case'], rng)
        assert np.allclose(Pr, P, atol=0, rtol=0) or np.array_equal(np.array(Pr), P), f.name
        assert d['seed'] == G.SEED_BASE + 100 * (3 * G.BASES.index(d['base_episode']) + list(G.CASES).index(d['case'])) + d['attempt']
        lim = G.CASES[d['case']]
        vals = [sampled['assembly']] if 'assembly' in sampled else list(sampled['layers'].values())
        for v in vals:
            assert abs(v['dx_mm']) <= lim['xy_mm'] and abs(v['dy_mm']) <= lim['xy_mm'] and abs(v['yaw_deg']) <= lim['yaw_deg']
            ranges_hit[d['case']]['xy'] = max(ranges_hit[d['case']]['xy'], abs(v['dx_mm']), abs(v['dy_mm']))
            ranges_hit[d['case']]['yaw'] = max(ranges_hit[d['case']]['yaw'], abs(v['yaw_deg']))
        if 'assembly' in sampled:  # rigid: inter-block distance and relative rotation preserved
            a, b = mov
            assert abs(np.linalg.norm(P[a, :3] - P[b, :3]) - np.linalg.norm(P0[a, :3] - P0[b, :3])) < 1e-9
            Rr0 = G.rotm(P0[a, 3:]).T @ G.rotm(P0[b, 3:])
            Rr = G.rotm(P[a, 3:]).T @ G.rotm(P[b, 3:])
            assert np.allclose(Rr0, Rr, atol=1e-9)
            dxy = (P[mov, :2].mean(0) - P0[mov, :2].mean(0)) * 1000
            assert np.allclose(dxy, [v['dx_mm'], v['dy_mm']], atol=1e-6)
    check(True, f'{cdir.name}: per-scene invariants, seed reproduction, official ranges')
    print('max |sampled| per case:', json.dumps({c: {k: round(x, 3) for k, x in v.items()} for c, v in ranges_hit.items()}))


def guard():
    code = ("import sys; sys.path.insert(0, %r); import gen_dev_scenes as G; G.install_guard(['000005']);\n"
            "import tempfile, os\n"
            "for p in ['/tmp/episode_000005.json', '/tmp/x.hdf5', '/root/autodl-tmp/tower_sim/data/README.md']:\n"
            "    try:\n        open(p); print('OPENED', p); sys.exit(1)\n"
            "    except PermissionError: pass\n"
            "    except FileNotFoundError: print('NOT_BLOCKED', p); sys.exit(1)\n"
            "print('GUARD_OK')") % str(HERE)
    r = subprocess.run([sys.executable, '-I', '-c', code], capture_output=True, text=True)
    check(r.returncode == 0 and 'GUARD_OK' in r.stdout, 'audit guard blocks test ids / hdf5 / data dir')


if __name__ == '__main__':
    unit()
    guard()
    for c in sys.argv[1:]:
        scenes(c)
    print(f'ALL {N} CHECKS PASSED')
