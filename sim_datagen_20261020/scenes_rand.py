"""train_rand_v1: randomized TRAINING scenes for D1 (user approved D1 code 2026-10-20; AGENTS exception 1).

Bases: the 40 frozen v007 scenes of data_protocol split['train'] ONLY (validation / test / devset never used).
Perturbations reuse precision_20261019/devset/gen_dev_scenes.py (imported, not copied): same official case
definitions and ranges (shifted +-15 mm/10 deg, irregular per layer +-8 mm/5 deg, combined pose part +-10 mm/8 deg),
same support / stacking / collision checks.  Two nominal strata keep the rendering/pose confound away:
  nominal_exact  - the base scene itself (40)
  nominal_jitter - assembly +-3 mm / +-1.5 deg (a subset of the official 'shifted' range; demo-like spread) (40)
Counts: shifted 80, irregular 80, combined 80, nominal_jitter 40, nominal_exact 40 -> 320 candidates.
Seeds: seed = 920000 + 25*n + attempt (n = candidate index 0..319, attempt 0..24), range 920000..927999, disjoint
from the devset range 910000..912099.  Settle check in Isaac is a separate step (settle_rand.py); freeze afterwards.

usage (AutoDL, CPU only):
  /root/autodl-tmp/envs/isaacsim51/bin/python -I scenes_rand.py --out scenes_train_rand_v1_candidates
"""
import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys

import numpy as np

TS = pathlib.Path('/root/autodl-tmp/tower_sim')
GEN_PATH = TS / 'precision_20261019/devset/gen_dev_scenes.py'
GEOMETRY = TS / 'precision_20261019/devset/probe/block_geometry.json'
VERSION = 'train_rand_v1'
SEED_BASE, SEED_STRIDE, ATTEMPTS = 920000, 25, 25
PLAN = [('shifted', 2), ('irregular', 2), ('combined', 2), ('nominal_jitter', 1), ('nominal_exact', 1)]  # x40 bases
JITTER = {'mode': 'assembly', 'xy_mm': 3.0, 'yaw_deg': 1.5,
          'doc': 'nominal_jitter: subset of task-prompts.md:68-69 shifted range (demo-like spread)'}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_gen(path):
    spec = importlib.util.spec_from_file_location("gen_dev_scenes", path)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--v007-dir', default=str(TS / 'v007'))
    ap.add_argument('--data-protocol', default=str(TS / 'reference/protocol/data_protocol.json'))
    ap.add_argument("--gen", default=str(GEN_PATH))
    ap.add_argument('--geometry', default=str(GEOMETRY))
    args = ap.parse_args()
    gen_path = pathlib.Path(args.gen)
    g = load_gen(gen_path)
    g.CASES = dict(g.CASES, nominal_jitter=JITTER)  # local extension only; gen_dev_scenes.py is not modified
    v007 = pathlib.Path(args.v007_dir)

    dp_bytes = pathlib.Path(args.data_protocol).read_bytes()
    split = json.loads(dp_bytes)['split']
    train = sorted(e[8:14] for e in split['train'])
    full = {e[8:14]: e for e in split['train']}
    forbidden = sorted(e[8:14] for e in split['test'] + split['validation'])
    assert len(train) == 40 and not set(train) & set(forbidden)
    g.install_guard([e[8:14] for e in split['test']] + [e[8:14] for e in split['validation']])

    man_bytes = (v007 / 'scenes' / 'MANIFEST.json').read_bytes()
    man = json.loads(man_bytes)
    cfg = json.loads((v007 / 'official_config_v007.json').read_text())
    blk = cfg['official']['block']
    geo_bytes = pathlib.Path(args.geometry).read_bytes()
    geo = json.loads(geo_bytes)
    half_fixed = np.array(geo['blocks']['fixed_base']['size_mm']) / 2000
    half_mov = np.array(geo['blocks']['movable']['size_mm']) / 2000

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=False)
    log = dict(version=VERSION, generator_sha256=sha(pathlib.Path(__file__).read_bytes()),
               gen_dev_scenes_sha256=sha(gen_path.read_bytes()), numpy=np.__version__,
               seed_base=SEED_BASE, seed_stride=SEED_STRIDE, attempts=ATTEMPTS, plan=PLAN, cases=g.CASES,
               inputs=dict(data_protocol_sha256=sha(dp_bytes), v007_scene_manifest_sha256=sha(man_bytes),
                           geometry_sha256=sha(geo_bytes)),
               attempts_log=[], accepted={})
    files = {}
    jobs = [(case, rep, eid) for case, reps in PLAN for rep in range(reps) for eid in train]
    for n, (case, rep, eid) in enumerate(jobs):
        raw = (v007 / 'scenes' / f'{eid}.json').read_bytes()
        assert man[eid]['split'] == 'train' and sha(raw) == man[eid]['sha256'], eid
        base = json.loads(raw)
        assert base['split'] == 'train' and base['episode'] == eid and base['block_ids'] == blk['block_ids']
        fixed = np.array(blk['block_fixed_on_table'], bool)
        movable = sorted((int(i) for i in np.nonzero(~fixed)[0]), key=lambda i: base['block_poses0'][i][2])
        P0 = np.array(base['block_poses0'], float)
        halves = [half_fixed if f else half_mov for f in fixed]
        sups = g.supports_of(P0, halves, movable)
        depth0 = {(b, s): g.stack_depth(P0[b], halves[b], P0[s], halves[s]) for b in movable for s in sups[b]}
        sid = f'tr_{eid}_{case}_{rep}'
        for attempt in range(ATTEMPTS if case != 'nominal_exact' else 1):
            seed = SEED_BASE + SEED_STRIDE * n + attempt
            assert SEED_BASE <= seed < 928000
            entry = dict(scene=sid, n=n, attempt=attempt, seed=seed)
            if case == 'nominal_exact':
                poses, sampled = P0.copy(), {}
            else:
                poses, sampled = g.perturb(P0, halves, movable, sups, case, np.random.default_rng(seed))
            assert np.array_equal(poses[fixed], P0[fixed])
            ck = g.checks(poses, halves, movable, sups, depth0, set(movable))
            entry.update(sampled=sampled, ok=ck['ok'])
            log['attempts_log'].append(entry)
            if not ck['ok']:
                continue
            scene = dict(episode=sid, split='train_rand', qpos0=base['qpos0'], cmd0=base['cmd0'],
                         block_poses0=[[float(v) for v in row] for row in poses], block_ids=base['block_ids'],
                         target_mapping=base['target_mapping'],
                         gen=dict(version=VERSION, case=case, rep=rep, base_scene=eid, base_episode=full[eid],
                                  base_scene_sha256=man[eid]['sha256'], seed=seed, attempt=attempt, sampled=sampled,
                                  doc_range=g.CASES[case]['doc'] if case in g.CASES else 'base scene'))
            text = json.dumps(scene, indent=1)
            (out_dir / f'{sid}.json').write_text(text)
            files[sid] = sha(text.encode())
            log['accepted'][sid] = dict(seed=seed, attempt=attempt, sha256=files[sid], case=case, base=eid)
            break
        else:
            log['attempts_log'].append(dict(scene=sid, n=n, failed=True))
            print('NO_VALID_SAMPLE', sid, flush=True)
    (out_dir / 'generation_log.json').write_text(json.dumps(log, indent=1))
    (out_dir / 'CANDIDATES.sha256').write_text(''.join(f'{h}  {k}.json\n' for k, h in sorted(files.items())))
    by_case = {}
    for v in log['accepted'].values():
        by_case[v['case']] = by_case.get(v['case'], 0) + 1
    print('ACCEPTED', len(files), by_case)


if __name__ == '__main__':
    main()
