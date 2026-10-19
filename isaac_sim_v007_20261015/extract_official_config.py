"""Collect the organisers' simulator configuration from every Task3-2 demo HDF5 (sim.attrs).

v007 copies these values; nothing here is fitted. For every field the script records whether all
55 episodes agree, and if not, which values occur in which episodes. Read-only on the data.

usage: python -I extract_official_config.py DATA_DIR OUT_JSON
"""
import collections
import glob
import hashlib
import json
import os
import sys

import h5py

# Fields that legitimately differ per episode (seeds, ids, output bookkeeping).
PER_EPISODE = {'episode_ids', 'episode_start', 'gpus', 'seed', 'output', 'resume', 'spool'}


def canon(v):
    return json.dumps(v, sort_keys=True, separators=(',', ':'))


def flatten(o, prefix=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flatten(v, f'{prefix}.{k}' if prefix else k)
    else:
        yield prefix, o


def attr_value(v):
    """HDF5 attrs hold JSON text for lists (e.g. block_fixed_on_table); decode it."""
    if hasattr(v, 'tolist'):
        v = v.tolist()
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def load(path):
    a = h5py.File(path, 'r')['sim'].attrs
    cfg = json.loads(a['config_json'])
    prov = json.loads(a['provenance_json'])
    cal = prov['calibration']
    rb = {arm: cal['runtime_readback'][arm] for arm in cal['runtime_readback']}
    # all environments in a batch must carry identical readback; keep env 0 and verify the rest
    envs_equal = {arm: all(rows[e] == rows[0] for rows in r['readback'].values() for e in range(len(rows)))
                  for arm, r in rb.items()}
    cams = {n: d for n, d in ((n, d) for c in prov['cameras'] for n, d in c.items()) if '/env_0/' in d['path']}
    return {
        'config': {k: v for k, v in cfg.items() if k not in PER_EPISODE},
        'calibration': {k: v for k, v in cal.items() if k not in ('runtime_readback', 'directory')},
        'readback': {arm: {'dof_names': r['dof_names'],
                           'applied_finger_effort_limit_n': r.get('applied_finger_effort_limit_n'),
                           **{k: v[0] for k, v in r['readback'].items()}} for arm, r in rb.items()},
        'readback_envs_identical': envs_equal,
        'rendering': prov['rendering'],
        'physics_output': prov['physics_output'],
        'physics_hz': prov['physics_hz'],
        'action_hz': prov['action_hz'],
        'replay_mode': prov['replay_mode'],
        'grasp_attachments': prov['grasp_attachments'],
        'cameras_env0': cams,
        'versions': prov['screen_provenance']['versions'],
        'code_sha256': prov['code_sha256'],
        'motion_choices_expert_side': json.loads(a['motion_choices_json']),
        'block': {k: attr_value(a[k]) for k in
                  ('block_ids', 'block_fixed_on_table', 'pose_frame', 'pose_fields', 'layers_above_base', 'total_levels')},
        'replay_comparison_tolerances': json.loads(a['replay_comparison_json']).get('tolerances'),
    }


def main(data_dir, out):
    files = sorted(glob.glob(os.path.join(data_dir, '*.hdf5')))
    assert len(files) == 55, len(files)
    recs = {os.path.basename(f)[:14]: load(f) for f in files}
    flat = {ep: dict(flatten(r)) for ep, r in recs.items()}
    keys = sorted(set().union(*flat.values()))
    variation = {}
    for k in keys:
        groups = collections.defaultdict(list)
        for ep, fl in flat.items():
            groups[canon(fl.get(k, '<missing>'))].append(ep)
        if len(groups) > 1:
            variation[k] = [{'value': json.loads(v) if v != '"<missing>"' else '<missing>', 'episodes': sorted(eps)}
                            for v, eps in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
    # canonical = the most common generator code version
    code_counts = collections.Counter(r['code_sha256'] for r in recs.values())
    main_code = code_counts.most_common(1)[0][0]
    canonical_ep = sorted(ep for ep, r in recs.items() if r['code_sha256'] == main_code)[0]
    result = {
        'schema': 'tower_v007_official_config_v1',
        'source': 'sim.attrs of the 55 public Task3-2 demonstration HDF5 files (config_json, provenance_json, '
                  'motion_choices_json, replay_comparison_json)',
        'source_files_sha256_of_names': hashlib.sha256('\n'.join(os.path.basename(f) for f in files).encode()).hexdigest(),
        'episodes': len(files),
        'code_versions': {c: sorted(ep for ep, r in recs.items() if r['code_sha256'] == c) for c in code_counts},
        'canonical_code_sha256': main_code,
        'canonical_episode': canonical_ep,
        'official': recs[canonical_ep],
        'fields_that_vary_across_episodes': variation,
        'units_note': 'Stage units are millimetres (target_meters_per_unit 0.001). Readback angular gains/armature/'
                      'friction are in stage units; angular_quantity_numeric_scale 1e6 relates them to SI. v007 keeps '
                      'the stage in millimetres so readback values are written unchanged.',
    }
    with open(out, 'w') as f:
        json.dump(result, f, indent=1)
    print('code versions', {c[:8]: len(v) for c, v in result['code_versions'].items()})
    print('canonical episode', canonical_ep)
    print('fields varying across episodes:', len(variation))
    for k, v in variation.items():
        print(' ', k, [(str(g['value'])[:60], len(g['episodes'])) for g in v][:4])


if __name__ == '__main__':
    main(*sys.argv[1:])
