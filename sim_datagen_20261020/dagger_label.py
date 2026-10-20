"""DAgger labels for student rollouts (v007_gen.py --mode student): at every imaged 5 Hz frame t (t < T-15) a fresh
teacher resumes from the measured state (q[t], blocks[t], executed history exe[:t], scene initial blocks) and returns
the next 16 commands.  States the teacher does not cover (dropped / displaced blocks) are skipped and counted.
CPU only (AutoDL isaacsim51 python or any numpy+h5py).

usage: python -I dagger_label.py --src runs/<student_run>/episodes --out runs/<student_run>/labelled
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from kin_np import BackArm  # noqa: E402
from teacher import ARM, Teacher, TeacherCfg, Template  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--templates', default=str(HERE / 'templates'))
args = ap.parse_args()
arm = BackArm()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=False)
summary = {}
for p in sorted(Path(args.src).glob('tr_*.hdf5')):
    with h5py.File(p, 'r') as f:
        q, blocks, exe = f['q10'][:].astype(float), f['blocks10'][:].astype(float), f['exec10'][:].astype(float)
        frames = f['image_frames10'][:]
        scene = json.loads(f.attrs['scene_json'])
        attrs = {k: f.attrs[k] for k in f.attrs}
        imgs = {cam: [f[f'images/{cam}'][j] for j in range(len(frames))] for cam in f['images']}
    tpl = Template.load(Path(args.templates) / f"{scene['gen']['base_episode']}.npz", scene['target_mapping'])
    b0 = np.array(scene['block_poses0'], float)
    T = len(q)
    rows, chunks, infos, skipped = [], [], [], {}
    for j, t in enumerate(frames):
        if t >= T - 15:
            continue
        try:
            ch, info = Teacher(tpl, arm, TeacherCfg()).label_chunk(q[t], blocks[t], exe[:t], b0)
        except (ValueError, RuntimeError) as ex:
            key = str(ex).split(':')[0][:60]
            skipped[key] = skipped.get(key, 0) + 1
            continue
        rows.append(j); chunks.append(ch); infos.append(dict(t=int(t), **info))
    chunks = np.array(chunks)
    rows = np.array(rows, int)
    dev = np.abs(chunks[:, 0, ARM] - exe[frames[rows]][:, ARM]).max(1) if len(rows) else np.zeros(0)
    with h5py.File(out / p.name, 'w') as g:
        g.create_dataset('q10', data=q.astype(np.float32))
        g.create_dataset('blocks10', data=blocks.astype(np.float32))
        g.create_dataset('exec10', data=exe.astype(np.float32))
        g.create_dataset('chunk_frames10', data=frames[rows].astype(np.int32))
        g.create_dataset('chunks', data=chunks.astype(np.float32))
        vl = h5py.vlen_dtype(np.uint8)
        for cam, lst in imgs.items():
            d = g.create_dataset(f'images/{cam}', (len(rows),), dtype=vl)
            for k, j in enumerate(rows):
                d[k] = lst[j]
        for k, v in attrs.items():
            g.attrs[k] = v
        g.attrs['dagger_info_json'] = json.dumps(infos, default=float)
        g.attrs['teacher'] = 'privileged_scripted_v1 (resume / label_chunk)'
    summary[p.stem] = dict(T=T, labelled=len(rows), skipped=skipped,
                           student_vs_teacher_first_step_rad=dict(median=float(np.median(dev)) if len(dev) else None,
                                                                  p90=float(np.percentile(dev, 90)) if len(dev) else None),
                           metrics=json.loads(attrs['metrics_json'])['progress'])
    print('LABELLED', p.stem, len(rows), skipped, flush=True)
(out / 'dagger_summary.json').write_text(json.dumps(summary, indent=1))
print('DAGGER_LABEL_DONE', len(summary))
