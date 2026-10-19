"""Fixed scene manifest for closed-loop evaluation: the first frame of each validation demonstration.

Only the initial robot joints and block poses are read. Nothing after frame 0 is used.
"""
import json
import hashlib
import pathlib
import numpy as np
import h5py

B = pathlib.Path('/nvme4/tower-challenge-training')
P = pathlib.Path(__file__).resolve().parent
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
episodes = json.loads((B / 'comparison/data_protocol.json').read_text())['split']['validation']
(P / 'scenes').mkdir(exist_ok=True)
rows = []
for ep in episodes:
    with h5py.File(next((B / 'data/data/task3-2_vertical_stacking_2').glob(ep + '.hdf5'))) as h:
        q, blocks = h['observations/qpos'][0].tolist(), h['sim/block_poses'][0].tolist()
    provenance = 'frame 0 of a validation demonstration; no later frame is read'
    # Scenes 46 and 33 were frozen on 2026-10-12; reuse their stored values so old runs stay bit-reproducible.
    frozen = B / f'evaluation/policy_only_20261012/scene{int(ep[8:14])}.json'
    if frozen.exists():
        old = json.loads(frozen.read_text())
        assert old['episode'] == ep and np.abs(np.array(old['qpos']) - q).max() < 1e-6 and np.abs(np.array(old['block_poses']) - blocks).max() < 1e-6
        q, blocks, provenance = old['qpos'], old['block_poses'], provenance + f'; values copied from {frozen.name}'
    path = P / 'scenes' / f'{ep[8:14]}.json'
    path.write_text(json.dumps(dict(episode=ep, qpos=q, block_poses=blocks, provenance=provenance), indent=2))
    rows.append(dict(id=ep[8:14], episode=ep, path=str(path), sha256=sha(path)))
(P / 'scenes_manifest.json').write_text(json.dumps(dict(
    scope='seven validation initial layouts, development scenes; test split untouched', scenes=rows), indent=2))
print('SCENES', json.dumps([r['id'] for r in rows]))
