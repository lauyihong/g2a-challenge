import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
root = Path('/nvme4/tower-challenge-training')
data = root / 'data'
repo = 'tower-benchmark/TOWER-SimData'
api = HfApi()
revision = 'cefb113993c526c59f9eef474bb2be52e93fe4d4'
if (root / 'first_batch.json').exists():
    assert json.loads((root / 'first_batch.json').read_text())['revision'] == revision
files = api.list_repo_files(repo, repo_type='dataset', revision=revision)
selected = sorted(f for f in files if 'task3-2_vertical_stacking_2/' in f and f.endswith(('.hdf5', '.h5')))[:3]
if len(selected) != 3:
    raise RuntimeError(f'Expected 3 episodes, found {selected}')
(root / 'first_batch.json').write_text(json.dumps({'repo': repo, 'revision': revision, 'episodes': selected}, indent=2))
print('Selected episodes:', selected, flush=True)
for filename in ['README.md', 'MANIFEST.jsonl', 'schema/tower_simdata_hdf5.json'] + selected:
    print('Downloading', filename, flush=True)
    hf_hub_download(repo, filename, repo_type='dataset', revision=revision, local_dir=data)
print('FIRST_BATCH_DOWNLOAD_COMPLETE', flush=True)
