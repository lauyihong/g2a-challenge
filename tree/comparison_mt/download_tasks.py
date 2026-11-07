"""Download the TOWER-SimData Task1-3 demonstrations that are not on disk yet (2026-10-15).

- Revision: the one the challenge site prescribes (5ad6adc9...). Its Task1-3 files are byte-identical to the
  revision used so far (cefb1139...); every file is checked against the official MANIFEST sha256 and size.
- The MANIFEST is the copy fetched during the 2026-10-15 census (tmp_census/current/MANIFEST.jsonl); its Task1-3
  records must equal the project's existing data/MANIFEST.jsonl.
- Order: the first missing episode of every task first (so per-task checks can start early), then the rest.
- Before every file the free space on /nvme4 is checked; below FLOOR_GIB the download waits instead of filling the
  disk that other projects share.
- Writes only under /nvme4/tower-challenge-training/data (same layout as before) and comparison_mt/download/.
Proxy and cache locations come from the environment of the systemd unit, never from global configuration.
"""
import os
import sys
import json
import time
import shutil
import hashlib
import pathlib
import datetime
import concurrent.futures as cf
from huggingface_hub import hf_hub_download

ROOT = pathlib.Path('/nvme4/tower-challenge-training')
DATA = ROOT / 'data'
OUT = ROOT / 'comparison_mt' / 'download'
REPO = 'tower-benchmark/TOWER-SimData'
REVISION = '5ad6adc9eb3d9e268ea8f2e17e6822a3b526fc62'
TASKS = ['task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
         'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3']
FLOOR_GIB = 150
WORKERS = int(os.environ.get('DOWNLOAD_WORKERS', '4'))


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def log(**kw):
    kw['t'] = now()
    with open(OUT / 'progress.jsonl', 'a') as f:
        f.write(json.dumps(kw) + '\n')
    print(json.dumps(kw), flush=True)


def free_gib():
    return shutil.disk_usage('/nvme4').free / 2**30


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def fetch(rec):
    dest = DATA / rec['path']
    if dest.exists() and dest.stat().st_size == rec['bytes'] and sha256(dest) == rec['sha256']:
        log(event='present', path=rec['path'])
        return rec['path'], 'present'
    while free_gib() < FLOOR_GIB:
        log(event='waiting_for_space', path=rec['path'], free_gib=round(free_gib(), 1))
        time.sleep(300)
    t0 = time.time()
    for attempt in range(1, 4):
        try:
            p = pathlib.Path(hf_hub_download(REPO, rec['path'], repo_type='dataset', revision=REVISION, local_dir=DATA))
            break
        except Exception as e:      # network hiccup: retry the same file up to 3 times
            log(event='retry', path=rec['path'], attempt=attempt, error=f'{type(e).__name__}: {str(e)[:200]}')
            time.sleep(30 * attempt)
    else:
        log(event='failed', path=rec['path'])
        return rec['path'], 'failed'
    size, digest = p.stat().st_size, sha256(p)
    ok = size == rec['bytes'] and digest == rec['sha256']
    log(event='downloaded' if ok else 'checksum_mismatch', path=rec['path'], bytes=size,
        seconds=round(time.time() - t0, 1), mb_s=round(size / 2**20 / max(time.time() - t0, 1e-6), 1), free_gib=round(free_gib(), 1))
    if not ok:
        p.rename(p.with_suffix('.hdf5.bad'))
        return rec['path'], 'checksum_mismatch'
    return rec['path'], 'ok'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    census = [json.loads(x) for x in (ROOT / 'tmp_census/current/MANIFEST.jsonl').read_text().splitlines() if x.strip()]
    pinned = [json.loads(x) for x in (DATA / 'MANIFEST.jsonl').read_text().splitlines() if x.strip()]
    key = lambda r: (r['path'], r['sha256'], r['bytes'])
    want = sorted((r for r in census if r['task'] in TASKS), key=lambda r: r['path'])
    old = sorted((r for r in pinned if r['task'] in TASKS), key=lambda r: r['path'])
    assert len(want) == 331 and list(map(key, want)) == list(map(key, old)), 'Task1-3 manifest records differ between revisions'
    missing = [r for r in want if not (DATA / r['path']).exists()]
    firsts = {}
    for r in missing:
        firsts.setdefault(r['task'], r)
    order = list(firsts.values()) + [r for r in missing if r not in firsts.values()]
    log(event='start', revision=REVISION, total=len(want), missing=len(missing),
        missing_gib=round(sum(r['bytes'] for r in missing) / 2**30, 2), workers=WORKERS, free_gib=round(free_gib(), 1),
        proxy_set=bool(os.environ.get('HTTPS_PROXY')), hf_home=os.environ.get('HF_HOME'))
    results = {}
    with cf.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for path, status in pool.map(fetch, order):
            results[path] = status
    # final audit over all 331 files (including the 56 that were already here)
    bad = [r['path'] for r in want if not (DATA / r['path']).exists() or (DATA / r['path']).stat().st_size != r['bytes']]
    summary = dict(event='done', counts={s: list(results.values()).count(s) for s in set(results.values())},
                   missing_after=len(bad), free_gib=round(free_gib(), 1))
    log(**summary)
    (OUT / 'download_summary.json').write_text(json.dumps(dict(summary, revision=REVISION, bad=bad), indent=2))
    sys.exit(0 if not bad and all(s in ('ok', 'present') for s in results.values()) else 1)


if __name__ == '__main__':
    main()
