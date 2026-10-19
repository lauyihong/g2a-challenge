import pathlib,json,hashlib,tarfile
W=pathlib.Path('/root/autodl-tmp/tower_sim');R=W/'replica';files=[]
for p in R.iterdir():
 if p.is_file() and (p.name.startswith('task3') or p.name in ['replica_v006_env.py','closed_loop_task3.py','replay_task3.py','batch_task3.py','README_TASK3.md']):files.append(p)
files+=list((R/'configs').glob('v006_*.json'))+[R/'configs/task3_frozen.json']
for p in (R/'results').glob('task3*'):
 if p.is_file():files.append(p)
 else:files.extend(x for x in p.rglob('*') if x.is_file() and x.suffix not in ['.lock','.tmp'])
files+=[R/'results/TASK3_VERIFICATION.json',W/'PROGRESS.md',W/'REPORT_codex_3.md']
files=sorted(set(files));assert all(p.is_file() for p in files)
manifest={str(p.relative_to(W)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
(W/'TASK3_DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(W/'replica_task3_delivery.tar.gz','w:gz') as tar:
 for p in files+[W/'TASK3_DELIVERY_MANIFEST.json']:tar.add(p,arcname=str(p.relative_to(W)),recursive=False)
print(json.dumps(dict(files=len(files),archive_bytes=(W/'replica_task3_delivery.tar.gz').stat().st_size)))
