"""Package only Task 2 artifacts; never alters or repackages the protected GPU0 run."""
import hashlib,json,pathlib,tarfile
W=pathlib.Path('/root/autodl-tmp/tower_sim');root=W/'replica';R=root/'results'
files=[]
for p in root.iterdir():
 if p.is_file() and (p.suffix in ['.py','.sh','.md','.json']):files.append(p)
for p in (root/'configs').glob('*.json'):files.append(p)
files.extend(p for p in (root/'vendor/task2_diag').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for p in R.glob('task2*'):
 if p.is_file():files.append(p)
 else:files.extend(x for x in p.rglob('*') if x.is_file() and x.suffix not in ['.lock','.tmp'])
files += [R/'TASK2_SUMMARY.json',R/'TASK2_VERIFICATION.json',W/'PROGRESS.md',W/'REPORT_codex_2.md']
files=sorted(set(files));assert all(p.is_file() for p in files)
manifest={str(p.relative_to(W)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
(W/'TASK2_DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
with tarfile.open(W/'replica_task2_delivery.tar.gz','w:gz') as tar:
 for p in files+[W/'TASK2_DELIVERY_MANIFEST.json']:tar.add(p,arcname=str(p.relative_to(W)),recursive=False)
print(json.dumps(dict(files=len(files),archive_bytes=(W/'replica_task2_delivery.tar.gz').stat().st_size)))
