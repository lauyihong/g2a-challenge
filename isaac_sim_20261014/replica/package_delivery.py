import pathlib,tarfile,hashlib,json
W=pathlib.Path('/root/autodl-tmp/tower_sim');files=[]
files+=list((W/'replica').glob('*.py'))+list((W/'replica').glob('*.sh'))+list((W/'replica').glob('*.md'))+list((W/'replica/configs').glob('*.json'))
files+=list((W/'replica/scenes').glob('*.json'))
files+=[W/n for n in ['PROGRESS.md','PROJECT_LOG.md','REPORT_codex.md']]
files+=list((W/'report_images').glob('*.png'))
for p in (W/'replica/results').rglob('*'):
 if p.is_file() and p.suffix in ['.json','.log','.npz'] and 'telemetry' not in p.name:files.append(p)
files.append(W/'replica/results/m3_hold_210s/rollout.mp4')
files=sorted(set(p for p in files if p.exists()));manifest={str(p.relative_to(W)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
mp=W/'DELIVERY_MANIFEST.json';mp.write_text(json.dumps(manifest,indent=2));files.append(mp)
with tarfile.open(W/'replica_delivery.tar.gz','w:gz') as tf:
 for p in files:tf.add(p,arcname=str(p.relative_to(W)),recursive=False)
print('PACKAGE',len(files),'files',(W/'replica_delivery.tar.gz').stat().st_size,'bytes')
