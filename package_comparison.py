"""Package only experiment evidence and code; excludes raw data, secrets and large checkpoints."""
import hashlib,json,tarfile
from pathlib import Path
R=Path('/nvme4/tower-challenge-training');C=R/'comparison';dest=C/'report/reproducibility_bundle.tar.gz'
files=[]
for name in ['data_protocol.json','data_protocol.sha256','sources.json','norms.npz','audit_summary.json','near_duplicate_audit.json','features.complete','interface_check.json','interface_check_seed42.json','validation_diagnostics.json','hold_validation.json','hold_test.json','FINAL_CANDIDATES.json','final_evaluation_status.json','requirements-torch.txt','requirements-pi05.txt','training_views.png']:
 p=C/name
 if p.exists():files.append((p,Path(name)))
for run in (C/'runs').iterdir():
 if run.is_dir():
  for p in run.iterdir():
   if p.is_file() and p.suffix in ['.json','.jsonl','.npz']:files.append((p,p.relative_to(C)))
for p in (C/'report').iterdir():
 if p.is_file() and p.suffix in ['.json','.csv','.png']:files.append((p,p.relative_to(C)))
for p in (C/'code_snapshot').rglob('*'):
 if p.is_file():files.append((p,p.relative_to(C)))
for p in (C/'interface').glob('*.py'):files.append((p,p.relative_to(C)))
for pattern in ['comparison*.py','check_comparison*.py','bootstrap_comparison.py','prepare_first_batch.py','download_pi05.py','inspect_comparison.py','audit_near_duplicates.py','summarize_diagnostics.py','export_act_candidate.py','watch_pi_tensorboard.py','run_followups.sh','run_validation.sh','run_final_evaluations.py','freeze_candidates.py','verify_comparison_results.py','package_comparison.py','EXPERIMENT_PLAN.md','REPRODUCE_EXPERIMENTS.md','EXPERIMENT_RESULTS.md']:
 for p in R.glob(pattern):files.append((p,Path('code')/p.name))
seen=set();manifest=[]
with tarfile.open(dest,'w:gz') as archive:
 for p,name in files:
  if str(name) in seen:continue
  seen.add(str(name));archive.add(p,arcname=str(name),recursive=False)
  manifest.append({'path':str(name),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(C/'report/bundle_manifest.json').write_text(json.dumps({'files':manifest,'archive_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()},indent=2))
print('BUNDLE',len(manifest),dest.stat().st_size,flush=True)
