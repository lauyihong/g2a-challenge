"""Verify local download against server manifests without extracting archive contents."""
import hashlib,json,tarfile
from datetime import datetime,timezone
from pathlib import Path
R=Path(__file__).resolve().parent;D=R/'overnight_results'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
manifest=json.loads((D/'bundle_manifest.json').read_text());bundle=D/manifest['file']
assert bundle.stat().st_size==manifest['bytes'] and sha(bundle)==manifest['sha256']
verified=[];document_hashes={};local_code_hashes={}
with tarfile.open(bundle,'r:gz') as t:
 members=[m for m in t.getmembers() if m.isfile()]
 assert len(members)==len(manifest['files']) and {m.name for m in members}==set(manifest['files'])
 for member in members:
  digest=hashlib.sha256(t.extractfile(member).read()).hexdigest();assert digest==manifest['files'][member.name],member.name
  verified.append(member.name)
  if member.name.startswith('docs/'):
   name=Path(member.name).name;assert sha(R/name)==digest,name;document_hashes[name]=digest
  if member.name.startswith('code/'):
   name=Path(member.name).name
   if (R/name).exists():assert sha(R/name)==digest,name;local_code_hashes[name]=digest
decision=json.loads((D/'deployment_recommendation.json').read_text());visual=json.loads((D/'act_candidate_manifest.json').read_text())
models={'act_frozen_candidate.pt':decision['primary']['sha256'],'act_candidate.pt':visual['export_sha256']}
for name,digest in models.items():assert sha(D/name)==digest
assert json.loads((D/'completion_audit.json').read_text())['status']=='passed'
assert json.loads((D/'verification.json').read_text())['status']=='passed'
audit=Path.home()/'.codex/automations/task3-2/automation.toml'
assert 'status = "PAUSED"' in audit.read_text(encoding='utf-8')
out={'status':'passed','at_utc':datetime.now(timezone.utc).isoformat(),'bundle_sha256':manifest['sha256'],'bundle_bytes':manifest['bytes'],
 'archive_member_hashes_verified':len(verified),'local_and_remote_document_hashes_match':document_hashes,'local_and_bundled_code_hashes_match':local_code_hashes,
 'model_sha256':models,'heartbeat_status':'PAUSED','server_computation_audit':'completion_audit.json',
 'scope':'Server bundle and every internal member verified locally; both model exports, final project documents and code match; no archive extracted'}
(D/'delivery_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
