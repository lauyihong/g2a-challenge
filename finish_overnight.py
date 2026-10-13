"""Finite postprocessing after both GPU evaluation lanes have exited."""
import json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/nvme4/tower-challenge-training');D=R/'comparison/overnight';O=D/'report'
deadline=datetime.fromisoformat('2026-10-12T12:26:00+00:00').timestamp()
os.environ.update(CUDA_VISIBLE_DEVICES='0',WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1')
while not (D/'evaluation_complete.json').exists():
 assert time.time()<deadline,'Deadline reached before postprocessing'
 if subprocess.run(['systemctl','is-failed','--quiet','tower-overnight-evaluation']).returncode==0:raise RuntimeError('Evaluation failed; inspect before retry')
 time.sleep(20)
py=str(R/'.venv/bin/python')
commands=[([py,str(R/'report_overnight.py')],O/'verification.json'),
 ([py,str(R/'export_overnight_candidate.py')],O/'act_candidate_manifest.json'),
 ([py,str(R/'check_comparison_interface.py'),'--checkpoint',str(O/'act_candidate.pt'),'--report',str(O/'interface_check.json')],O/'interface_check.json'),
 ([py,str(R/'package_overnight.py')],O/'bundle_manifest.json')]
O.mkdir(exist_ok=True)
for i,(command,done) in enumerate(commands):
 if done.exists():continue
 with (D/('postprocess_'+str(i)+'.log')).open('w') as f:
  p=subprocess.run(command,env=os.environ,stdout=f,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.time()))
 assert p.returncode==0 and done.exists(),f'Postprocess {i} failed'
(D/'compute_complete.json').write_text(json.dumps({'completed_utc':datetime.now(timezone.utc).isoformat(),'status':'Experiments, verification, candidate interface and initial archive complete; agent must review results, write final project documentation and sync artifacts before goal is complete.'}))
