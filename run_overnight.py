"""Bounded two-lane server workflow. One process/GPU per lane; never evaluates test here."""
import argparse,hashlib,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/nvme4/tower-challenge-training');C=R/'comparison';D=C/'overnight'
DEADLINE='2026-10-12T12:26:00+00:00'
ap=argparse.ArgumentParser();ap.add_argument('lane',choices=['torch','pi']);args=ap.parse_args()
D.mkdir(exist_ok=True);os.environ.update(TOWER_DEADLINE=DEADLINE,WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',TOKENIZERS_PARALLELISM='false')
assert os.environ['CUDA_VISIBLE_DEVICES']==('0' if args.lane=='torch' else '1')
history=[]
def execute(command,done):
 if done.exists():
  history.append({'command':command,'status':'already_complete','artifact':str(done)});return
 remaining=datetime.fromisoformat(DEADLINE).timestamp()-time.time()
 assert remaining>0,'Overnight deadline reached'
 entry={'command':command,'start_utc':datetime.now(timezone.utc).isoformat()};history.append(entry)
 (D/(args.lane+'_status.json')).write_text(json.dumps(history,indent=2))
 logfile=D/(args.lane+'_'+str(len(history))+'.log');entry['log']=str(logfile)
 with logfile.open('w') as f:
  result=subprocess.run(command,env=os.environ,stdout=f,stderr=subprocess.STDOUT,timeout=remaining)
 entry.update(returncode=result.returncode,end_utc=datetime.now(timezone.utc).isoformat())
 (D/(args.lane+'_status.json')).write_text(json.dumps(history,indent=2))
 assert result.returncode==0 and done.exists(),f'Inspect {logfile}'
 print('COMPLETE',command,flush=True)
if args.lane=='torch':
 py=str(R/'.venv/bin/python')
 matrix=[('act_s44','act',44,4000,[]),('act_s45','act',45,4000,[]),('dp_minmax_s43','dp',43,12000,['--normalization','minmax']),
  ('act_e2e_s42','act',42,4000,['--train-vision']),('act_e2e_s43','act',43,4000,['--train-vision'])]
 for name,method,seed,steps,extra in matrix:
  execute([py,str(R/'comparison_run.py'),'--name',name,'--method',method,'--seed',str(seed),'--steps',str(steps)]+extra,C/'runs'/name/'complete.json')
  execute([py,str(R/'comparison_evaluate.py'),'--runs',name,'--split','validation'],C/'runs'/name/'final_validation.json')
else:
 py=str(C/'vendor/openpi/.venv/bin/python')
 for name,steps,parent in [('pi05_lora_s43',1000,None),('pi05_lora_s43_extended',2000,'pi05_lora_s43')]:
  monitor=subprocess.Popen([str(R/'.venv/bin/python'),str(R/'watch_pi_tensorboard.py'),name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  try:
   execute([py,str(R/'comparison_pi05.py'),'--name',name,'--seed','43','--steps',str(steps)]+(['--resume-from',parent] if parent else []),C/'runs'/name/'complete.json')
  finally:
   monitor.terminate();monitor.wait()
 execute([py,str(R/'comparison_pi05.py'),'--name','pi05_lora_s43_extended','--steps','2000','--seed','43','--eval-only','--split','validation'],C/'runs/pi05_lora_s43_extended/eval_validation_zero0.json')
(D/(args.lane+'_complete.json')).write_text(json.dumps({'finished_utc':datetime.now(timezone.utc).isoformat(),'history':history},indent=2))
