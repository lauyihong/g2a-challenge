"""Wait for the finite training matrix, freeze choices, then evaluate on at most two GPUs."""
import concurrent.futures,json,os,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
R=Path('/nvme4/tower-challenge-training');C=R/'comparison';D=C/'overnight'
deadline=datetime.fromisoformat('2026-10-12T12:26:00+00:00').timestamp()
os.environ.update(TOWER_DEADLINE='2026-10-12T12:26:00+00:00',WANDB_MODE='disabled',HF_HUB_DISABLE_TELEMETRY='1',DO_NOT_TRACK='1',OPENBLAS_NUM_THREADS='8',OMP_NUM_THREADS='8')
def run(command,device,log):
 with (D/log).open('w') as f:
  p=subprocess.run(command,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(device)},stdout=f,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.time()))
 assert p.returncode==0,f'Inspect {D/log}'
while not all((D/(lane+'_complete.json')).exists() for lane in ['torch','pi']):
 assert time.time()<deadline,'Deadline reached waiting for training'
 for unit in ['tower-overnight-torch','tower-overnight-pi']:
  if subprocess.run(['systemctl','is-failed','--quiet',unit]).returncode==0:raise RuntimeError(unit+' failed; fix before evaluating')
 time.sleep(20)
py=str(R/'.venv/bin/python');pipy=str(C/'vendor/openpi/.venv/bin/python')
if not (D/'FROZEN_CANDIDATES.json').exists():run([py,str(R/'freeze_overnight.py')],0,'freeze.log')
frozen=json.loads((D/'FROZEN_CANDIDATES.json').read_text())
def torch_lane():
 for name in frozen['new_runs']:
  if name.startswith('pi05'):continue
  if not (C/'runs'/name/'final_test.json').exists():run([py,str(R/'comparison_evaluate.py'),'--runs',name,'--split','test'],0,'regression_'+name+'.log')
 for group in ['act_frozen','act_visual','dp']:
  name=frozen['representatives'][group]
  if not (D/'robustness'/name/'complete.json').exists():run([py,str(R/'overnight_robustness.py'),'--run',name,'--backend','torch'],0,'robustness_'+name+'.log')
def pi_lane():
 name='pi05_lora_s43_extended'
 if not (C/'runs'/name/'eval_test_zero0.json').exists():run([pipy,str(R/'comparison_pi05.py'),'--name',name,'--steps','2000','--seed','43','--eval-only','--split','test'],1,'regression_'+name+'.log')
 name=frozen['representatives']['pi05']
 if not (D/'robustness'/name/'complete.json').exists():run([pipy,str(R/'overnight_robustness.py'),'--run',name,'--backend','pi'],1,'robustness_'+name+'.log')
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(torch_lane),pool.submit(pi_lane)]
 results=[f.result() for f in futures]
(D/'evaluation_complete.json').write_text(json.dumps({'completed_utc':datetime.now(timezone.utc).isoformat(),'status':'all regression and sensitivity evaluations complete'}))
