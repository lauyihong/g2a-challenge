"""Read-only progress stream; no GPU, no policy connections."""
import pathlib,json,time,datetime
R=pathlib.Path(__file__).resolve().parent/'results'
while True:
 out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),batches={},active=[])
 for p in sorted(R.glob('task3*/aggregate.json')):
  s=json.loads(p.read_text());models={}
  for r in s['episodes']:
   ss=r.get('summary',{})
   if not ss.get('full_210s_evaluation'):continue
   key=r.get('model','A');m=models.setdefault(key,dict(n=0,s5=0,s10=0,s15=0));m['n']+=1
   for mm in [5,10,15]:m['s'+str(mm)]+=ss['final_status']['success_by_xy_mm'][str(mm)]
  out['batches'][p.parent.name]=dict(completed=s['completed_210s'],planned=s['requested'],models=models)
 for p in sorted(R.glob('task3*/progress.json')):
  if (p.parent/'summary.json').exists() or (p.parent/'ABORTED.json').exists():continue
  s=json.loads(p.read_text());out['active'].append(dict(tag=p.parent.name,sim_s=s.get('sim_seconds'),wall_s=round(s.get('wall_s',0),1)))
 finish=(R/'task3_finish.log').read_text() if (R/'task3_finish.log').exists() else ''
 out['finished']='TASK3_MATRIX_AND_REPORT_COMPLETE' in finish
 print(json.dumps(out),flush=True)
 if out['finished']:break
 time.sleep(50)
