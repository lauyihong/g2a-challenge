import pathlib,json,datetime,sys
R=pathlib.Path(__file__).resolve().parent/'results';print(datetime.datetime.now(datetime.timezone.utc).isoformat())
for p in sorted(R.glob('task3*/aggregate.json')):
 s=json.loads(p.read_text());models={}
 for r in s['episodes']:
  ss=r.get('summary',{})
  if not ss.get('full_210s_evaluation'):continue
  key=r.get('model','A');m=models.setdefault(key,dict(n=0,success5=0,success10=0,success15=0));m['n']+=1
  for mm in [5,10,15]:m['success'+str(mm)]+=ss['final_status']['success_by_xy_mm'][str(mm)]
 print(p.parent.name,{k:s.get(k) for k in ['requested','finished','completed_210s']},models)
for p in sorted(R.glob('task3*/progress.json')):
 if not (p.parent/'summary.json').exists() and not (p.parent/'ABORTED.json').exists():
  s=json.loads(p.read_text());print('ACTIVE',p.parent.name,s.get('sim_seconds'),s.get('wall_s'))
for p in sorted(R.glob('task3_hold*/summary.json')) if '--details' in sys.argv else []:
 s=json.loads(p.read_text());print('HOLD',p.parent.name,s['slope'],s['intercept'])
for p in pathlib.Path('/proc').glob('[0-9]*/cmdline') if '--details' in sys.argv else []:
 try:a=p.read_bytes().split(b'\0')
 except OSError:continue
 names=[x.decode(errors='replace') for x in a if x.endswith(b'.py')]
 if any('task3' in x or 'closed_loop_fast.py' in x for x in names):print(p.parent.name,names)
