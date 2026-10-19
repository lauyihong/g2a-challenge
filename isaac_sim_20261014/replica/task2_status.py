import json,pathlib
r=pathlib.Path('/root/autodl-tmp/tower_sim/replica/results')
for p in sorted(r.glob('task2*/summary.json')):
 a=json.loads(p.read_text());print(p.parent.name)
 if isinstance(a,list):
  for x in a:
   t=x.get('timing',{});rr=t.get('request_render_s',[])
   print(x.get('scene',x.get('sim_s')),x.get('completed_replay'),x.get('final_status',{}).get('xy_error_mm'), 'render_mean_s',sum(rr)/len(rr) if rr else x.get('render_s'),'physics_s',t.get('physics_s'))
 else:print({k:v for k,v in a.items() if k not in ['metrics','final_status']})
