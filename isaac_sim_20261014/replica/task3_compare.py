import pathlib,json,numpy as np,datetime
R=pathlib.Path(__file__).resolve().parent;result={};bounds={'release_1_s':(24.,25.4),'release_2_s':(48.1,49.5),'first_close_after_release_2_s':(71.6,72.7)}
for v in ['v005','v006']:
 data=json.loads((R/'results'/f'task3_A_{v}_s0/task3_analysis.json').read_text());rows=data['episodes'];assert len(rows)==7
 metrics={}
 for key,(lo,hi) in bounds.items():
  x=[r[key] for r in rows];assert None not in x
  metrics[key]=dict(mean=float(np.mean(x)),min=float(min(x)),max=float(max(x)),mean_distance_to_official_range=float(np.mean([max(lo-z,0,z-hi) for z in x])),within_official_range=sum(lo<=z<=hi for z in x))
 x=[r['closes_after_release_2'] for r in rows];metrics['closes_after_release_2']=dict(mean=float(np.mean(x)),min=min(x),max=max(x),mae_to_five=float(np.mean(abs(np.array(x)-5))),exactly_five=sum(z==5 for z in x))
 result[v]=metrics
changes={key:dict(v005=result['v005'][key]['mean_distance_to_official_range'],v006=result['v006'][key]['mean_distance_to_official_range']) for key in bounds}
changes['closes_after_release_2']=dict(v005=result['v005']['closes_after_release_2']['mae_to_five'],v006=result['v006']['closes_after_release_2']['mae_to_five'])
for r in changes.values():r['reduction_percent']=100*(1-r['v006']/r['v005']) if r['v005'] else None
wins=sum(r['v006']<r['v005'] for r in changes.values());losses=sum(r['v006']>r['v005'] for r in changes.values())
selected='v006' if wins>=losses else 'v005'
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),metrics=result,errors=changes,v006_better_components=wins,v005_better_components=losses,selected=selected,selection_rule='Lower error on a majority of four behavioural components; tie chooses v006 because expert state fidelity improved. No policy success-rate selection or parameter tuning.',official_reference='User-provided analysis of six official complete episodes; scenes unknown, unpaired; official raw logs not independently reprocessed here.')
(R/'results/task3_comparison.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
