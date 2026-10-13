import json,collections
from pathlib import Path
import numpy as np
import h5py
from PIL import Image,ImageDraw
R=Path('/nvme4/tower-challenge-training');C=R/'comparison'
p=json.loads((C/'data_protocol.json').read_text());n=dict(np.load(C/'norms.npz'))
groups=collections.defaultdict(list)
for a in p['audit']:
    s=next(s for s,es in p['split'].items() if a['episode'] in es)
    groups[json.dumps(a['initial_layout_rounded_mm'])].append([s,a['episode']])
report={'split':{s:len(es) for s,es in p['split'].items()},'active_action_dimensions':np.flatnonzero(n['active']).tolist(),
 'successes':sum(a['terminal_success'] for a in p['audit']),'frames_10hz':sum(a['frames_10hz'] for a in p['audit']),
 'repeated_initial_layouts':[g for g in groups.values() if len(g)>1]}
raw=next((R/'data').rglob(p['split']['train'][0]+'.hdf5'),None)
if raw is None:raw=next((R/'data').rglob(p['split']['train'][0]+'.h5'),None)
if raw:
 with h5py.File(raw) as f:
  report['example_attrs']={k:str(v) for k,v in f.attrs.items()}
  report['phase_attrs']={k:str(v) for k,v in f['sim/task_phase'].attrs.items()}
(C/'audit_summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
im=Image.new('RGB',(224*3,248*3))
frames=np.load(C/'prepared'/p['split']['train'][3]/'images.npy',mmap_mode='r')
for row,i in enumerate([0,len(frames)//2,len(frames)-1]):
 for cam in range(3):
  im.paste(Image.fromarray(frames[i,cam]),(cam*224,row*248+24))
  ImageDraw.Draw(im).text((cam*224+4,row*248+4),f'{p["cameras"][cam]} t={i/10:.1f}s',fill='white')
im.save(C/'training_views.png')
