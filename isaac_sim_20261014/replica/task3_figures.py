import pathlib,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=pathlib.Path(__file__).resolve().parent;out=R/'results/task3_figures';out.mkdir(exist_ok=True)
v6=np.load(R/'results/task3_expert_v006/000046.npz');v5=np.load(R/'results/task2_accept_pt16/000046.npz');t=v6['t']-v6['t'][0];u=v6['cmd']
fig,axs=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
for j,ax in zip([0,6],axs[0]):
 for name,q in [('Recording',v6['refq']),('v005',v5['q']),('v006',v6['q'])]:ax.plot(t,(q[:,j]-u[:,j])*1000,label=name,lw=1.5)
 ax.set(title=f'Left J{j+1}: observed - commanded',xlabel='Simulation time (s)',ylabel='Offset (mrad)');ax.grid(alpha=.25);ax.legend()
for j,ax in zip([0,6],axs[1]):
 for name,q in [('v005',v5['q']),('v006',v6['q'])]:ax.plot(t,(q[:,j]-v6['refq'][:,j])*1000,label=name,lw=1.5,color={'v005':'tab:orange','v006':'tab:green'}[name])
 ax.axhline(0,color='gray',lw=.6);ax.set(title=f'Left J{j+1}: error vs recording',xlabel='Simulation time (s)',ylabel='Error (mrad)');ax.grid(alpha=.25);ax.legend()
fig.suptitle('Frozen validation scene 000046; expert replay; calibration uses train split only')
fig.savefig(out/'controller_fidelity.png',dpi=160);plt.close(fig)
paths=[R/'results'/f'task3_A_{v}_s0/task3_analysis.json' for v in ['v005','v006']]
if all(p.exists() for p in paths):
 data=[json.loads(p.read_text())['episodes'] for p in paths];fig,axs=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
 for ax,key,label,limits in zip(axs,['release_1_s','release_2_s','first_close_after_release_2_s'],['Release #1','Release #2','First close after release #2'],[(24,25.4),(48.1,49.5),(71.6,72.7)]):
  for k,rows in enumerate(data):ax.plot(range(7),[r[key] for r in rows],marker='o',label=['v005','v006'][k])
  ax.axhspan(*limits,color='green',alpha=.2,label='Official observed range');ax.set(title=label,xlabel='Frozen validation scene',ylabel='Simulation time (s)',xticks=range(7),xticklabels=[r['scene'][-2:] for r in data[0]]);ax.grid(alpha=.2)
 axs[0].legend(fontsize=8);fig.suptitle('Model A, seed 0; official scenes unknown (unpaired comparison)');fig.savefig(out/'closed_loop_timing.png',dpi=160);plt.close(fig)
print('Saved figures',out)
