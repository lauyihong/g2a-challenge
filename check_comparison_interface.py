"""Local authenticated WebSocket round-trip using real validation observations."""
import argparse,hashlib,io,json,secrets,sys,threading,time
from pathlib import Path
import h5py,numpy as np
from PIL import Image
from websockets.sync.client import connect
from comparison_policy import Policy
R=Path('/nvme4/tower-challenge-training/comparison')
sys.path.insert(0,str(R/'interface'))
from serve_policy import make_server,packb,unpackb
protocol=json.loads((R/'data_protocol.json').read_text());episode=protocol['split']['validation'][0]
source=next((R.parent/'data').rglob(episode+'.hdf5'))
ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',default=str(R/'report/act_candidate.pt'));ap.add_argument('--report',default=str(R/'interface_check.json'));args=ap.parse_args()
policy=Policy(args.checkpoint);key=secrets.token_urlsafe(32)
observations=[]
with h5py.File(source) as f:
 for index in [0,600,1200]:
  rgb={}
  for cam in f['observations/images']:
   blob=f['observations/images/'+cam][index]
   rgb[cam]=np.array(Image.open(io.BytesIO(blob.tobytes() if isinstance(blob,np.ndarray) else bytes(blob))).convert('RGB'))
  observations.append({'images':rgb,'state':np.concatenate([f['observations/qpos'][index],f['observations/lifter/position_mm'][index]]).astype('float32'),'prompt':f.attrs['instruction']})
outputs=[];lat=[]
with make_server(policy,'127.0.0.1',0,api_key=key) as server:
 port=server.socket.getsockname()[1];thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
 for connection_id in range(2):
  connection=[]
  with connect(f'ws://127.0.0.1:{port}',additional_headers={'Authorization':'Api-Key '+key},max_size=64000000) as client:
   meta=unpackb(client.recv());assert meta['action_dim']==18 and meta['action_horizon']==16
   for obs in observations:
    begin=time.monotonic();client.send(packb(obs));actions=unpackb(client.recv())['actions'];lat.append(time.monotonic()-begin)
    assert actions.shape==(16,18) and np.isfinite(actions).all();connection.append(actions)
  outputs.append(connection)
 server.shutdown();thread.join(timeout=5)
assert np.allclose(outputs[0],outputs[1])
assert not np.allclose(outputs[0][0],outputs[0][1]),'Policy must respond to changing observation'
report={'status':'passed','checkpoint':args.checkpoint,'checkpoint_sha256':hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
 'code_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ['comparison_policy.py','comparison_models.py','check_comparison_interface.py']},
 'connections':2,'requests_each':3,'images':'4 native 480x640 RGB inputs, policy uses documented 3 views',
 'action_shape':[16,18],'episode':episode,'same_input_reproducible':True,'changing_observation_changes_action':True,'mean_latency_ms':float(np.mean(lat)*1000),
 'scope':'server-local offline interface check only; no simulator and no official submission'}
destination=Path(args.report)
assert not destination.exists(),'Refusing to overwrite an interface result'
destination.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
