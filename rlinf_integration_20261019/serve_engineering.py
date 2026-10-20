"""Bounded CPU FP32 engineering endpoint. No public route or BF16 candidate."""
from common import *
import asyncio
import argparse
import numpy as np
import torch
from protocol_candidate import Candidate,A,noise_for_seed
from websockets.asyncio.server import serve

class CapturingCandidate(Candidate):
    def __init__(self):
        super().__init__();self.count=0
        self.manifest['files'][str(pathlib.Path(__file__))]=sha(__file__)
        digest=hashlib.sha256(json.dumps(self.manifest['files'],sort_keys=True).encode()).hexdigest()
        self.manifest.update(artifact_identity='sha256:'+digest,policy_id='rlinf-mt30000-fp32-live-'+digest[:12])
    def raw(self,obs,seed):
        self.prepare(obs)
        encoded=self.core.adapter.from_official_observation(obs)
        noise=noise_for_seed(seed).copy()
        actions=self.core.predict_encoded(encoded,noise,num_steps=10)
        dest=HERE/f'fixtures/v3/live_case{self.count}.npz'
        np.savez(dest,**encoded,noise=noise,step10=actions,task=np.array(obs['task_variant']))
        print(json.dumps({'case':self.count,'step':obs['step_index'],'sample_seed':seed,'fixture_sha256':sha(dest)}),flush=True)
        self.count+=1
        return self.core.adapter.decode(actions,[obs['task_variant']])[0]

async def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=int,default=900);args=ap.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    ready=HERE/'reports/v3/live_ready.json'
    if ready.exists():raise RuntimeError('Existing live session record; refuse reuse')
    candidate=CapturingCandidate()
    async with serve(A.handler_factory(candidate),'127.0.0.1',0,max_size=A.MAX_BYTES,ping_timeout=None) as server:
        port=server.sockets[0].getsockname()[1]
        write_report('v3/live_ready.json',{'utc':now(),'port':port,'manifest':candidate.manifest})
        print('READY',port,candidate.manifest['policy_id'],flush=True)
        try:await asyncio.wait_for(asyncio.Future(),timeout=args.seconds)
        except asyncio.TimeoutError:pass

if __name__=='__main__':asyncio.run(main())
