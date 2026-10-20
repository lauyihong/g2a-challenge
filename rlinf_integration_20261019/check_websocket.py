"""Real localhost transport with the FP32 model; no Isaac or score claims."""
from common import *
import asyncio
import time
import numpy as np
import torch
from protocol_candidate import A,Candidate,noise_for_seed
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect

async def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    candidate=Candidate();track=candidate.track
    report={'utc':now(),'scope':'CPU FP32 actual WebSocket integration; synthetic observation; NOT simulator evaluation',
        'manifest':candidate.manifest,'checks':{},'gpu_used':False}
    rng=np.random.default_rng(1001)
    obs=dict(schema=track['observation_schema'],task_variant=track['variants'][0]['id'],instruction=track['variants'][0]['instruction'],
        step_index=0,sim_time_s=0.0,joint_positions=np.zeros((2,7),dtype='<f4'),gripper_widths_m=np.array([.08,.08],dtype='<f4'),
        images={c:rng.integers(0,256,(*hw,3),dtype=np.uint8) for c,hw in track['cameras'].items()})
    # An OS-assigned loopback port avoids all existing services and is closed by context exit.
    async with serve(A.handler_factory(candidate),'127.0.0.1',0,max_size=A.MAX_BYTES,ping_timeout=None) as server:
        port=server.sockets[0].getsockname()[1];report['temporary_loopback_port']=port
        async with connect(f'ws://127.0.0.1:{port}',max_size=A.MAX_BYTES,ping_timeout=None) as ws:
            md=A.unpack(await ws.recv());assert md['policy_id']==candidate.manifest['policy_id']
            report['checks']['metadata_identity']=True
            count=0
            async def request(kind,trial,**kwargs):
                nonlocal count
                count+=1
                r=dict(protocol=A.PROTOCOL,session_id='isolated-engineering',trial_id=trial,request_id=str(count),policy_id=md['policy_id'],type=kind,**kwargs)
                await ws.send(A.pack(r));reply=A.unpack(await asyncio.wait_for(ws.recv(),timeout=180))
                assert reply.get('request_id')==str(count),reply
                return reply
            replies=[]
            for trial,indices in [('first',[0,1]),('after-reset',[0])]:
                ack=await request('reset',trial,seed=42);assert ack['type']=='reset_ack' and ack['next_sample_index']==0
                for index in indices:
                    start=time.monotonic();r=await request('infer',trial,observation=obs)
                    assert r['type']=='infer_result',r
                    assert r['sample_index']==index and r['sample_seed']==A.sample_seed(42,index) and r['dt_s']==.1
                    actions=r['actions'];assert actions.shape==(16,16) and actions.dtype==np.dtype('<f4') and np.isfinite(actions).all()
                    assert (actions>=candidate.lo).all() and (actions<=candidate.hi).all()
                    replies.append(r)
                    print('REPLY',trial,index,round(time.monotonic()-start,3),flush=True)
            assert np.array_equal(replies[0]['actions'],replies[2]['actions'])
            assert not np.array_equal(noise_for_seed(A.sample_seed(42,0)),noise_for_seed(A.sample_seed(42,1)))
            report['checks'].update(reset_ack=True,sample_index_and_seed=True,canonical_noise_changes=True,
                chunk_shape_dtype_bounds=True,reset_reproduces_actions_bit_exact=True)
            report['inference_ms']=[r['server_timing']['infer_ms'] for r in replies]
            report['track_timeout_s']=track['inference_timeout_s']
            report['within_track_timeout']=all(ms<1000*track['inference_timeout_s'] for ms in report['inference_ms'])
            # Frozen runner consumes exactly the returned chunk; no future observation or state is supplied.
            write_report('v2/websocket.json',report)
    report['server_closed']=True;report['passed']=all(report['checks'].values());report['completed_utc']=now()
    write_report('v2/websocket.json',report);print('WEBSOCKET_PASS',flush=True)

if __name__=='__main__':asyncio.run(main())
