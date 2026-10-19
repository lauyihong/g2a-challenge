"""Shared Isaac launcher: all artifacts local; NVIDIA telemetry consent disabled."""
import os
os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
os.environ.setdefault('TMPDIR','/root/autodl-tmp/tmp')
os.environ.setdefault('XDG_CACHE_HOME','/root/autodl-tmp/cache')
def SimulationApp(config=None):
 from isaacsim import SimulationApp as App
 cfg=dict(config or {})
 cfg['enable_crashreporter']=False
 cfg['extra_args']=cfg.get('extra_args',[])+[
  '--/privacy/usage=false','--/privacy/performance=false','--/privacy/personalization=false',
  '--/telemetry/enableAnonymousData=false','--/telemetry/enableSentry=false','--/telemetry/enableNVDF=false',
  '--/telemetry/mode=cloud','--/telemetry/cloudLogEndpoint=file:///root/autodl-tmp/tower_sim/replica/results/telemetry_local_only.log',
 ]
 return App(cfg)
