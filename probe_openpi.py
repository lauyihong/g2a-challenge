import faulthandler,importlib,sys
faulthandler.enable(all_threads=True)
sys.path.insert(0,'/nvme4/tower-challenge-training/comparison/vendor/openpi/scripts')
for name in ['numpy','requests','jax','flax.nnx','torch','openpi.models.model','openpi.models.tokenizer','openpi.training.config','train']:
 print('IMPORTING',name,flush=True)
 m=importlib.import_module(name)
 print('IMPORTED',name,getattr(m,'__version__',''),flush=True)
print('PROBE_OK',flush=True)
import jax
print('CHECKING_JAX_DEVICES',flush=True)
print(jax.devices(),flush=True)
print(jax.numpy.ones((8,8)).sum().block_until_ready(),flush=True)
