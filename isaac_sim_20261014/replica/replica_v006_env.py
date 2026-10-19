"""Demo-fitted actuator setpoint drift. Observations always come from PhysX.

Only the drive reference changes: b(t)=static + velocity*t + relaxation*exp(-t/tau).
The velocity term models a biased actuator reference integrator. It is not an
identified official implementation. No runtime demonstration access or state writes.
"""
import numpy as np
from replica_fast_env import Replica as BaseReplica,W

class Replica(BaseReplica):
 def reset(self,scene):
  self.actuator_elapsed=0.
  return super().reset(scene)
 def step(self,q,dt=1/30):
  bias=self.cfg.get('actuator_reference_bias')
  if not bias:return super().step(q,dt)
  tau=self.cfg.get('arm_filter_tau_s',[[0]*7]*2)
  tt=np.r_[tau[0],0,tau[1],0];alpha=np.where(tt>0,1-np.exp(-1/self.hz/np.maximum(tt,1e-12)),1)
  static=np.asarray(bias['static_rad']);velocity=np.asarray(bias['velocity_rad_s'])
  relax=np.asarray(bias.get('relaxation_rad',np.zeros((2,7))));rtau=np.asarray(bias.get('relaxation_tau_s',np.ones((2,7))))
  for _ in range(round(dt*self.hz)):
   self.filtered+=(np.asarray(q)-self.filtered)*alpha
   self.actuator_elapsed+=1/self.hz
   offset=static+velocity*self.actuator_elapsed+relax*np.exp(-self.actuator_elapsed/rtau)
   target=self.filtered.copy();target[:7]+=offset[0];target[8:15]+=offset[1]
   self.command(target);self.sim.step(render=False)
  self.t+=dt
  return self.state()
