"""Passive episode diagnostics. Never consumed by the policy or control path."""
import numpy as np

class EpisodeMetrics:
    def __init__(self, initial, initial_state):
        self.initial=np.array(initial);self.streak=np.zeros(2,int);self.max_streak=self.streak.copy()
        self.closed=np.array(initial_state)[[7,15]]<.05
        self.releases=np.zeros(2,int);self.closes_after_second=np.zeros(2,int)
        self.max_non_target=np.zeros(6);self.last_held=np.zeros(2,bool)
    def update(self,step,action,blocks,contacts):
        events=[];width=np.asarray(action)[[7,15]]
        for arm in range(2):
            if not self.closed[arm] and width[arm]<.05:
                self.closed[arm]=True
                if self.releases[arm]>=2:self.closes_after_second[arm]+=1
                events.append(dict(type='gripper_close_command',arm=arm,step=step,after_second_release=bool(self.releases[arm]>=2)))
            elif self.closed[arm] and width[arm]>.07:
                self.closed[arm]=False;self.releases[arm]+=1
                events.append(dict(type='gripper_release_command',arm=arm,step=step,release_index=int(self.releases[arm])))
        bilateral=(np.linalg.norm(contacts,axis=-1)>.01).all(axis=1).any(axis=0)
        held=bilateral & ((blocks[6:,2]-self.initial[6:,2])>.02)
        self.streak=np.where(held,self.streak+1,0);self.max_streak=np.maximum(self.max_streak,self.streak)
        for i in range(2):
            if self.streak[i]==5:events.append(dict(type='bilateral_grasp_verified',block=i+6,step=step))
            if self.last_held[i] and not held[i]:events.append(dict(type='bilateral_lift_contact_ended',block=i+6,step=step))
        self.last_held=held
        self.max_non_target=np.maximum(self.max_non_target,np.linalg.norm(blocks[:6,:3]-self.initial[:6,:3],axis=1))
        return events
    def summary(self,blocks):
        return dict(both_blocks_grasped=bool((self.max_streak>=5).all()),grasp_success_each=(self.max_streak>=5).tolist(),
            bilateral_lift_max_contiguous_s=(self.max_streak*.1).tolist(),
            release_commands_each_arm=self.releases.tolist(),gripper_closes_after_second_release_each_arm=self.closes_after_second.tolist(),
            gripper_closes_after_second_release=int(self.closes_after_second[1]),
            non_target_max_displacement_mm=(self.max_non_target*1000).tolist(),
            non_target_blocks_moved_over_10mm=np.flatnonzero(self.max_non_target>.01).tolist(),
            non_target_final_displacement_mm=(np.linalg.norm(blocks[:6,:3]-self.initial[:6,:3],axis=1)*1000).tolist(),
            metric_notes='Grasp: bilateral >0.01N and lift >20mm for >=0.5s at 10Hz. Command events: <50/>70mm hysteresis per arm; scalar close count uses back arm. Non-target blocks 0..5 are frozen kinematic foundations, so disturbance metric is structurally limited.')
