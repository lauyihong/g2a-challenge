"""Tower MT30000 input/output adapter, without JAX or privileged inputs.

Does not open sockets, control a simulator, clip actions, or alter scheduling.
Full protocol validation/bounding remains the frozen service adapter's job.
"""
from pathlib import Path
import numpy as np
import sentencepiece
from PIL import Image

CAMERAS = ('left_back_camera','left_wrist_camera','back_wrist_camera')
IMAGE_KEYS = ('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')
OBSERVATION_KEYS_READ = ('task_variant','instruction','joint_positions',
    'gripper_widths_m','images.left_back_camera','images.left_wrist_camera','images.back_wrist_camera')

def to_v007_actions(raw, track):
    """Frozen protocol bridge: model 18 dims -> joint16, published bounds only."""
    raw = np.asarray(raw)
    if raw.shape != (16,18) or not np.isfinite(raw).all():
        raise ValueError('invalid_model_output')
    if track['action_dt_s'] != 0.1 or track['max_chunk_actions'] < 16:
        raise ValueError('Incompatible track')
    lo,hi = (np.asarray(track[k],dtype='<f4') for k in ['action_lower','action_upper'])
    if lo.shape != (16,) or hi.shape != (16,):
        raise ValueError('Expected joint16 bounds')
    result = np.clip(raw[:,:16],lo,hi).astype('<f4')
    return result

class TowerAdapter:
    def __init__(self, assets, tokenizer):
        self.norm = dict(np.load(Path(assets)/'norms_mt.npz', allow_pickle=False))
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer))

    def encode(self, images, state, prompts):
        images, state = np.asarray(images), np.asarray(state)
        n = len(state)
        if state.shape != (n,18) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError('Expected finite float32 [B,18]')
        if images.shape != (n,3,224,224,3) or images.dtype != np.uint8 or len(prompts) != n:
            raise ValueError('Expected uint8 [B,3,224,224,3] and B prompts')
        st = np.clip((state-self.norm['state_center'])/self.norm['state_scale'], -1, 1)
        tokens, masks = [], []
        for prompt, s in zip(prompts,st):
            prompt = prompt.strip().replace('_',' ').replace('\n',' ')
            bins = np.digitize(s, np.linspace(-1,1,257)[:-1])-1
            text = f"Task: {prompt}, State: {' '.join(map(str,bins))};\nAction: "
            ids = self.sp.encode(text, add_bos=True)
            if len(ids) >= 128:
                raise ValueError('Instruction reaches token limit')
            tokens.append(ids+[0]*(128-len(ids)))
            masks.append([True]*len(ids)+[False]*(128-len(ids)))
        return {'images':images.astype(np.float32)/255.0*2.0-1.0,
                'state':np.pad(st,((0,0),(0,14))),
                'tokens':np.array(tokens,dtype=np.int32),
                'token_masks':np.array(masks,dtype=bool),
                'image_masks':np.ones((n,3),dtype=bool)}

    def from_official_observation(self, obs):
        task = obs['task_variant']
        if 'active_'+task not in self.norm:
            raise ValueError('Unsupported task variant')
        q = np.asarray(obs['joint_positions'],dtype=np.float32)
        g = np.asarray(obs['gripper_widths_m'],dtype=np.float32)
        if q.shape != (2,7) or g.shape != (2,):
            raise ValueError('Invalid joint/gripper shape')
        state = np.concatenate([q[0],g[:1],q[1],g[1:],np.zeros(2,np.float32)])[None]
        images = []
        for c in CAMERAS:
            x = np.asarray(obs['images'][c])
            if x.dtype != np.uint8 or x.shape != (480,640,3):
                raise ValueError('Invalid official image')
            if c == 'left_back_camera':
                x = np.ascontiguousarray(x[::-1,::-1])
            images.append(np.asarray(Image.fromarray(x).resize((224,224),Image.Resampling.BILINEAR)))
        suffix = {'2':' (two-layer variant)','3':' (three-layer variant)'}[task.rsplit('_',1)[1]]
        return self.encode(np.stack(images)[None],state,[obs['instruction']+suffix])

    def decode(self, actions, tasks):
        x = np.asarray(actions,dtype=np.float32)
        if x.shape != (len(tasks),16,32) or not np.isfinite(x).all():
            raise ValueError('Invalid model action')
        raw = x[:,:,:18]*self.norm['action_scale']+self.norm['action_center']
        for b,task in enumerate(tasks):
            active = self.norm['active_'+task].astype(bool)
            raw[b][:,~active] = self.norm['action_mean_'+task][~active]
        return raw
