"""Adapters around the pinned official ACT and DP implementations."""
import sys
from pathlib import Path
import torch
from torch import nn
R=Path('/nvme4/tower-challenge-training/comparison/vendor')
sys.path[:0]=[str(R/'act'/'detr'),str(R/'diffusion_policy')]
from models.detr_vae import DETRVAE
from models.transformer import Transformer, TransformerEncoder, TransformerEncoderLayer
from models.position_encoding import PositionEmbeddingSine
from util.misc import NestedTensor
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D

class CachedBackbone(nn.Module):
    num_channels=512
    def __init__(self):
        super().__init__();self.position=PositionEmbeddingSine(128,normalize=True)
    def forward(self,x):
        pos=self.position(x[:1])
        return [x],[pos]

class ACT(nn.Module):
    def __init__(self,train_vision=False):
        super().__init__()
        tr=Transformer(d_model=256,nhead=8,num_encoder_layers=3,num_decoder_layers=4,dim_feedforward=1024,dropout=.1,return_intermediate_dec=False)
        en=TransformerEncoder(TransformerEncoderLayer(256,8,1024,.1),3)
        self.net=DETRVAE([CachedBackbone()],tr,en,18,16,['external','left_wrist','back_wrist'])
        # Upstream hard-codes 14-D ALOHA at these three projections.
        self.net.input_proj_robot_state=nn.Linear(18,256)
        self.net.encoder_action_proj=nn.Linear(18,256)
        self.net.encoder_joint_proj=nn.Linear(18,256)
        self.train_vision=train_vision
        if train_vision:
            from torchvision.models import resnet18
            backbone=resnet18(weights=None)
            backbone.load_state_dict(torch.load(R.parent/'torch-cache/hub/checkpoints/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
            self.encoder=nn.Sequential(*list(backbone.children())[:-2])
            self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
            self.register_buffer('rgb_std',torch.tensor([.229,.224,.225])[None,:,None,None])
    def train(self,mode=True):
        super().train(mode)
        if self.train_vision:self.encoder.eval()  # Keep ImageNet BN running statistics; affine parameters still train.
        return self
    def forward(self,features,state,actions=None):
        if self.train_vision:
            images=features.flatten(0,1).permute(0,3,1,2).float()/255.
            features=self.encoder((images-self.rgb_mean)/self.rgb_std).half().float().reshape(len(state),3,512,7,7)
        mask=None if actions is None else torch.zeros(actions.shape[:2],device=actions.device,dtype=torch.bool)
        out,_,latent=self.net(state,features,None,actions=actions,is_pad=mask)
        return out,latent

class DP(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature=nn.Sequential(nn.Conv2d(512,32,1),nn.SiLU(),nn.Flatten(),nn.Linear(32*7*7,128),nn.LayerNorm(128))
        self.net=ConditionalUnet1D(input_dim=18,global_cond_dim=3*128+18,diffusion_step_embed_dim=128,
                                  down_dims=[128,256,512],cond_predict_scale=True)
    def encode(self,features,state):
        return torch.cat([self.feature(features.flatten(0,1)).reshape(len(state),-1),state],-1)
    def forward(self,noisy,t,condition): return self.net(noisy,t,global_cond=condition)

class StateMLP(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(18,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,16*18))
    def forward(self,state):return self.net(state).reshape(-1,16,18)
