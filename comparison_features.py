import json, os, time
from pathlib import Path
import numpy as np
import torch
from torchvision.models import resnet18, ResNet18_Weights

ROOT=Path('/nvme4/tower-challenge-training/comparison')
os.environ['TORCH_HOME']=str(ROOT/'torch-cache')
torch.set_num_threads(8)
torch.manual_seed(42)
model=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
model=torch.nn.Sequential(*list(model.children())[:-2]).cuda().eval()
mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
done=set()
deadline=time.monotonic()+7200
while time.monotonic()<deadline:
    for audit in sorted((ROOT/'prepared').glob('*/audit.json')):
        directory=audit.parent
        if directory.name in done: continue
        dest=directory/'features.npy'
        if (directory/'features.complete').exists(): done.add(directory.name);continue
        images=np.load(directory/'images.npy',mmap_mode='r')
        features=np.lib.format.open_memmap(dest,mode='w+',dtype='float16',shape=(len(images),3,512,7,7))
        with torch.inference_mode():
            for i in range(0,len(images),32):
                x=torch.tensor(np.array(images[i:i+32]),device='cuda').permute(0,1,4,2,3).reshape(-1,3,224,224).float()/255
                y=model((x-mean)/std).reshape(-1,3,512,7,7)
                features[i:i+32]=y.cpu().numpy().astype('float16')
        features.flush();del features
        (directory/'features.complete').write_text('resnet18 IMAGENET1K_V1; RGB /255 ImageNet normalization; eval frozen; 7x7 spatial features')
        done.add(directory.name);print('FEATURES',directory.name,flush=True)
    if len(done)==55 and (ROOT/'data_protocol.json').exists():
        (ROOT/'features.complete').write_text(json.dumps({'episodes':len(done),'encoder':'resnet18 IMAGENET1K_V1 frozen','shape':[3,512,7,7]}))
        print('ALL_FEATURES_READY',flush=True);break
    time.sleep(10)
else: raise TimeoutError('Data/features preparation exceeded budget')
