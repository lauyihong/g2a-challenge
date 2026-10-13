import json, os, subprocess
from pathlib import Path

root=Path('/nvme4/tower-challenge-training/comparison')
root.mkdir(exist_ok=True)
env=os.environ.copy()
env.update(HTTPS_PROXY='http://127.0.0.1:7890',HTTP_PROXY='http://127.0.0.1:7890',GIT_LFS_SKIP_SMUDGE='1',
           HF_HUB_DISABLE_TELEMETRY='1',WANDB_MODE='disabled',DO_NOT_TRACK='1')
sources={'diffusion_policy':'https://github.com/real-stanford/diffusion_policy.git',
         'act':'https://github.com/tonyzhaozh/act.git',
         'openpi':'https://github.com/Physical-Intelligence/openpi.git'}
pinned={'diffusion_policy':'5ba07ac6661db573af695b419a7947ecb704690f',
        'act':'742c753c0d4a5d87076c8f69e5628c79a8cc5488',
        'openpi':'215abfb217dbac7d5f1273282331b9b1866c0479'}
manifest={}
for name,url in sources.items():
    dest=root/'vendor'/name
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        subprocess.run(['git','init',str(dest)],env=env,check=True)
        subprocess.run(['git','-C',str(dest),'remote','add','origin',url],env=env,check=True)
        subprocess.run(['git','-C',str(dest),'fetch','--depth','1','origin',pinned[name]],env=env,check=True,timeout=180)
        subprocess.run(['git','-C',str(dest),'checkout','--detach','FETCH_HEAD'],env=env,check=True)
    sha=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
    assert sha==pinned[name],f'{name}: existing checkout differs from experiment pin; preserve it and use a separate experiment root'
    manifest[name]={'url':url,'commit':sha}
    print(name,sha,flush=True)
(root/'sources.json').write_text(json.dumps(manifest,indent=2))
