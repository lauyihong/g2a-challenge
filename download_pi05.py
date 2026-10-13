"""Download the official public pi05 base params; no uploads or credentials."""
import base64, concurrent.futures, hashlib, json, os, urllib.parse
from pathlib import Path
import requests

root=Path('/nvme4/tower-challenge-training/comparison/pi05_base')
root.mkdir(exist_ok=True)
prefix='checkpoints/pi05_base/params/'
items=[];token=None
while True:
    params={'prefix':prefix,'maxResults':1000}
    if token:params['pageToken']=token
    r=requests.get('https://storage.googleapis.com/storage/v1/b/openpi-assets/o',params=params,timeout=60)
    r.raise_for_status();j=r.json();items+=j.get('items',[]);token=j.get('nextPageToken')
    if not token:break
items=[x for x in items if not x['name'].endswith('/')]
assert items,'No published params found'
total=sum(int(x['size']) for x in items)
assert total<45*1024**3,'Unexpected checkpoint size; investigate before downloading'
(root/'source_manifest.json').write_text(json.dumps(items,indent=2))
print('OFFICIAL_PI05_FILES',len(items),'BYTES',total,flush=True)

def fetch(item):
    rel=item['name'].removeprefix('checkpoints/pi05_base/')
    dest=root/rel;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size==int(item['size']):return
    url='https://storage.googleapis.com/openpi-assets/'+urllib.parse.quote(item['name'],safe='/')
    for attempt in range(3):
        try:
            with requests.get(url,stream=True,timeout=(30,120)) as response:
                response.raise_for_status(); md5=hashlib.md5()
                with dest.with_suffix(dest.suffix+'.part').open('wb') as f:
                    for chunk in response.iter_content(4*1024*1024):f.write(chunk);md5.update(chunk)
            partial=dest.with_suffix(dest.suffix+'.part')
            assert partial.stat().st_size==int(item['size'])
            if item.get('md5Hash'):assert base64.b64encode(md5.digest()).decode()==item['md5Hash']
            partial.replace(dest);return
        except Exception:
            if attempt==2:raise
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    for i,_ in enumerate(pool.map(fetch,items)):
        if i%20==0:print('PI05_FILES_DONE',i+1,flush=True)
(root/'complete.json').write_text(json.dumps({'files':len(items),'bytes':total,'source':'gs://openpi-assets/checkpoints/pi05_base/params'}))
print('PI05_BASE_DOWNLOAD_COMPLETE',flush=True)
