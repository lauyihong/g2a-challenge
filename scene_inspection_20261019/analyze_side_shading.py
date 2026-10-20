"""Verify rendered evidence and assemble a labeled diagnostic contact sheet."""
import hashlib, json, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
D = pathlib.Path(__file__).resolve().parent/'alignment/side_shading_train000001_v2'
r = json.loads((D/'report.json').read_text())
assert r['status'] == 'complete'
for name, digest in r['files'].items():
    assert hashlib.sha256((D/name).read_bytes()).hexdigest() == digest, name
variants = [
    ('原木纹 · AO关闭', 'original_ao_off'),
    ('纯灰哑光 · 原法线', 'gray_authored_normals'),
    ('纯灰哑光 · 几何面法线', 'gray_geometric_normals'),
    ('纯灰哑光 · 轴向法线', 'gray_axis_normals'),
]
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 20)
small = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
sheet = Image.new('RGB', (1600, 770), '#101827'); draw = ImageDraw.Draw(sheet)
rois = [('源堆与底座侧面', (285,35,440,170)), ('目标底座侧面', (300,200,510,355))]
for col,(title,key) in enumerate(variants):
    draw.text((col*400+12,12), title,font=font,fill='white')
    im = Image.open(D/key/'high.png').convert('RGB')
    for row,(label,box) in enumerate(rois):
        factor = min(380/(box[2]-box[0]),280/(box[3]-box[1]))
        crop = im.crop(box).resize((round((box[2]-box[0])*factor),round((box[3]-box[1])*factor)),Image.Resampling.LANCZOS)
        y = 80+row*340
        draw.text((col*400+12,y-32),label,font=small,fill='#99d4ff')
        sheet.paste(crop,(col*400+(400-crop.width)//2,y))
draw.text((16,726),'全部 AO关闭 · 灯光/相机/顶点/物理一致 · 轴向法线仅诊断，不是资产修复方案 · 原图未调色',font=small,fill='#d4dfeb')
sheet.save(D/'comparison.png')
metrics = {'verified_png_files':len(r['files']), 'comparisons':{}, 'mesh_max_authored_geometric_l2':{m['path']:m['max_authored_geometric_l2'] for m in r['mesh_diagnostics']}}
for left,right in [('original_ao_off','original_restored_ao_off'),('gray_authored_normals','gray_geometric_normals'),('gray_geometric_normals','gray_axis_normals')]:
    cams = {}
    for cam in ['low','high','left_wrist','back_wrist']:
        a = np.asarray(Image.open(D/left/(cam+'.png')),dtype=float)
        b = np.asarray(Image.open(D/right/(cam+'.png')),dtype=float)
        entry = {'whole_image_mae':float(np.abs(a-b).mean())}
        if cam == 'high':
            for label,(x0,y0,x1,y1) in rois:
                entry[label] = float(np.abs(a[y0:y1,x0:x1]-b[y0:y1,x0:x1]).mean())
        cams[cam] = entry
    metrics['comparisons'][left+'__'+right] = cams
(D/'analysis.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(metrics,indent=2,ensure_ascii=True))
