import hashlib, json, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
D = pathlib.Path(__file__).resolve().parent/'alignment/material_components_train000001_v2'
r = json.loads((D/'report.json').read_text()); assert r['status'] == 'complete'
for name,digest in r['files'].items(): assert hashlib.sha256((D/name).read_bytes()).hexdigest() == digest,name
variants = [('原材质 · AO关闭','original'),('仅颜色贴图 · 哑光','color_only_matte'),
            ('仅粗糙度贴图 · 灰色','gray_roughness_only'),('仅法线贴图 · 灰色哑光','gray_normal_only_matte'),
            ('无贴图 · 灰色哑光','gray_no_maps_matte')]
font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
sheet = Image.new('RGB',(2000,760),'#101827'); draw=ImageDraw.Draw(sheet)
for col,(title,key) in enumerate(variants):
    draw.text((col*400+12,12),title,font=font,fill='white')
    im=Image.open(D/key/'high.png')
    for row,(label,box) in enumerate([('源堆侧面',(285,35,440,170)),('目标底座侧面',(300,200,510,355))]):
        factor=min(380/(box[2]-box[0]),280/(box[3]-box[1]))
        crop=im.crop(box).resize((round((box[2]-box[0])*factor),round((box[3]-box[1])*factor)),Image.Resampling.LANCZOS)
        y=80+row*340;draw.text((col*400+12,y-32),label,font=font,fill='#99d4ff')
        sheet.paste(crop,(col*400+(400-crop.width)//2,y))
draw.text((15,725),'全部AO关闭 · 同一灯光/相机/几何/网格法线 · 每组使用独立完整材质网络 · 原图未调色 · 仅用于诊断',font=font,fill='#d4dfeb')
sheet.save(D/'comparison.png')
summary = Image.new('RGB',(1200,760),'#101827'); sd=ImageDraw.Draw(summary)
for col,(title,key) in enumerate([('原材质 · AO关闭','original'),('统一纯灰哑光','gray_no_maps_matte'),('原木纹/参数 · 重建材质网络','fresh_all_maps')]):
    sd.text((col*400+12,12),title,font=font,fill='white')
    im=Image.open(D/key/'high.png')
    for row,(label,box) in enumerate([('源堆侧面',(285,35,440,170)),('目标底座侧面',(300,200,510,355))]):
        factor=min(380/(box[2]-box[0]),280/(box[3]-box[1]))
        crop=im.crop(box).resize((round((box[2]-box[0])*factor),round((box[3]-box[1])*factor)),Image.Resampling.LANCZOS)
        y=80+row*340;sd.text((col*400+12,y-32),label,font=font,fill='#99d4ff')
        summary.paste(crop,(col*400+(400-crop.width)//2,y))
sd.text((15,725),'全部AO关闭 · 相机/灯光/几何/网格法线一致 · 仅诊断：尚未定位材质网络中的具体触发点',font=font,fill='#d4dfeb')
summary.save(D/'summary.png')
metrics={'verified_files':len(r['files']),'full_material_control':{}}
metrics['interpretation'] = 'Rebuilding the full material graph changes the side shading itself. Component variants do not isolate a single cause relative to the original pipeline. Candidate area: original material binding/graph translation/cache; not proven.'
for cam in ['low','high','left_wrist','back_wrist']:
    a=np.asarray(Image.open(D/'original'/f'{cam}.png'),dtype=float)
    b=np.asarray(Image.open(D/'fresh_all_maps'/f'{cam}.png'),dtype=float)
    metrics['full_material_control'][cam]={'mae':float(np.abs(a-b).mean())}
    if cam=='high':
        metrics['full_material_control'][cam].update(source_roi_mae=float(np.abs(a[35:170,285:440]-b[35:170,285:440]).mean()),
                                                   goal_roi_mae=float(np.abs(a[200:355,300:510]-b[200:355,300:510]).mean()))
(D/'analysis.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2))
