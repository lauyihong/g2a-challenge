"""Compare static ablations to an already-saved train000001 reference; no demonstration data access."""
import json,hashlib,pathlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path(__file__).resolve().parent
D=ROOT/'alignment/edges_train000001'
report=json.loads((D/'report.json').read_text())
for n,h in report['files'].items(): assert hashlib.sha256((D/n).read_bytes()).hexdigest()==h,n
refpath=ROOT.parent/'isaac_sim_v007_20261015/v007/results/light_select1/white_500_000001.jpg'
paired=Image.open(refpath).convert('RGB')
cams=['low','high','left_wrist','back_wrist']
refs={cam:paired.crop((0,i*480,640,(i+1)*480)) for i,cam in enumerate(cams)}
refdir=D/'reference_from_saved_train_panel';refdir.mkdir(exist_ok=True)
for cam,im in refs.items():im.save(refdir/f'{cam}.png')
variants=list(report['variants'])
data={'reference':str(refpath),'reference_sha256':hashlib.sha256(refpath.read_bytes()).hexdigest(),
 'reference_note':'Left half of historical paired JPEG, training episode000001; lossy JPEG; no image registration. Not user official screenshot.',
 'roi_high_source':[285,35,440,170],'roi_high_goal':[300,200,510,355],'variants':{}}
roi={'source':(285,35,440,170),'goal':(300,200,510,355)}
for name in variants:
    metrics={}
    for cam in cams:
        ref=np.array(refs[cam],dtype=float); a=np.array(Image.open(D/name/f'{cam}.png'),dtype=float)
        metrics[cam]={'mae_255':float(np.abs(ref-a).mean())}
        if cam=='high':
            for region,(x0,y0,x1,y1) in roi.items():
                metrics[cam][region+'_mae_255']=float(np.abs(ref[y0:y1,x0:x1]-a[y0:y1,x0:x1]).mean())
    data['variants'][name]=metrics
data['repeat_noise_mae']={cam:float(np.abs(np.array(Image.open(D/'baseline'/f'{cam}.png'),dtype=float)-np.array(Image.open(D/'ao_restored'/f'{cam}.png'),dtype=float)).mean()) for cam in cams}
data['ao_change_mae']={cam:float(np.abs(np.array(Image.open(D/'baseline'/f'{cam}.png'),dtype=float)-np.array(Image.open(D/'ao_off'/f'{cam}.png'),dtype=float)).mean()) for cam in cams}
(D/'analysis.json').write_text(json.dumps(data,indent=2))
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
columns=[('示范首帧（既有训练集记录）',None),('当前 v007：AO 开启','baseline'),('仅关闭 AO：诊断对齐版','ao_off'),('历史灯光 + PathTracing','pathtracing_historical_lighting')]
sheet=Image.new('RGB',(1600,760),'#101827');draw=ImageDraw.Draw(sheet)
for col,(title,key) in enumerate(columns):
    draw.text((col*400+12,12),title,font=small,fill='white')
    im=refs['high'] if key is None else Image.open(D/key/'high.png')
    for row,(label,box) in enumerate(roi.items()):
        crop=im.crop(box);crop.thumbnail((380,300))
        x=col*400+(400-crop.width)//2;y=80+row*340
        # Uniform enlargement per region, identical across columns.
        factor=min(380/box[2].__sub__(box[0]),280/box[3].__sub__(box[1]))
        crop=im.crop(box).resize((round((box[2]-box[0])*factor),round((box[3]-box[1])*factor)),Image.Resampling.LANCZOS)
        sheet.paste(crop,(col*400+(400-crop.width)//2,y))
        draw.text((col*400+12,y-32),'源堆：块间缝隙' if label=='source' else '目标底座：贴桌边缘',font=small,fill='#99d4ff')
draw.text((16,725),'同一冻结训练初态 · 无物理推进 · 参考来自已存档训练示范对照图 · 独立视觉诊断，不是策略成绩',font=small,fill='#d4dfeb')
sheet.save(D/'edge_comparison.jpg',quality=96)
for name in ['baseline','ao_off','pathtracing_historical_lighting']:
    canvas=Image.new('RGB',(1280,1040),'#101827');dd=ImageDraw.Draw(canvas)
    for i,cam in enumerate(cams):
        x=i%2*640;y=i//2*520;dd.text((x+12,y+7),cam,font=font,fill='white');canvas.paste(Image.open(D/name/f'{cam}.png'),(x,y+40))
    canvas.save(D/(name+'_four_views.jpg'),quality=95)
print(json.dumps({n:{'high':m['high'],'mean_mae':sum(x['mae_255'] for x in m.values())/4} for n,m in data['variants'].items()},indent=2))
