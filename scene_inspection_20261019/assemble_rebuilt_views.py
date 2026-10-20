"""Verify capture evidence and create camera/scene comparison sheets, without color changes."""
import hashlib,json,pathlib
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path(__file__).resolve().parent
D=ROOT/'results_000046_rebuilt_v1'
r=json.loads((D/'capture_report.json').read_text())
assert r['status']=='complete' and r['capture_preserved_physics_state']
assert r['physics_steps']==0 and not r['policy_called'] and not r['evaluation_approved']
for name,h in r['files'].items(): assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h,name
scenes=[('nominal','标称 Nominal'),('shifted','整体 Shifted'),('irregular','逐层 Irregular'),('combined','Combined 姿态')]
cams=[('low','左后静态相机'),('high','右前静态相机'),('left_wrist','左腕相机'),('back_wrist','后腕相机')]
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',25)
small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',20)
matrix=Image.new('RGB',(2800,2110),'#101827'); draw=ImageDraw.Draw(matrix)
draw.text((20,14),'000046 · 重建木块材质 + AO关闭 · 四场景 × 四相机',font=font,fill='white')
for col,(_,label) in enumerate(cams):draw.text((210+col*646,57),label,font=font,fill='#9bd6ff')
for row,(case,label) in enumerate(scenes):
    y=100+row*490
    draw.text((18,y+195),label,font=small,fill='white')
    sheet=Image.new('RGB',(1280,1120),'#101827'); sd=ImageDraw.Draw(sheet)
    sd.text((14,9),f'000046 · {label} · 重建材质 / AO关闭',font=font,fill='white')
    for col,(cam,clabel) in enumerate(cams):
        im=Image.open(D/case/f'{cam}_display.png').convert('RGB'); assert im.size==(640,480)
        matrix.paste(im,(210+col*646,y))
        x=col%2*640; yy=70+col//2*530
        sd.text((x+10,yy-27),clabel,font=small,fill='#9bd6ff'); sheet.paste(im,(x,yy))
    sheet.save(D/f'{case}_four_views.jpg',quality=96)
draw.text((20,2070),'独立视觉预览 · 静态初态 t=0 · 灯光/相机/布局/物理不变 · 静态相机仅显示转正 · 冻结评测环境未改',font=small,fill='#d4dfeb')
matrix.save(D/'four_scenes_four_cameras.jpg',quality=96)
derived=[D/'four_scenes_four_cameras.jpg']+[D/f'{c}_four_views.jpg' for c,_ in scenes]
manifest={'capture_report_sha256':hashlib.sha256((D/'capture_report.json').read_bytes()).hexdigest(),
          'verified_capture_files':len(r['files']),'derived_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in derived}}
(D/'display_manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
