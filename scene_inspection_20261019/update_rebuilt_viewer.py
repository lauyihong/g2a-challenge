"""Add the independent rebuilt profile and a sixteen-view comparison to the existing viewer."""
from pathlib import Path
p=Path(__file__).with_name('viewer.html')
s=p.read_text(encoding='utf-8')
old='<select id="profile"><option value="results_000046_ao_off">暗边对齐预览 · 仅关闭 AO</option>'
new='<select id="profile"><option value="results_000046_rebuilt_v1">重建材质预览 · AO关闭</option><option value="results_000046_ao_off">原材质预览 · 仅关闭 AO</option>'
assert s.count(old)==1;s=s.replace(old,new)
old="document.querySelector('#profile-note').textContent=root==='results_000046'?'当前显示原有冻结评测渲染基线。':'当前显示 ao_off_diagnostic_v1：只关闭 AO，灯光、材质、相机与场景不变。独立视觉诊断预览，未替换冻结评测环境，也不表示已完全复现官方渲染。';"
new="document.querySelector('#profile-note').textContent=({'results_000046':'当前显示原有冻结评测渲染基线。','results_000046_ao_off':'当前显示原材质、仅关闭 AO 的独立诊断预览。','results_000046_rebuilt_v1':'当前显示 rebuilt_wood_ao_off_preview_v1：原木纹与参数重建材质网络，AO关闭。灯光、相机、场景、几何与物理保持原样；仅视觉预览，冻结评测环境未改。'})[root];"
assert s.count(old)==1;s=s.replace(old,new)
marker='<section class="panel" id="side-shading"'
section='''<section class="panel" id="rebuilt-comparison" style="margin-top:22px"><h2>重建材质 · 四场景 × 四路相机</h2><p>每行一个场景，每列一路相机。依次为标称、整体平移/偏航、逐层错位、Combined姿态部分。全部使用同一重建材质与AO关闭设置；点击查看全分辨率。</p><a href="results_000046_rebuilt_v1/four_scenes_four_cameras.jpg" target="_blank"><img src="results_000046_rebuilt_v1/four_scenes_four_cameras.jpg" alt="标称与三个扰动的十六视图对照"></a><p><a href="results_000046_rebuilt_v1/nominal_four_views.jpg" target="_blank">标称四视图</a> · <a href="results_000046_rebuilt_v1/shifted_four_views.jpg" target="_blank">Shifted四视图</a> · <a href="results_000046_rebuilt_v1/irregular_four_views.jpg" target="_blank">Irregular四视图</a> · <a href="results_000046_rebuilt_v1/combined_four_views.jpg" target="_blank">Combined四视图</a></p><p class="note">独立静态初态预览，无策略运行、无物理推进。Combined仅含已冻结的姿态扰动，不含质量、摩擦或光照变化。</p></section>
'''
assert s.count(marker)==1;s=s.replace(marker,section+marker)
s=s.replace('未替换上方四场景或冻结评测管线。','上方四场景已按用户授权提供同方法的独立预览，冻结评测管线未改。')
p.write_text(s,encoding='utf-8')
print('viewer_updated')
