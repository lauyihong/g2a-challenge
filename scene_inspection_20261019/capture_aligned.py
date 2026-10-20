"""Reuse the frozen-scene capture harness with one explicitly versioned visual diagnostic override."""
import pathlib,hashlib
base=pathlib.Path(__file__).with_name('capture_initial.py')
source=base.read_text()
changes={
    "'scene_inspection_20261019/results_000046'":"'scene_inspection_20261019/results_000046_ao_off'",
    'env.reset(scenes)':"import carb\ncarb.settings.get_settings().set('/rtx/ambientOcclusion/enabled',False)\nenv.reset(scenes)",
    "report = dict(status=":"report = dict(visual_profile='ao_off_diagnostic_v1', evaluation_approved=False, render_override={'/rtx/ambientOcclusion/enabled':False}, status=",
    '| initial state t = 0 s':'| AO OFF diagnostic | t = 0 s',
}
for old,new in changes.items():
    assert source.count(old)==1,old
    source=source.replace(old,new)
exec(compile(source,str(base),'exec'))
