"""Four frozen scenes rendered with the user-approved independent material preview."""
import pathlib
base = pathlib.Path(__file__).with_name('capture_initial.py')
source = base.read_text()
changes = {
    "'scene_inspection_20261019/results_000046'": "'scene_inspection_20261019/results_000046_rebuilt_v1'",
    'ims = env.images()': "import carb\nfrom rebuild_preview_materials import rebuild\ncarb.settings.get_settings().set('/rtx/ambientOcclusion/enabled',False)\nmaterial_report = rebuild(env)\nims = env.images(updates=64)",
    "report = dict(status=": "report = dict(visual_profile='rebuilt_wood_ao_off_preview_v1', evaluation_approved=False, material_rebuild=material_report, render_override={'/rtx/ambientOcclusion/enabled':False}, status=",
    '| initial state t = 0 s': '| REBUILT MATERIAL + AO OFF | t = 0 s',
}
for old,new in changes.items():
    assert source.count(old) == 1, old
    source = source.replace(old,new)
exec(compile(source,str(base),'exec'))
