"""Read-only inventory of the frozen sim and one train scene; no Isaac startup."""
import pathlib,json,hashlib,importlib.util,socket
ROOT=pathlib.Path('/root/autodl-tmp/tower_sim')
spec=importlib.util.spec_from_file_location('frozen_dev_checker',ROOT/'precision_20261019/devset/run_dev_v007.py')
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
v=d.check_v007();scene=ROOT/'v007/scenes/000001.json';s=json.loads(scene.read_text())
assert s['split']=='train'
with socket.socket() as sock:sock.bind(('127.0.0.1',19419))
manifest=json.loads((ROOT/'v007/scenes/MANIFEST.json').read_text())
print(json.dumps({'v007_sha256':v,'scene_sha256':hashlib.sha256(scene.read_bytes()).hexdigest(),
    'manifest_sha256':hashlib.sha256((ROOT/'v007/scenes/MANIFEST.json').read_bytes()).hexdigest(),
    'manifest_keys':list(manifest),'scene_split':s['split'],'loopback_port_19419_available':True}),flush=True)
