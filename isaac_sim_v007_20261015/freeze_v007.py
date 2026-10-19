"""Write configs/v007_frozen.json for the final v007 pipeline (run on the server from the v007 directory)."""
import datetime
import hashlib
import json

files = ['v007_env.py', 'replay_v007.py', 'boot.py', 'official_config_v007.json', 'scenes/MANIFEST.json']
old = json.load(open('configs/v007_frozen.json'))
cfg = {
    'version': 'v007',
    'frozen_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'supersedes': {'configs/v007_frozen.json@20:45Z': 'c82f56591cb313140139e453bee5e58820ebaf25eddb54e070b7a5c1220592c4', 'configs/v007_frozen.json@21:50Z': 'd290e1c49e705b293c861e2fd932758a84a072eb73e8b8fc146ac7ab4943fd12'},
    'isaacsim': '5.1.0.0 (+ torch 2.7.0+cu128 for Blackwell; system libglu1-mesa, libxt6; libnvidia-ngx.so.580.82.09 from the official driver package)',
    'stage': old['stage'], 'stage_sha256': old['stage_sha256'],
    'num_envs': 4, 'physics_device': 'cuda:0', 'scene_defaults': 'isaacsim', 'delay_mode': 'zoh_step_start',
    'physics_fabric_path': False,
    'capture': 'playSimulations off; DLAA history reset (1 FXAA frame) then 64 app updates (converged, capture_probe5); '
               'RaytracedLighting + DLAA (NGX working); first capture primes 64 frames',
    'non_official_ambient_light': {'dome_intensity': 500.0, 'color': [1, 1, 1], 'chosen_by': 'light_select.py, train first frames, mean SSIM 0.957 (results/light_select1)'},
    'selection': 'delay_mode by the pre-registered rule on train 000001/02/03/08 with the final pipeline '
                 '(results/delaysel3_*): start 0.000081, end 0.000665, none 0.001281 rad',
    'fixes': ['gripper physics material re-bound after referencing',
              'block rigid body = unit-scale parent + scaled stage block child (physics bit-identical)',
              'physics written back to USD (official updateToUsd) instead of the Isaac Sim Fabric path',
              'kinematic base poses authored on USD at reset',
              'capture via app updates (Replicator 1.12 step never schedules a frame without sim-time advance)'],
    'code_sha256': {f: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files},
}
open('configs/v007_frozen.json', 'w').write(json.dumps(cfg, indent=1))
print(hashlib.sha256(open('configs/v007_frozen.json', 'rb').read()).hexdigest())
