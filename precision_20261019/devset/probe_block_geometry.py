"""Read-only probe: block geometry of the official v007 stage (no physics, no policy, no demonstration data).

Opens the frozen official stage file read-only (Usd.Stage.Open, never saved) and reports, for the two stage blocks v007
instantiates (Foundation01 for fixed bases, TowerL2_01 for movable blocks): untransformed mesh bounds, xformOp:scale,
the resulting box size in mm, and the collision schema attributes (approximation, contact/rest offsets).
The pose-only dev-set generator uses these sizes for its geometric support/collision checks.

usage: python probe_block_geometry.py --gpu N --out probe/block_geometry.json
"""
import argparse
import hashlib
import json
import pathlib
import sys

sys.dont_write_bytecode = True  # never write __pycache__ into the frozen v007 directory
V007_DIR = pathlib.Path('/root/autodl-tmp/tower_sim/v007')
sys.path.insert(0, str(V007_DIR))

ap = argparse.ArgumentParser()
ap.add_argument('--gpu', type=int, default=0)
ap.add_argument('--out', required=True)
args = ap.parse_args()

from boot import SimulationApp  # noqa: E402  (v007 launcher, unchanged)
app = SimulationApp({'headless': True, 'active_gpu': args.gpu, 'physics_gpu': args.gpu, 'multi_gpu': False})

import v007_env as V  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

assert hashlib.sha256(V.STAGE_FILE.read_bytes()).hexdigest() == V.STAGE_SHA256
stage = Usd.Stage.Open(str(V.STAGE_FILE))
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
out = {'stage': str(V.STAGE_FILE), 'stage_sha256': V.STAGE_SHA256,
       'stage_meters_per_unit': UsdGeom.GetStageMetersPerUnit(stage), 'blocks': {}}
for name, path in [('fixed_base', '/PNP_DUALD1200_STATION/ReplayTaskBlocks/Foundation01'),
                   ('movable', '/PNP_DUALD1200_STATION/ReplayTaskBlocks/TowerL2_01')]:
    prim = stage.GetPrimAtPath(path)
    assert prim.IsValid(), path
    rng = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
    lo, hi = list(rng.GetMin()), list(rng.GetMax())
    scale = list(prim.GetAttribute('xformOp:scale').Get()) if prim.GetAttribute('xformOp:scale') else [1, 1, 1]
    size_stage_units = [(hi[i] - lo[i]) * scale[i] for i in range(3)]
    mm_per_unit = UsdGeom.GetStageMetersPerUnit(stage) * 1000.0
    rec = {'path': path, 'untransformed_min': lo, 'untransformed_max': hi, 'xformOp_scale': scale,
           'size_mm': [s * mm_per_unit for s in size_stage_units],
           'center_offset_mm': [(hi[i] + lo[i]) / 2 * scale[i] * mm_per_unit for i in range(3)],
           'applied_schemas': [str(s) for s in prim.GetAppliedSchemas()], 'colliders': []}
    for p in Usd.PrimRange(prim):
        schemas = [str(s) for s in p.GetAppliedSchemas()]
        if p.HasAPI(UsdPhysics.CollisionAPI) or any('Collision' in s for s in schemas):
            attrs = {}
            for a in p.GetAttributes():
                n = a.GetName()
                if any(k in n for k in ('physics:approximation', 'physxCollision:', 'physics:collisionEnabled')) and a.Get() is not None:
                    attrs[n] = str(a.Get())
            if p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Gprim):
                r = cache.ComputeUntransformedBound(p).ComputeAlignedRange()
                attrs['untransformed_min'] = list(r.GetMin())
                attrs['untransformed_max'] = list(r.GetMax())
            rec['colliders'].append({'path': str(p.GetPath()), 'type': p.GetTypeName(), 'schemas': schemas, 'attrs': attrs})
    for a in ('physics:mass', 'physics:kinematicEnabled', 'physics:rigidBodyEnabled'):
        at = prim.GetAttribute(a)
        rec[a] = None if not at or at.Get() is None else (at.Get() if isinstance(at.Get(), (bool, int, float)) else str(at.Get()))
    out['blocks'][name] = rec
pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(args.out).write_text(json.dumps(out, indent=1))
print('PROBE', json.dumps({k: v['size_mm'] for k, v in out['blocks'].items()}), flush=True)
app.close()
