"""Lighting case for the Task5 replica (rax-t5-20261026; render-only, never touches physics). APPROXIMATION of the
official 'Lighting' robustness case (task-prompts.md: intensity 0.25-2.0x; colour temperature 3000-8500 K; light azimuth
variation up to 60 deg), which tower_lab does not implement:
  * every UsdLux light under the station's StationLighting and the renderer's non-official dome: intensity x f;
    colour temperature enabled and set to K kelvin;
  * the StationLighting prim rotated about the vertical axis through the frame-0 block centroid by az degrees.
apply() records the original values; restore() puts them back (one call per scene).
"""
import numpy as np

CASE_RANGES = dict(intensity=(0.25, 2.0), kelvin=(3000.0, 8500.0), azimuth_deg=(-60.0, 60.0))


def sample(rng):
    return dict(intensity=float(rng.uniform(*CASE_RANGES['intensity'])), kelvin=float(rng.uniform(*CASE_RANGES['kelvin'])),
                azimuth_deg=float(rng.uniform(*CASE_RANGES['azimuth_deg'])))


class Lighting:
    def __init__(self, renderer):
        from pxr import Usd, UsdLux
        self.R, self.stage = renderer, renderer.stage
        root = self.stage.GetPrimAtPath(f'{renderer.ep}/Station/StationModel/StationLighting')
        assert root.IsValid(), 'no StationLighting prim'
        self.root = root
        self.lights = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdLux.LightAPI) or 'Light' in p.GetTypeName()]
        dome = self.stage.GetPrimAtPath('/World/NonOfficialDomeLight')
        if dome.IsValid():
            self.lights.append(dome)
        self.saved = None

    def _attr(self, p, name):
        a = p.GetAttribute(name)
        return a if a and a.IsValid() else None

    def apply(self, case, center_mm):
        from pxr import Gf, UsdGeom
        assert self.saved is None, 'restore() first'
        self.saved = dict(lights=[], xform=None)
        for p in self.lights:
            rec = {}
            for n in ('inputs:intensity', 'intensity', 'inputs:enableColorTemperature', 'inputs:colorTemperature'):
                a = self._attr(p, n)
                rec[n] = a.Get() if a is not None else None
            self.saved['lights'].append((p, rec))
            for n in ('inputs:intensity', 'intensity'):
                if rec[n] is not None:
                    self._attr(p, n).Set(float(rec[n]) * case['intensity'])
            from pxr import Sdf
            p.CreateAttribute('inputs:enableColorTemperature', Sdf.ValueTypeNames.Bool).Set(True)
            p.CreateAttribute('inputs:colorTemperature', Sdf.ValueTypeNames.Float).Set(float(case['kelvin']))
        xf = UsdGeom.Xformable(self.root)
        ops = xf.GetOrderedXformOps()
        self.saved['xform'] = [(op, op.Get()) for op in ops]
        m = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.root))
        parent = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(self.root.GetParent()))
        a = np.radians(case['azimuth_deg'])
        Rz = np.eye(4)
        Rz[:2, :2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]  # USD row-vector convention
        c = np.eye(4); c[3, :3] = [center_mm[0], center_mm[1], 0.0]
        ci = np.eye(4); ci[3, :3] = [-center_mm[0], -center_mm[1], 0.0]
        world = m @ ci @ Rz @ c
        local = world @ np.linalg.inv(parent)
        if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
            ops[0].Set(Gf.Matrix4d(local.tolist()))
        else:
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(Gf.Matrix4d(local.tolist()))
        return dict(case, lights=[str(p.GetPath()) for p in self.lights])

    def restore(self):
        from pxr import UsdGeom
        if self.saved is None:
            return
        for p, rec in self.saved['lights']:
            for n, v in rec.items():
                a = self._attr(p, n)
                if a is not None and v is not None:
                    a.Set(v)
                elif a is not None and v is None and n.startswith('inputs:'):
                    p.RemoveProperty(n)
        xf = UsdGeom.Xformable(self.root)
        cur = xf.GetOrderedXformOps()
        if len(cur) == len(self.saved['xform']) and all(a.GetName() == b[0].GetName() for a, b in zip(cur, self.saved['xform'])):
            for op, v in self.saved['xform']:
                op.Set(v)
        else:
            xf.ClearXformOpOrder()
            for op, v in self.saved['xform']:
                xf.AddXformOp(op.GetOpType(), op.GetPrecision(), op.GetOpName().split(':', 2)[-1] if op.GetOpName().count(':') > 1 else '').Set(v)
        self.saved = None
