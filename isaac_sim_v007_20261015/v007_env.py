"""TOWER Task3-2 replica v007: the organisers' simulator configuration, copied, not fitted.

Source of every number: official_config_v007.json (built by extract_official_config.py from the
sim.attrs of the 55 public demo HDF5 files). Runs on Isaac Sim 5.1.0 (the version recorded in all 55).

- Stage: assets/station/aliyun-rtx-training.usdz, byte-identical to the official runtime_stage_sha256,
  referenced unchanged at /World/envs/env_i/Station; stage kept in millimetres (metersPerUnit 0.001).
- N environments in one GPU PhysX scene (official envs_per_gpu = 4).
- Joint drives: the official runtime readback (kp, kd, armature, friction triple, max force, max velocity)
  written through the physics tensor API in stage units, then read back and compared.
- Commands: 30 Hz zero-order hold, per-joint pure delay (official command_delays_seconds), 120 Hz physics.
- Rendering: official RTX settings (RaytracedLighting, DLAA, 4 subframes, 16 samples).

Inferences (not stated by the organisers) are listed in UNKNOWNS and written to every run report.
"""
import json
import os
import pathlib

import numpy as np

W = pathlib.Path('/root/autodl-tmp/tower_sim')
V = W / 'v007'
STAGE_FILE = W / 'assets/station/aliyun-rtx-training.usdz'
STAGE_SHA256 = '5c96b41013576173d4dfc84b2e0b12b588f248224f7d5ccf09792d34f7237c4a'
ROBOT = {'left': 'StationModel/InstalledRobots/StandA_Robot/NeroRobotWithWristCamera',
         'back': 'StationModel/InstalledRobots/StandB_Robot/NeroRobotWithWristCamera'}
ARMS = ('left', 'back')
WRIST = 'gripper_base/WristCameraMount/camera_stand_link/d435_camera_link/camera_link/camera_color_frame/camera_color_optical_frame/wrist_camera'
# official camera name -> (stage path relative to Station or None for created wrist cameras, dataset name, rotate_180 for dataset view)
CAMERAS = {'low': ('CameraAlignment/low_camera', 'left_back_camera', True),
           'high': ('CameraAlignment/high_camera', 'right_front_camera', True),
           'left_wrist': (None, 'left_wrist_camera', False),
           'back_wrist': (None, 'back_wrist_camera', False)}
MM = 1000.0
NON_OFFICIAL_DOME = (500.0, (1.0, 1.0, 1.0))  # light_select.py on train 000001/02/03/08/09/11/12/18: mean SSIM 0.957

UNKNOWNS = {
    'env_layout': 'Environments co-located at the origin with inter-environment collision filtering, and other '
                  'environments hidden while one environment renders. Inferred: robots/lights carry resetXformStack, '
                  'so per-environment offsets cannot move them; official config has visibility_passes=1 and 1M '
                  'aggregate-pair capacities.',
    'physics_scene': 'The stage authors no PhysicsScene. Solver, gravity, GPU dynamics, CCD and stabilisation are '
                     'Isaac Sim 5.1 SimulationContext defaults (device cuda) plus the two official GPU pair capacities.',
    'delay_sampling': 'Pure delay applied in continuous time to the 30 Hz zero-order-hold command and sampled at the '
                      'start (default) or end of each 120 Hz physics step; chosen on training demos only.',
    'blocks': 'Blocks are created at runtime from stage blocks of the same geometry (unit-scale rigid-body parent, scaled stage block as child): Foundation01 '
              '(kinematic) for fixed bases, TowerL2_01 (dynamic) for movable blocks. The stage ReplayTaskBlocks '
              'collection itself is deactivated.',
    'initial_state': 'Joints start at observations/qpos[0] with drive targets at leader/qpos[0]; blocks at '
                     'sim/block_poses[0] (both after the official reset settle).',
    'ambient_light': 'NON-OFFICIAL: the official runtime adds a dome light whose intensity is not recorded; v007 uses an untextured white dome of 500, chosen among common defaults on training first frames only.',
    'gripper_dofs': 'Width w (m) commands gripper_joint1=+w/2, gripper_joint2=-w/2 and the passive gripper dof=w '
                    '(stage mm); observed width = joint1 - joint2.',
}


def load_config():
    return json.loads((V / 'official_config_v007.json').read_text())


def app_settings(cfg):
    """SimulationApp kwargs and carb settings that reproduce the official renderer."""
    r = cfg['official']['rendering']
    settings = dict(r['settings'])
    # Scene delegate is chosen at renderer start-up, so it goes on the command line. V007_FABRIC_SD=0 renders from USD
    # directly (diagnostic: the Fabric delegate stopped following physics write-back after the first capture).
    fabric_sd = os.environ.get('V007_FABRIC_SD', '1') != '0'
    settings['/app/useFabricSceneDelegate'] = fabric_sd
    if os.environ.get('V007_AA_OP'):  # diagnostic override of the official anti-aliasing (4 = DLAA)
        settings['/rtx/post/aa/op'] = int(os.environ['V007_AA_OP'])
    return ({'headless': True, 'renderer': settings['/rtx/rendermode'], 'anti_aliasing': settings['/rtx/post/aa/op'],
             'width': r['camera_resolution'][0], 'height': r['camera_resolution'][1],
             'extra_args': [f'--/app/useFabricSceneDelegate={str(fabric_sd).lower()}']},
            settings)


class V007:
    def __init__(self, app, num_envs=4, delay_mode='zoh_step_start', device='cuda:0', render=True, scene_defaults='isaacsim'):
        import carb
        import omni.usd
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
        self.app, self.n, self.delay_mode, self.render_enabled = app, num_envs, delay_mode, render
        self.cfg = load_config()
        off = self.cfg['official']
        self.hz = off['physics_hz']
        self.action_hz = off['action_hz']
        assert self.hz == 120 and self.action_hz == 30
        self.substeps = self.hz // self.action_hz
        settings = carb.settings.get_settings()
        for k, v in app_settings(self.cfg)[1].items():
            settings.set(k, v)
        for k, v in off['physics_output']['active_settings'].items():
            settings.set(k, v)

        ctx = omni.usd.get_context()
        ctx.new_stage()
        self.stage = s = ctx.get_stage()
        UsdGeom.SetStageMetersPerUnit(s, 0.001)
        UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(s, '/World')
        UsdGeom.Xform.Define(s, '/World/envs')
        self.env_paths = [f'/World/envs/env_{i}' for i in range(num_envs)]
        foundation = '/PNP_DUALD1200_STATION/ReplayTaskBlocks/Foundation01'
        movable = '/PNP_DUALD1200_STATION/ReplayTaskBlocks/TowerL2_01'
        fixed = off['block']['block_fixed_on_table']
        self.fixed = np.asarray(fixed, bool)
        srcs = Usd.Stage.Open(str(STAGE_FILE))
        for ep in self.env_paths:
            UsdGeom.Xform.Define(s, ep)
            st = s.DefinePrim(ep + '/Station', 'Xform')
            st.GetReferences().AddReference(str(STAGE_FILE))
            s.GetPrimAtPath(ep + '/Station/ReplayTaskBlocks').SetActive(False)
            UsdGeom.Scope.Define(s, ep + '/Blocks')
            for k, is_fixed in enumerate(fixed):
                # Stage blocks carry scale 1000 on the rigid-body prim itself (mesh in metres). Physics writes back
                # unscaled body poses, which shrinks the rendered mesh 1000x. So the rigid body is a unit-scale parent
                # (mass/kinematic copied from the stage block) and the stage block is a scaled child without its own
                # body; collision shape, material and mass are unchanged.
                src = srcs.GetPrimAtPath(foundation if is_fixed else movable)
                p = s.DefinePrim(f'{ep}/Blocks/block{k}', 'Xform')
                x = UsdGeom.Xformable(p)
                x.AddTranslateOp().Set(Gf.Vec3d(0, 0, 1000 + 100 * k))
                x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1, 0, 0, 0))
                UsdPhysics.RigidBodyAPI.Apply(p)
                UsdPhysics.MassAPI.Apply(p)
                for name in ('physics:kinematicEnabled', 'physics:rigidBodyEnabled', 'physics:mass', 'physics:centerOfMass'):
                    a = src.GetAttribute(name)
                    p.GetAttribute(name).Set(a.Get())
                c = s.DefinePrim(f'{ep}/Blocks/block{k}/Model', 'Xform')
                c.GetReferences().AddReference(str(STAGE_FILE), foundation if is_fixed else movable)
                cx = UsdGeom.Xformable(c)
                cx.ClearXformOpOrder()
                cx.AddScaleOp().Set(Gf.Vec3f(*src.GetAttribute('xformOp:scale').Get()))
                c.RemoveAPI(UsdPhysics.RigidBodyAPI)
                c.RemoveAPI(UsdPhysics.MassAPI)
            UsdGeom.Scope.Define(s, ep + '/Cameras')
            for arm in ARMS:
                self._make_wrist_camera(ep, arm)
        self._restore_gripper_material()
        # NON-OFFICIAL ambient light, chosen on training first frames among common defaults (results/light_select1)
        self.set_dome(*NON_OFFICIAL_DOME)

        from isaacsim.core.api import SimulationContext
        self.sim = SimulationContext(physics_dt=1 / self.hz, rendering_dt=1 / self.action_hz,
                                     stage_units_in_meters=0.001, backend='torch', device=device)
        pc = self.sim.get_physics_context()
        pc.set_gpu_total_aggregate_pairs_capacity(off['config']['gpu_total_aggregate_pairs_capacity'])
        pc.set_gpu_found_lost_aggregate_pairs_capacity(off['config']['gpu_found_lost_aggregate_pairs_capacity'])
        self.physics_scene_path = pc.prim_path
        self.scene_defaults = scene_defaults
        if scene_defaults == 'physx_scaled':
            # SimulationContext writes the metre values 0.025 / 0.04 / 0.2 regardless of stage units; PhysX's own
            # defaults scale them with metersPerUnit. Candidate interpretation, chosen on training demos only.
            from pxr import PhysxSchema
            ps = PhysxSchema.PhysxSceneAPI(self.stage.GetPrimAtPath(pc.prim_path))
            ps.GetFrictionCorrelationDistanceAttr().Set(0.025 * MM)
            ps.GetFrictionOffsetThresholdAttr().Set(0.04 * MM)
            ps.GetBounceThresholdAttr().Set(0.2 * MM)
        elif scene_defaults != 'isaacsim':
            raise ValueError(scene_defaults)
        if num_envs > 1:
            from isaacsim.core.cloner import GridCloner
            GridCloner(spacing=0).filter_collisions(self.physics_scene_path, '/World/collisions', self.env_paths, global_paths=[])
        for k, v in off['physics_output']['active_settings'].items():
            settings.set(k, v)
        # Isaac Sim turns on the PhysX->Fabric path for GPU devices, which bypasses the USD write-back the official
        # physics_output records (updateToUsd=True). Without it USD (and the renderer) keep the load-time poses.
        settings.set('/physics/fabricEnabled', False)
        self.sim.initialize_physics()
        self.sim.play()
        from isaacsim.core.simulation_manager import SimulationManager
        self.view = SimulationManager.get_physics_sim_view()
        import torch
        self.torch = torch
        # With the official /physics/suppressReadback=False the tensor API exchanges data through host memory
        # (it rejects CUDA tensors); the dynamics still run on the GPU (enableGPUDynamics, GPU broadphase).
        self.dev = 'cpu'
        self.arts = {}
        for arm in ARMS:
            v = self.view.create_articulation_view(f'/World/envs/env_*/Station/{ROBOT[arm]}/root_joint')
            assert v.count == num_envs, (arm, v.count)
            order = [self.env_paths.index(p.split('/Station/')[0]) for p in v.prim_paths]
            assert order == list(range(num_envs)), v.prim_paths
            self.arts[arm] = v
        self.dof_names = list(self.arts['left'].shared_metatype.dof_names)
        assert self.dof_names == list(self.arts['back'].shared_metatype.dof_names)
        self.blocks_view = self.view.create_rigid_body_view('/World/envs/env_*/Blocks/block*')
        assert self.blocks_view.count == num_envs * len(fixed)
        bp = list(self.blocks_view.prim_paths)
        self.block_index = np.array([[bp.index(f'{ep}/Blocks/block{k}') for k in range(len(fixed))] for ep in self.env_paths])
        self.readback_report = self._apply_official_drives()
        self.scene_report = self._physics_scene_report()
        self.ann = {}
        self.t = np.zeros(num_envs)
        self.extra_views = {}  # display-only cameras (videos); name -> resolution
        self.capture_updates = 64  # app frames per capture after the DLAA history reset (capture_probe5_dlaa_reset)
        self.reset_aa_history = os.environ.get('V007_RESET_AA', '1') != '0'

    def set_dome(self, intensity, color=(1.0, 1.0, 1.0)):
        """NON-OFFICIAL: the official runtime adds a dome light (its settings carry domeLight/sampleCount) whose
        intensity is not recorded. v007 adds one untextured dome; the value is picked from common defaults on
        training first frames only (light_select.py). intensity 0 removes it."""
        from pxr import Gf, UsdLux
        path = '/World/NonOfficialDomeLight'
        if intensity <= 0:
            if self.stage.GetPrimAtPath(path):
                self.stage.RemovePrim(path)
            return
        dome = UsdLux.DomeLight.Define(self.stage, path)
        dome.CreateIntensityAttr().Set(float(intensity))
        dome.CreateColorAttr().Set(Gf.Vec3f(*color))

    # ---------- construction helpers ----------
    def _restore_gripper_material(self):
        """The stage binds the fingers to /__DualReplayGripperPhysicsMaterial, a root prim outside the default prim.
        A reference drops that out-of-scope target, so copy the material verbatim and bind it as authored."""
        from pxr import Sdf, Usd, UsdShade
        src_stage = Usd.Stage.Open(str(STAGE_FILE))
        src = src_stage.GetPrimAtPath('/__DualReplayGripperPhysicsMaterial')
        assert src.IsValid()
        mat = UsdShade.Material.Define(self.stage, '/World/PhysicsMaterials/DualReplayGripperPhysicsMaterial')
        for schema in src.GetAppliedSchemas():
            mat.GetPrim().AddAppliedSchema(schema)
        self.gripper_material = {}
        for a in src.GetAttributes():
            if a.HasAuthoredValue():
                mat.GetPrim().CreateAttribute(a.GetName(), a.GetTypeName()).Set(a.Get())
                self.gripper_material[a.GetName()] = a.Get()
        n = 0
        for p in src_stage.Traverse():
            rel = p.GetRelationship('material:binding:physics')
            if rel and [str(t) for t in rel.GetTargets()] == ['/__DualReplayGripperPhysicsMaterial']:
                strength = rel.GetMetadata('bindMaterialAs')
                rel_path = str(p.GetPath()).replace('/PNP_DUALD1200_STATION/', '')
                for ep in self.env_paths:
                    UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath(f'{ep}/Station/{rel_path}')).Bind(
                        mat, bindingStrength=strength, materialPurpose='physics')
                    n += 1
        assert n == 4 * self.n, n

    def _make_wrist_camera(self, ep, arm):
        from pxr import Gf, UsdGeom
        s = self.stage
        src_path = f'{ep}/Station/{ROBOT[arm]}/{WRIST}'
        cam = UsdGeom.Camera.Define(s, f'{ep}/Cameras/{arm}_wrist')
        src = s.GetPrimAtPath(src_path)
        for attr in src.GetAttributes():
            if attr.GetName().startswith(('xform', 'visibility')):
                continue
            if attr.HasAuthoredValue():
                cam.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
        for schema in src.GetAppliedSchemas():
            cam.GetPrim().AddAppliedSchema(schema)
        near = self.cfg['official']['rendering']['wrist_near_clip_mm']
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(near, 3000.0))
        cam.AddTransformOp()

    def _dof_tensor(self, arm, key):
        """Official readback for one arm reordered to this view's dof order, tiled to all envs."""
        rb = self.cfg['official']['readback'][arm]
        idx = [rb['dof_names'].index(n) for n in self.dof_names]
        a = np.asarray(rb[key], np.float32)[idx]
        return self.torch.tensor(np.repeat(a[None], self.n, 0), device=self.dev)

    def _apply_official_drives(self):
        t = self.torch
        all_idx = t.arange(self.n, dtype=t.int32, device=self.dev)
        setters = [('kp', 'set_dof_stiffnesses', 'get_dof_stiffnesses'), ('kd', 'set_dof_dampings', 'get_dof_dampings'),
                   ('armatures', 'set_dof_armatures', 'get_dof_armatures'),
                   ('friction', 'set_dof_friction_properties', 'get_dof_friction_properties'),
                   ('max_efforts', 'set_dof_max_forces', 'get_dof_max_forces'),
                   ('max_velocities', 'set_dof_max_velocities', 'get_dof_max_velocities')]
        report = {}
        for arm, v in self.arts.items():
            before = {key: getattr(v, g)().cpu().numpy()[0].tolist() for key, _, g in setters}
            for key, setter, _ in setters:  # dof properties live on the CPU side of the tensor API (as in Isaac Lab)
                getattr(v, setter)(self._dof_tensor(arm, key).cpu(), all_idx.cpu())
            after = {key: getattr(v, g)().cpu().numpy() for key, _, g in setters}
            rel = {}
            for key, _, _ in setters:
                want = self._dof_tensor(arm, key).cpu().numpy()
                got = after[key]
                rel[key] = float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-9)))
            report[arm] = {'dof_names': self.dof_names, 'authored_before_override_env0': before,
                           'max_relative_error_vs_official': rel,
                           'all_envs_equal': {k: bool(np.all(after[k] == after[k][0:1])) for k in after}}
        return report

    def _physics_scene_report(self):
        p = self.stage.GetPrimAtPath(self.physics_scene_path)
        import carb
        st = carb.settings.get_settings()
        return {'path': self.physics_scene_path,
                'attributes': {a.GetName(): str(a.Get()) for a in p.GetAttributes() if a.Get() is not None},
                'carb': {k: st.get(k) for k in ['/physics/suppressReadback', '/physics/updateToUsd', '/physics/updateVelocitiesToUsd',
                                                '/rtx/rendermode', '/rtx/post/aa/op', '/rtx/post/dlss/execMode',
                                                '/app/useFabricSceneDelegate']}}

    # ---------- state conversion ----------
    def _targets(self, q16):
        """q16: [n,16] SI command (7 joints rad + width m per arm) -> dict arm -> [n, dofs] stage-unit targets."""
        out = {}
        for ai, arm in enumerate(ARMS):
            v = np.zeros((self.n, len(self.dof_names)), np.float32)
            for j in range(7):
                v[:, self.dof_names.index(f'joint{j + 1}')] = q16[:, ai * 8 + j]
            w = q16[:, ai * 8 + 7] * MM
            v[:, self.dof_names.index('gripper_joint1')] = w / 2
            v[:, self.dof_names.index('gripper_joint2')] = -w / 2
            v[:, self.dof_names.index('gripper')] = w
            out[arm] = v
        return out

    def qpos(self):
        q = np.zeros((self.n, 16))
        for ai, arm in enumerate(ARMS):
            p = self.arts[arm].get_dof_positions().cpu().numpy()
            for j in range(7):
                q[:, ai * 8 + j] = p[:, self.dof_names.index(f'joint{j + 1}')]
            q[:, ai * 8 + 7] = (p[:, self.dof_names.index('gripper_joint1')] - p[:, self.dof_names.index('gripper_joint2')]) / MM
        return q

    def qvel(self):
        q = np.zeros((self.n, 16))
        for ai, arm in enumerate(ARMS):
            p = self.arts[arm].get_dof_velocities().cpu().numpy()
            for j in range(7):
                q[:, ai * 8 + j] = p[:, self.dof_names.index(f'joint{j + 1}')]
            q[:, ai * 8 + 7] = (p[:, self.dof_names.index('gripper_joint1')] - p[:, self.dof_names.index('gripper_joint2')]) / MM
        return q

    def efforts(self):
        """Measured joint forces in SI (N*m for revolute, N for prismatic) via projected joint forces."""
        q = np.zeros((self.n, 16))
        for ai, arm in enumerate(ARMS):
            f = self.arts[arm].get_dof_projected_joint_forces().cpu().numpy()
            for j in range(7):
                q[:, ai * 8 + j] = f[:, self.dof_names.index(f'joint{j + 1}')] / MM ** 2
            q[:, ai * 8 + 7] = f[:, self.dof_names.index('gripper_joint1')] / MM
        return q

    def blocks(self):
        """[n,8,7] poses in metres, quaternion xyzw (official pose_fields)."""
        tr = self.blocks_view.get_transforms().cpu().numpy()[self.block_index]
        tr[..., :3] /= MM
        return tr

    def block_velocities(self):
        v = self.blocks_view.get_velocities().cpu().numpy()[self.block_index]
        v[..., :3] /= MM
        return v

    # ---------- episode control ----------
    def reset(self, scenes):
        """scenes: list (len n) of dicts with qpos0, cmd0, block_poses0 (official frame 0)."""
        t = self.torch
        idx = t.arange(self.n, dtype=t.int32, device=self.dev)
        q0 = np.array([s['qpos0'] for s in scenes])
        c0 = np.array([s['cmd0'] for s in scenes])
        pos, tgt = self._targets(q0), self._targets(c0)
        for arm, v in self.arts.items():
            v.set_dof_positions(t.tensor(pos[arm], device=self.dev), idx)
            v.set_dof_velocities(t.zeros_like(t.tensor(pos[arm], device=self.dev)), idx)
            v.set_dof_position_targets(t.tensor(tgt[arm], device=self.dev), idx)
        tr = self.blocks_view.get_transforms().clone()
        for e, s in enumerate(scenes):
            b = np.asarray(s['block_poses0'], np.float64)
            for k in range(b.shape[0]):
                tr[self.block_index[e, k], :3] = t.tensor(b[k, :3] * MM, device=self.dev)
                tr[self.block_index[e, k], 3:] = t.tensor(b[k, 3:], device=self.dev)
        all_b = t.arange(self.blocks_view.count, dtype=t.int32, device=self.dev)
        self.blocks_view.set_transforms(tr, all_b)
        # Kinematic bases never write back to USD, so the renderer would keep their load-time pose: author the same
        # reset pose on the prims (dynamic blocks are overwritten by the per-step write-back anyway).
        from pxr import Gf, Sdf
        with Sdf.ChangeBlock():
            for e, s in enumerate(scenes):
                for k, pose in enumerate(np.asarray(s['block_poses0'], np.float64)):
                    p = self.stage.GetPrimAtPath(f'{self.env_paths[e]}/Blocks/block{k}')
                    p.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*(pose[:3] * MM)))
                    p.GetAttribute('xformOp:orient').Set(Gf.Quatd(pose[6], pose[3], pose[4], pose[5]))
        dyn = t.tensor(self.block_index[:, ~self.fixed].ravel(), dtype=t.int32, device=self.dev)  # kinematic bases take no velocity
        self.blocks_view.set_velocities(t.zeros((self.blocks_view.count, 6), device=self.dev), dyn)
        delays = self.cfg['official']['calibration']['command_delays_seconds']
        gd = self.cfg['official']['calibration']['gripper_delay_seconds']
        self.delay = np.r_[delays['left'], gd, delays['back'], gd]  # per command column, seconds
        self.history = [(-np.inf, c0.copy())]  # (issue time, command)
        self.prev = c0.copy()
        self.t[:] = 0
        self.view.update_articulations_kinematic()
        return self.qpos()

    def _command_at(self, time_s):
        """Zero-order-hold command per column evaluated at time_s - delay[column]."""
        out = np.empty((self.n, 16))
        for col in range(16):
            tq = time_s - self.delay[col]
            cmd = self.history[0][1]
            for issue, c in self.history:
                if issue <= tq + 1e-9:
                    cmd = c
                else:
                    break
            out[:, col] = cmd[:, col]
        return out

    def step(self, cmd16):
        """Apply one 30 Hz command (array [n,16], SI) for 4 physics substeps."""
        t = self.torch
        idx = t.arange(self.n, dtype=t.int32, device=self.dev)
        now = float(self.t[0])
        self.history.append((now, np.asarray(cmd16, np.float64).copy()))
        self.history = self.history[-8:]
        dt = 1 / self.hz
        for k in range(self.substeps):
            ts = now + k * dt
            if self.delay_mode == 'zoh_step_start':
                c = self._command_at(ts)
            elif self.delay_mode == 'zoh_step_end':
                c = self._command_at(ts + dt)
            elif self.delay_mode == 'none':
                c = np.asarray(cmd16)
            else:
                raise ValueError(self.delay_mode)
            tgt = self._targets(c)
            for arm, v in self.arts.items():
                v.set_dof_position_targets(t.tensor(tgt[arm], device=self.dev), idx)
            self.sim.step(render=False)
        self.t += 1 / self.action_hz
        return self.qpos()

    # ---------- rendering ----------
    def add_observer(self, eye_mm, target_mm, resolution=(960, 720), name='observer'):
        """Display-only camera for videos (not a policy input, not in the official set). Copies the high camera's
        lens, placed at eye_mm looking at target_mm (env frame, +Z up). Call before the first capture."""
        from pxr import Gf, UsdGeom
        assert not self.ann, 'add_observer must precede the first capture'
        eye, tgt = np.asarray(eye_mm, float), np.asarray(target_mm, float)
        fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        m = np.eye(4); m[0, :3], m[1, :3], m[2, :3], m[3, :3] = right, up, -fwd, eye  # USD camera looks down -Z
        for ep in self.env_paths:
            src = self.stage.GetPrimAtPath(f'{ep}/Station/CameraAlignment/high_camera')
            cam = UsdGeom.Camera.Define(self.stage, f'{ep}/Cameras/{name}')
            for attr in src.GetAttributes():
                if attr.GetName().startswith(('xform', 'visibility')) or not attr.HasAuthoredValue():
                    continue
                cam.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
            for schema in src.GetAppliedSchemas():
                cam.GetPrim().AddAppliedSchema(schema)
            cam.GetClippingRangeAttr().Set(Gf.Vec2f(10.0, 6000.0))
            cam.AddTransformOp().Set(Gf.Matrix4d(m.tolist()))
        self.extra_views[name] = tuple(resolution)

    def _camera_prim(self, env, name):
        if name in self.extra_views:
            return f'{self.env_paths[env]}/Cameras/{name}'
        rel, _, _ = CAMERAS[name]
        ep = self.env_paths[env]
        return f'{ep}/Station/{rel}' if rel else f'{ep}/Cameras/{name}'

    def images(self, envs=None, updates=None):
        """Official capture: hide other environments, sync the wrist cameras, render with physics paused.

        Each capture renders `updates` app frames at the frozen state (official render_subframes=4 plus any pipeline
        latency, set from the freshness probe). Replicator 1.12's orchestrator.step never schedules a frame when sim
        time does not advance, so frames are rendered with app updates and /app/player/playSimulations off.
        """
        import carb
        import omni.kit.app
        import omni.replicator.core as rep
        import omni.physx
        from pxr import Gf, UsdGeom
        envs = range(self.n) if envs is None else envs
        updates = self.capture_updates if updates is None else updates
        if not getattr(self, '_render_warm', False):
            # NGX/DLAA initialisation keeps stale frames in flight; prime the pipeline once (capture_probe3_ngx:
            # after priming, 4 updates match a 48-update capture to within renderer noise).
            updates = max(updates, 64)
            self._render_warm = True
        # renderer reads Fabric (official /app/useFabricSceneDelegate=True); wrist-camera sync reads USD: write both
        omni.physx.get_physx_interface().update_transformations(True, True, True, False)
        cache = UsdGeom.XformCache()
        for e in range(self.n):
            for arm in ARMS:
                m = np.array(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(f'{self.env_paths[e]}/Station/{ROBOT[arm]}/{WRIST}')))
                m[:3, :3] /= np.linalg.norm(m[:3, :3], axis=1)[:, None]
                self.stage.GetPrimAtPath(f'{self.env_paths[e]}/Cameras/{arm}_wrist').GetAttribute('xformOp:transform').Set(Gf.Matrix4d(m.tolist()))
        if not self.ann:
            for e in range(self.n):
                for name in list(CAMERAS) + list(self.extra_views):
                    res = self.extra_views.get(name, tuple(self.cfg['official']['rendering']['camera_resolution']))
                    rp = rep.create.render_product(self._camera_prim(e, name), res)
                    a = rep.AnnotatorRegistry.get_annotator('rgb')
                    a.attach([rp])
                    self.ann[(e, name)] = (rp, a)
        out = {}
        q_before, b_before = self.qpos(), self.blocks()
        settings = carb.settings.get_settings()
        play = settings.get('/app/player/playSimulations')
        settings.set('/app/player/playSimulations', False)
        app = omni.kit.app.get_app()
        try:
            for e in envs:
                for j, ep in enumerate(self.env_paths):
                    im = UsdGeom.Imageable(self.stage.GetPrimAtPath(ep))
                    im.MakeVisible() if j == e else im.MakeInvisible()
                for (ee, name), (rp, _) in self.ann.items():
                    rp.hydra_texture.set_updates_enabled(ee == e)
                # DLAA keeps its temporal history while sim time is paused, so a capture after the scene moved would
                # return the previous capture. Switching AA off for one frame drops that history (view6/view8 tests).
                aa = settings.get('/rtx/post/aa/op')
                if aa == 4 and self.reset_aa_history:
                    settings.set('/rtx/post/aa/op', 2)
                    app.update()
                    settings.set('/rtx/post/aa/op', aa)
                for _ in range(updates):
                    app.update()
                warm = 0  # first capture: renderer (incl. NGX/DLAA) may still be initialising
                while any(np.asarray(self.ann[(e, n)][1].get_data()).ndim != 3 for n in list(CAMERAS) + list(self.extra_views)):
                    assert warm < 2000, 'renderer produced no image'
                    app.update()
                    warm += 1
                for name in list(CAMERAS) + list(self.extra_views):
                    out[(e, name)] = np.asarray(self.ann[(e, name)][1].get_data())[..., :3].copy()
        finally:
            settings.set('/app/player/playSimulations', play)
            for ep in self.env_paths:
                UsdGeom.Imageable(self.stage.GetPrimAtPath(ep)).MakeVisible()
            for rp, _ in self.ann.values():
                rp.hydra_texture.set_updates_enabled(True)
        assert np.max(np.abs(self.qpos() - q_before)) < 1e-6 and np.max(np.abs(self.blocks() - b_before)) < 1e-6, 'capture advanced physics'
        return out

    @staticmethod
    def dataset_view(name, im):
        """Rotate to the dataset JPEG orientation for comparison with demo frames."""
        return im[::-1, ::-1].copy() if CAMERAS[name][2] else im
