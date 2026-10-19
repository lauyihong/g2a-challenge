"""Task 2 rendering options; frozen physics configuration remains unmodified."""
import hashlib, json, pathlib

FROZEN_SHA = '33a2c332c3e1c83a444459747e407db2fc13781a2db04c16d01bd63bb6adc6fa'
CAMS = ['left_back_camera', 'right_front_camera', 'left_wrist_camera', 'back_wrist_camera']

def add_options(ap):
    ap.add_argument('--gpu', type=int, default=1)
    ap.add_argument('--renderer', choices=['PathTracing', 'RaytracedLighting'], default='PathTracing')
    ap.add_argument('--spp', type=int, default=16)
    ap.add_argument('--render-frames', type=int, default=2)
    ap.add_argument('--warmup-frames', type=int, default=12)
    ap.add_argument('--viewport', action='store_true', help='Include the old unused viewport for baseline timing')
    ap.add_argument('--legacy-images', action='store_true', help='Original pre-render and camera update path')
    ap.add_argument('--capture-mode', choices=['manual','sync'], default='sync', help='sync waits for current-pose annotator completion at delta_time=0')
    ap.add_argument('--mass-scale', type=float, default=1.)
    ap.add_argument('--friction-scale', type=float, default=1.)
    ap.add_argument('--layout-shift-mm', nargs=2, type=float, default=[0., 0.], metavar=('X','Y'))
    ap.add_argument('--layout-yaw-deg', type=float, default=0.)
    ap.add_argument('--layer-shift-mm', type=float, default=0., help='Uniform +/- bound per axis per height layer')
    ap.add_argument('--layer-yaw-deg', type=float, default=0., help='Uniform +/- yaw bound per height layer')
    ap.add_argument('--light-scale', type=float, default=1.)
    ap.add_argument('--light-color', nargs=3, type=float, default=[1.,1.,1.])
    ap.add_argument('--perturb-seed', type=int, default=0)

def validate(args):
    assert args.gpu in (0,1)
    assert 1 <= args.spp <= 256 and 1 <= args.render_frames <= 128 and 1 <= args.warmup_frames <= 128
    assert args.mass_scale > 0 and args.friction_scale > 0 and args.light_scale > 0
    assert max(map(abs,args.layout_shift_mm)) <= 15 and abs(args.layout_yaw_deg) <= 10
    assert 0 <= args.layer_shift_mm <= 8 and 0 <= args.layer_yaw_deg <= 5
    assert all(0 <= x <= 1 for x in args.light_color)

def app_config(args):
    validate(args)
    return dict(headless=True, multi_gpu=False, active_gpu=args.gpu, physics_gpu=args.gpu,
                renderer=args.renderer, samples_per_pixel_per_frame=args.spp,
                disable_viewport_updates=not args.viewport)

def frozen_config(path='configs/v005_response_filter.json'):
    raw=pathlib.Path(path).read_bytes();sha=hashlib.sha256(raw).hexdigest()
    registry=json.loads(pathlib.Path('configs/task3_frozen.json').read_text())
    assert sha==registry[pathlib.Path(path).name], 'Frozen Task 3 configuration mismatch'
    return json.loads(raw)


def perturbations(args):
    return {k:getattr(args,k) for k in ['mass_scale','friction_scale','layout_shift_mm','layout_yaw_deg',
        'layer_shift_mm','layer_yaw_deg','light_scale','light_color','perturb_seed','capture_mode']}
