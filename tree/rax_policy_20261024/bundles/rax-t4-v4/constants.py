"""Every constant the delivered Task4 program uses, with its source and tested range (rax-policy-20261024).

Allowed sources (task rules): SimData (the official T4 demo HDF5 train split, protocol f777c1af), officially published
fixed quantities (station stage asset sha 5c96b410 for camera poses / robot model, official docs), and values chosen
by exploration on the replica's own explore scenes. Nothing here comes from official evaluation videos or scores, and
nothing depends on recognising a particular test scene.
"""
REGISTRY = {}


def C(name, value, source, tested=None):
    REGISTRY[name] = dict(value=value, source=source, tested=tested)
    return value


# ---- task structure (SimData) -------------------------------------------------------------------------------------
VARIANTS = C('VARIANTS', ('task4-2_full_tower_pushdown_2', 'task4-3_full_tower_pushdown_3'),
             'official docs task-prompts.md (variant ids); 4-3 id also in the T4 HDF5 root attrs')
PLAN_FILES = C('PLAN_FILES', 'plan_t4.json + plan_<variant>.npz',
               'SimData train split: template demo (median length) commands, push segments, reference block poses, '
               'push order / arm per target (HDF5 target_mapping, layout push_order); built by export/build_plan.py')
BLOCK_SIZE_M = C('BLOCK_SIZE_M', (0.150, 0.050, 0.030), 'station stage block geometry (Foundation01 / TowerL2_01) = v007 probe')
CAMERAS = C('CAMERAS', 'cameras_t4.json', 'poses: station stage sha 5c96b410 camera prims; K: SimData provenance '
            'cameras_env0.intrinsic_matrix_k; checked <= 1 px against demo JPEGs (export/overlay_check.py)')
KINEMATICS = C('KINEMATICS', 'nero_{left,back}_chain.json', 'robot model scene.mjb (MuJoCo proxy of the official robot); '
               'FK matches MuJoCo to 1e-15 and the official observations/eef up to a fixed tool transform (2e-6 m)')

# ---- perception (exploration-chosen; ranges cover the official pose cases with margin) ----------------------------
FIT_XY_MM = C('FIT_XY_MM', 22.0, 'covers official assembly +-15 mm (+ layer +-8 mm) with margin', tested='demo renders, explore set')
FIT_YAW_DEG = C('FIT_YAW_DEG', 12.0, 'covers official yaw +-10 deg with margin', tested='demo renders, explore set')
FIT_MIN_SCORE = C('FIT_MIN_SCORE', 0.08, 'below this mean edge score the fit is rejected and the plan reference is used '
                  '(fail-safe to the demonstrated nominal path); chosen on demo renders (scores 0.3-0.6) and zero images (0)')
FIT_MAX_SHIFT_MM = C('FIT_MAX_SHIFT_MM', 20.0, 'a fit outside the official range + margin is treated as invalid')

# ---- retargeting ----------------------------------------------------------------------------------------------------
RETARGET = C('RETARGET', True, 'move the demonstrated push path with the measured target pose (False = open-loop template, '
             'exploration ablation only)')
PUSH_DZ_M = C('PUSH_DZ_M', 0.0, 'vertical offset of the pusher during the push phase relative to the demonstration '
              '(demo pad centre = block centre + 15 mm); exploration knob against friction drag', tested='0, -0.010')
PUSH_EXTRA_M = C('PUSH_EXTRA_M', 0.0, 'stroke extension of every push along the push direction (demo stroke 0.235 m); '
                 'exploration knob against blocks left leaning on the tower edge', tested='0, 0.03')
PUSH_TIME_SCALE = C('PUSH_TIME_SCALE', 1.0, 'time stretch of the push phase (1 = demonstrated 0.18 m/s stroke)',
                    tested='1.0, 2.0')
BLEND_IN_S = C('BLEND_IN_S', 1.0, 'correction fully applied this many seconds before the push phase starts')
BLEND_OUT_S = C('BLEND_OUT_S', 1.5, 'correction removed over the last seconds of the segment (arm retreated)')
IK_MAX_ERR_M = C('IK_MAX_ERR_M', 0.001, 'rows whose IK misses the retargeted tool point by more are rejected (template kept)')

# ---- verification / escalation ---------------------------------------------------------------------------------------
VERIFY_NCC = C('VERIFY_NCC', 0.5, 'target still on the tower if its top-face texture (from the image before the push) is found in BOTH static cameras (min NCC; demos: pushed <= 0.18, present >= 0.67) '
               'is found after the push with NCC above this; chosen on demo renders (export/verify_check.py)')
VERIFY_MAX_SHIFT_M = C('VERIFY_MAX_SHIFT_M', 0.09, 'search range along the push direction: a block moved less than half '
                       'its length + 15 mm still rests on the tower')
VERIFY_LEAN_NCC = C('VERIFY_LEAN_NCC', 1.01, 'DISABLED (> 1): leaning check had false positives on departed blocks (tests/lean_check.py); target counted as leaning if its texture is found '
                    'at a leaning hypothesis with NCC above this (exploration: blocks left on the pile at the tower edge)')
LEAN_EDGE_M = C('LEAN_EDGE_M', 0.075, 'support far edge along the push direction from the block centre: half the tower '
                'width (blocks span the 150 mm tower; SimData layout)')
LEAN_A_M = C('LEAN_A_M', tuple(round(0.01 * i, 3) for i in range(0, 9)), 'back end behind the support edge, 0-80 mm')
LEAN_PITCH_DEG = C('LEAN_PITCH_DEG', tuple(range(4, 48, 4)), 'front-down pitch hypotheses, 4-44 deg')
LEAN_LAT_M = C('LEAN_LAT_M', (-0.01, 0.0, 0.01), 'lateral slip hypotheses')
MAX_REPUSH = C('MAX_REPUSH', 1, 'escalation: at most one re-push per target, then continue with the plan (stopping never scores better; RAX: never repeat a failed '
               'committal action blindly). v4: only when the geometric fit re-finds the target and IK reaches every row '
               '(dev_t4_v1 v3: every re-push had the fit failing; a false-alarm re-push at 4-3 k=2 collapsed irregular_00)')
REPUSH_EXTRA_M = C('REPUSH_EXTRA_M', 0.04, 're-push stroke extension along the push direction')
START_GAP_RAD = C('START_GAP_RAD', 0.03, 'measured start joints farther than this from the template\'s measured start '
                  'get a 1.5 s ramp first (official episodes start from the same reset as the demos)')
TIME_MARGIN_S = C('TIME_MARGIN_S', 8.0, 'a re-push is skipped unless it and the rest of the plan fit in the episode limit with this margin')
TIME_LIMIT_S = C('TIME_LIMIT_S', 210.0, 'official episode limit (task-prompts.md)')
DT = C('DT', 1.0 / 30.0, 'official 30 Hz track action_dt_s (actions.md); the program emits 30 Hz rows')
CHUNK = C('CHUNK', 16, 'official max_chunk_actions')
