"""Every constant the delivered Task5 program uses, with its source (rax-t5-20261026).

Allowed sources (task rules, as for rax-t4): SimData (the official T5 demo HDF5 train split, protocol n30 6981e802),
officially published fixed quantities (station stage camera prims / robot model, official docs and tracks), and values
chosen on the replica's own explore scenes (train bases). Nothing comes from official evaluation videos or scores,
nothing from validation demos, and nothing recognises a particular test scene: every episode the program measures the
destination tower and the source block and runs the demonstrated insertion relative to them.
"""
REGISTRY = {}


def C(name, value, source, tested=None):
    REGISTRY[name] = dict(value=value, source=source, tested=tested)
    return value


# ---- task structure (SimData) ---------------------------------------------------------------------------------------
VARIANTS = C('VARIANTS', ('task5-2_tower_insertion_2', 'task5-3_tower_insertion_3'),
             'official docs task-prompts.md and the official T5 30 Hz tracks (variant ids)')
PLAN_FILES = C('PLAN_FILES', 'plan_t5.json + plan_<variant>.npz',
               'SimData train split: template demo (median length) 30 Hz commands, its per-target phase frames (events_json), '
               'reference source pose at approach start, destination tower poses at frame 0; export/prior_plan_t5.py')
CAMERAS = C('CAMERAS', 'cameras_t5.json', 'rax-t4 cameras_t4.json (station stage camera prims, SimData intrinsics) with '
            'the two static principal points refined on SimData train renders (+0.50/+0.75 px, +0.25/+0.75 px; fit and '
            'held-out halves agree; export/calib_static_t5.py)')
KINEMATICS = C('KINEMATICS', 'nero_{left,back}_chain.json', 'robot model (rax-t4, unchanged)')

# ---- perception (SimData train renders: out/perception_check_train_t5b.json) ------------------------------------------
DEST_XY_MM = C('DEST_XY_MM', 6.0, 'destination tower translation search: SimData tower_jitter_m 0.003 (+-3 mm, range '
               'seen 5.9 mm) with margin; official pose cases never move the destination', tested='88 train renders: |err| <= 0.75 mm')
DEST_MIN_SCORE = C('DEST_MIN_SCORE', 0.08, 'reject the destination fit below this edge score (train renders 0.17-0.30)')
DEST_REFIT = C('DEST_REFIT', True, 'v3: before every insertion after the first, re-measure the destination with the side walls '
               'only (l1 + l2 sides as one rigid group; earlier inserts at their goals and the roof as occluders) and use '
               'its component across the insertion axis (the axis itself keeps the frame-0 value). explore high_friction_00 '
               '(5-3): the l2 insertion dragged the l1 walls 1.7 mm and the l1 block jammed at the mouth. Train renders at the '
               'second approach: side-walls fit lateral error sd 0.24 / max 0.86 mm; fits with the roof are biased +2.4 mm '
               '(the roof is dragged most); in SimData itself the l1 walls move up to 1.4 mm during the l2 insertion '
               '(export/dest_refit_explore2.py)')
DEST_REFIT_XY_MM = C('DEST_REFIT_XY_MM', 8.0, 're-fit translation search range')
DEST_REFIT_MAX_MM = C('DEST_REFIT_MAX_MM', 4.0, 'a re-fit whose lateral component differs from the frame-0 fit by more is ignored')
SRC_XY_MM = C('SRC_XY_MM', 22.0, 'source block search: official shifted 15 mm + irregular 8 mm (+ tower jitter 3 mm)')
SRC_YAW_DEG = C('SRC_YAW_DEG', 12.0, 'source block yaw search: official yaw up to 10 deg with margin')
SRC_MIN_SCORE = C('SRC_MIN_SCORE', 0.15, 'reject the source fit below this edge score (train renders 0.53-0.70)')
FIT_EDGE_MARGIN_MM = C('FIT_EDGE_MARGIN_MM', 0.5, 'a fit at the border of its search range is rejected (likely a wrong optimum)')

# ---- retargeting ----------------------------------------------------------------------------------------------------
BLEND_IN_S = C('BLEND_IN_S', 1.0, 'source correction fully applied this long before the close phase')
END_RAMP_MIN_ROWS = C('END_RAMP_MIN_ROWS', 30, 'destination correction removed over the park phase (at least this many rows)')
IK_MAX_ERR_M = C('IK_MAX_ERR_M', 0.0005, 'IK must reach the retargeted tool point within this; otherwise 200 iterations, '
                 'then the previous row\'s joint correction is carried over (no jump back to the template)')

# ---- closed-loop tool alignment in the destination frame (v2) --------------------------------------------------------
FB_ENABLE = C('FB_ENABLE', True, 'v2: correct the commanded tool point by the measured tool error (FK of the observed joints vs '
              'the template\'s OBSERVED tool path + destination shift) while the destination correction is fully on (place, '
              'release, push, retreat), as the generator itself does (its placement_ready_open_loop residual loop). explore '
              'heavy_00 (5-3): the back arm sagged 4 mm under a 1.84x block and the block entered 2.7 mm low (vertical clearance 2 mm)')
FB_GAIN = C('FB_GAIN', 0.5, 'integral gain per observation (one observation per 16-row chunk = 0.53 s)')
FB_MAX_M = C('FB_MAX_M', 0.006, 'clamp of the accumulated tool correction (per axis); explore heavy sag ~4 mm; a smaller clamp bounds the harm if the measured joints were ever offset')
FB_REF_MAX_STEP_M = C('FB_REF_MAX_STEP_M', 0.008, 'update the correction only where the template\'s observed tool moved less '
                      'than this over the last chunk (slow placement / entry); in fast motion a small timing lag is not a '
                      'position error, so the correction is held')

# ---- grasp verification / escalation ----------------------------------------------------------------------------------
GRASP_W_MIN = C('GRASP_W_MIN', 0.046, 'observed gripper width after the lift: SimData 0.04976-0.04987 m when holding the '
                '50 mm block; empty fingers close far below')
GRASP_W_MAX = C('GRASP_W_MAX', 0.054, 'observed gripper width upper bound for a held block (a skewed grasp reads wider)')
MAX_REGRASP = C('MAX_REGRASP', 1, 'at most one re-grasp per block (open, re-perceive, descend again); then continue')
OPEN_S = C('OPEN_S', 1.0, 're-grasp: open the gripper for this long while the arm holds still')
HOVER_S = C('HOVER_S', 3.0, 're-grasp: rejoin the retargeted demonstrated path this long before its close phase')
MOVE_S = C('MOVE_S', 1.5, 're-grasp: joint-space ramp from the lifted pose back to the rejoin row')
START_GAP_RAD = C('START_GAP_RAD', 0.03, 'measured start joints farther than this from the template start get a ramp first')
TIME_LIMIT_S = C('TIME_LIMIT_S', 210.0, 'official episode limit (task-prompts.md)')
TIME_MARGIN_S = C('TIME_MARGIN_S', 6.0, 'a re-grasp is skipped unless it and the rest of the plan fit in the limit with this margin')
DT = C('DT', 1.0 / 30.0, 'official 30 Hz track action_dt_s')
CHUNK = C('CHUNK', 16, 'official max_chunk_actions')
