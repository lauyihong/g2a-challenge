"""Every constant the delivered Task1-3 program uses, with its source (rax-t123-20261027).

Allowed sources (task rules, as for rax-t4 / rax-t5): SimData (the official Task1-3 demo HDF5 train split, protocol
data_protocol_mt.json 45af5975), officially published fixed quantities (station stage camera prims / robot model,
official docs and tracks), and values chosen on the replica's own explore scenes (train bases). Nothing comes from
official evaluation videos or scores, nothing from validation demos, and nothing recognises a particular test scene:
every episode the program measures the destination foundation and each source block and runs the demonstrated
transfer relative to them.
"""
REGISTRY = {}


def C(name, value, source, tested=None):
    REGISTRY[name] = dict(value=value, source=source, tested=tested)
    return value


# ---- task structure (SimData) ---------------------------------------------------------------------------------------
VARIANTS = C('VARIANTS', ('task1-2_tower_transfer_2', 'task1-3_tower_transfer_3', 'task2-2_cross_tower_transfer_2',
                          'task2-3_cross_tower_transfer_3', 'task3-2_vertical_stacking_2', 'task3-3_vertical_stacking_3'),
             'official docs task-prompts.md and the official Task1-3 30 Hz track (variant ids)')
PLAN_FILES = C('PLAN_FILES', 'plan_t123.json + plan_<variant>.npz',
               'SimData train split: template demo (median length) 30 Hz commands and observed joints, recorded block poses, '
               'per-operation phase frames (task_phase / active_block), source reference pose at approach start, goal, '
               'landing bias over all train demos; export/prior_plan_t123.py')
CAMERAS = C('CAMERAS', 'cameras_t5.json', 'rax-t5 camera model (station stage camera prims, SimData intrinsics, static '
            'principal points refined on SimData renders); it projects into the dataset orientation')
STATIC_ROT180 = C('STATIC_ROT180', True, 'official Task1-3 observations carry the static cameras as raw renders (official '
                  'raw videos: display_rotation 180/180/0/0; the SimData JPEGs are rotated 180 deg, camera_transforms '
                  'rotate_180); the program rotates left_back / right_front by 180 deg into the camera model\'s orientation')
KINEMATICS = C('KINEMATICS', 'nero_{left,back}_chain.json', 'robot model (rax-t4, unchanged)')

# ---- perception (SimData train renders: out/perc_t3-*.json, out/own_t3*.txt) -----------------------------------------
DEST_XY_MM = C('DEST_XY_MM', 8.0, 'destination foundation translation search: SimData tower_jitter_m 0.003 (+-3 mm; the '
               'official robustness release keeps foundations and destination anchors fixed) with margin')
DEST_BIAS_MM = C('DEST_BIAS_MM', {'task1-2_tower_transfer_2': (-0.12, 0.15), 'task1-3_tower_transfer_3': (-0.05, 0.10),
                                   'task2-2_cross_tower_transfer_2': (-0.15, 0.35), 'task2-3_cross_tower_transfer_3': (-0.15, 0.25),
                                   'task3-2_vertical_stacking_2': (-0.45, 0.20), 'task3-3_vertical_stacking_3': (-0.45, 0.20)},
                 'per variant: measured minus recorded foundation translation on the SimData train renders whose foundations '
                 'are drawn at their own recorded poses (6-21 per variant: both the destination and the source foundation fit '
                 'within 0.4 mm of the variant\'s cluster; sd <= 0.11 / 0.17 mm). In the other episodes of a generation batch '
                 'the foundations are drawn at another episode\'s pose (shared visual), so they are not used')
DEST_MIN_SCORE = C('DEST_MIN_SCORE', 0.15, 'reject the destination fit below this edge score (train renders 0.38-0.45)')
SRC_XY_MM = C('SRC_XY_MM', 22.0, 'source block search: official shifted 15 mm + irregular 8 mm (+ jitter 3 mm)')
SRC_YAW_DEG = C('SRC_YAW_DEG', 12.0, 'source block yaw search: official assembly yaw up to 10 deg (+ layer 5 deg) with margin')
SRC_MIN_SCORE = C('SRC_MIN_SCORE', 0.15, 'reject the source fit below this edge score (train renders 0.32-0.42 at approach)')
FIT_EDGE_MARGIN_MM = C('FIT_EDGE_MARGIN_MM', 0.5, 'a fit at the border of its search range is rejected (likely a wrong optimum)')

# ---- retargeting ----------------------------------------------------------------------------------------------------
BLEND_IN_S = C('BLEND_IN_S', 1.0, 'source correction fully applied this long before the close phase')
END_RAMP_MIN_ROWS = C('END_RAMP_MIN_ROWS', 30, 'destination correction removed over the park / next approach (at least this many rows)')
IK_MAX_ERR_M = C('IK_MAX_ERR_M', 0.0005, 'IK must reach the retargeted tool point within this; otherwise 200 iterations, '
                 'then the previous row\'s joint correction is carried over (no jump back to the template)')
AIM_GAIN = C('AIM_GAIN', 1.0, 'v2: shift the template\'s placement by this fraction of the operation\'s aim correction = minus '
             '(the template\'s own release offset + the median post-release drift over the train demos), so the block ends on '
             'the goal (export/prior_plan_t123.py). v1 used minus the median FINAL offset of all demos, which is wrong where '
             'the generator\'s release aim varies per demo: explore ex1 (T3-2) op1 ended +3.4..+4.9 mm in x because the '
             'template released it +3.15 mm off (median of all demos +0.29)')

# ---- closed-loop tool alignment in the destination frame (rax-t5 v2) -------------------------------------------------
FB_ENABLE = C('FB_ENABLE', True, 'correct the commanded tool point by the measured tool error (FK of the observed joints vs the '
              'template\'s OBSERVED tool path + destination shift - landing bias) while the destination correction is fully '
              'on (place, release, retreat), as rax-t5 v2 (heavy blocks make the arm sag)')
FB_GAIN = C('FB_GAIN', 0.5, 'integral gain per observation (one observation per 16-row chunk = 0.53 s)')
FB_MAX_M = C('FB_MAX_M', 0.006, 'clamp of the accumulated tool correction (per axis)')
FB_REF_MAX_STEP_M = C('FB_REF_MAX_STEP_M', 0.008, 'update the correction only where the template\'s observed tool moved less '
                      'than this over the last chunk; in fast motion a timing lag is not a position error')

LEFT_TRANSPORT_STRETCH = C('LEFT_TRANSPORT_STRETCH', 1.5, 'v3: the left arm\'s transport phase (lift end to place start) is '
                           'replayed this many times slower (velocities / factor, accelerations / factor^2). explore ex2 '
                           '(T1-2): heavy / uneven blocks (x1.6-1.8) slid out of the LEFT gripper during the transport (in-hand '
                           'drift from 0.1 s after the wrist began its demonstrated ~5 deg tilt; tool acceleration <= 0.15 m/s^2), '
                           'while the back arm held the same masses (T3 heavy / uneven 4/4); officially the left arm also slips '
                           '(MT2 10 Hz: 19 of 26 first failures)')
TIME_BUDGET_S = C('TIME_BUDGET_S', 200.0, 'the stretch is reduced so that the whole stretched plan ends by this time (official '
                  'limit 210 s, minus a margin for a re-grasp check)')
LEFT_GRIP_HOLD_M = C('LEFT_GRIP_HOLD_M', 0.030, 'v4: while the LEFT arm holds a block (lift start to release), its gripper '
                     'command is at most this width (official gripper_closed_width_m). The template commands 43.7 mm on '
                     'the 49.7 mm block: about 3 mm of finger error, ~2.4 N per finger at the official finger drive (kp 800 '
                     'per stage mm), the generator\'s 2.5 N hold force. explore ex3 (v3, T1-3): heavy x1.92 / uneven blocks '
                     'still slid out of the left gripper 6.5 s after the last grasp (2 of 20). 30 mm gives ~7.9 N per '
                     'finger, below the 22 N effort limit')
LEFT_GRIP_RAMP_S = C('LEFT_GRIP_RAMP_S', 0.5, 'v4: cosine ramp from the template command to LEFT_GRIP_HOLD_M at the lift start')

# ---- grasp verification / escalation ----------------------------------------------------------------------------------
GRASP_W_MIN = C('GRASP_W_MIN', 0.046, 'observed gripper width after the lift: SimData 49.7 mm holding the 50 mm block')
GRASP_W_MAX = C('GRASP_W_MAX', 0.054, 'observed gripper width upper bound for a held block')
MAX_REGRASP = C('MAX_REGRASP', 1, 'at most one re-grasp per block (open, re-perceive, descend again); then continue')
OPEN_S = C('OPEN_S', 1.0, 're-grasp: open the gripper for this long while the arm holds still')
HOVER_S = C('HOVER_S', 3.0, 're-grasp: rejoin the retargeted demonstrated path this long before its close phase')
MOVE_S = C('MOVE_S', 1.5, 're-grasp: joint-space ramp from the lifted pose back to the rejoin row')
START_GAP_RAD = C('START_GAP_RAD', 0.03, 'measured start joints farther than this from the template start get a ramp first')
TIME_LIMIT_S = C('TIME_LIMIT_S', 210.0, 'official episode limit (task-prompts.md)')
TIME_MARGIN_S = C('TIME_MARGIN_S', 6.0, 'a re-grasp is skipped unless it and the rest of the plan fit in the limit with this margin')
DT = C('DT', 1.0 / 30.0, 'official Task1-3 30 Hz track action_dt_s')
CHUNK = C('CHUNK', 16, 'official max_chunk_actions')
