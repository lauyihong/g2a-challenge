"""Constants of the RAX-AM Task1-3 policy, with sources (rax-am-20261029 [t123]). Perception constants are RAX-T123 v4's
(rax_t123_20261027/program/constants_t123.py), unchanged."""
# ---- perception (copied from RAX-T123 v4 constants_t123.py) ----------------------------------------------------------
STATIC_ROT180 = True       # official Task1-3 static cameras arrive as raw renders; rotate 180 deg into the camera model
DEST_XY_MM = 8.0           # destination foundation translation search
DEST_MIN_SCORE = 0.15
SRC_XY_MM = 22.0           # source block search (official shifted 15 mm + irregular 8 mm)
SRC_YAW_DEG = 12.0
SRC_MIN_SCORE = 0.15
FIT_EDGE_MARGIN_MM = 0.5
# ---- safety filter (classical; a failing chunk becomes a HOLD of the last command) ------------------------------------
ACTION_LO = [-6.2832] * 7 + [0.0] + [-6.2832] * 7 + [0.0]   # official Task1-3 30 Hz track action_lower / upper
ACTION_HI = [6.2832] * 7 + [0.1] + [6.2832] * 7 + [0.1]
MAX_JOINT_STEP_RAD = 0.05  # per 30 Hz row; train demos <= 0.018 rad, RAX-retargeted copies (build/workspace.py)
MAX_GRIP_STEP_M = 0.03     # per row; demos <= 0.003 m, RAX-v4 teacher release step (30 mm hold -> open) up to ~0.017 m (v1: 0.01 held every left-arm release)
# tool-point (grasp centre) box per arm: train-demo range (build/workspace.py: left x 0.023..0.428, y -0.593..-0.224,
# z 0.086..0.445; back x 0.095..0.486, y -0.659..-0.249, z 0.102..0.464) widened by 0.10 m in xy, 0.08 m up and
# ~0.05 m down
WORKSPACE = {'0': {'lo': [-0.077, -0.693, 0.040], 'hi': [0.528, -0.124, 0.525]},
             '1': {'lo': [-0.005, -0.759, 0.050], 'hi': [0.586, -0.149, 0.544]}}
MAX_ROWS = 6300            # official 210 s at 30 Hz
# v2: the executor's rows-in-skill input is clamped to the longest skill duration in the train demos (tools/survey.py,
# + 15 rows of decision lag): if the selector stays in a skill longer than any demo did, the executor is not asked to
# extrapolate in time (it then holds the skill's end pose)
TS_MAX = {'approach': 317, 'close': 98, 'lift': 52, 'transport': 345, 'place': 154, 'release': 49, 'retreat': 204,
          'settle': 64, 'park': 154}
# v3: decoder grammar after 'settle' (op table: park iff the next op uses the other arm or none is left), see
# controller_am.main; replica nominal_val T2-2 episode_000037 (v2): the selector skipped the left arm's park and the
# back arm's transport then failed (block dropped)
PARK_GRAMMAR = True
# v4 (all10-rax-am-v3): the official T1-2 evaluation starts at the public start pose, up to 0.165 rad from the T1-2 demos' start (first frames
# of 93 official connections are identical), and without a ramp the selector stalls in the first approach (official_results/analysis_am1/REPORT.md).
# Two 16-column constants only, no trajectory: median over the 41 T1-2 TRAIN demos of the first observed frame and of the first command
# (spread over the demos: qpos0 1.2e-07 rad, cmd0 0.0e+00 rad).
START_RAMP = {'task1-2_tower_transfer_2': dict(
    qpos0=[-0.00826990231871605, -0.6642411947250366, -0.04097100347280502, 1.6637458801269531, -0.023118698969483376, -0.047934576869010925, 1.0938609838485718, 0.09999999403953552, 0.0073261684738099575, -0.7171052098274231, -0.09365138411521912, 1.7726629972457886, -0.035928159952163696, -0.11542554199695587, 1.2153023481369019, 0.09999999403953552],
    cmd0=[-0.008272860199213028, -0.664027988910675, -0.0409105159342289, 1.6609251499176025, -0.0230383463203907, -0.047909289598464966, 1.0858391523361206, 0.10000000149011612, 0.007278022821992636, -0.7152708172798157, -0.0936194583773613, 1.684731364250183, -0.03588397055864334, -0.11541862040758133, 1.2139463424682617, 0.10000000149011612])}
START_GAP_RAD = 0.03       # measured start farther than this from qpos0 (max over the 14 joints) gets a ramp first (RAX-T123 v4 START_GAP_RAD)
START_RAMP_ROWS = 45       # as RAX-T123 v4 controller_t123.main
