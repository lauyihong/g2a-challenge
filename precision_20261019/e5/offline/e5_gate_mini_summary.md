# E5 offline gate: pi05v3_G_events_s42_cont7500_lr5e6_20261015 (final, step 7500)

Offline, teacher-forced, 7 validation demos; not a closed-loop result. Positions: MuJoCo proxy FK of the back-gripper
centre (world frame) at the recorded event index of each 16-step chunk; m128 = mean of 128 independent sample10 draws.

**GATE FAILED**: median |FK(zero1)-FK(m128)| release 5.115 mm, grasp 3.729 mm (<= 0.5); zero1 events identical to m128 in 100.0% of 4 windows (>= 95%).

| metric (mm; median / mean / p90 over windows) | release | grasp | release b1 | release b2 | grasp b1 | grasp b2 |
|---|---|---|---|---|---|---|
| |zero1 - m128| 3D | 5.12 / 5.12 / 6.86 | 3.73 / 3.73 / 3.73 | 7.30 / 7.30 / 7.30 | 2.93 / 2.93 / 2.93 | 3.73 / 3.73 / 3.73 | 3.73 / 3.73 / 3.73 |
| |zero1 - m128| xy | 3.99 / 3.99 / 4.84 | 2.11 / 2.11 / 2.44 | 5.06 / 5.06 / 5.06 | 2.93 / 2.93 / 2.93 | 2.52 / 2.52 / 2.52 | 1.69 / 1.69 / 1.69 |
| |steps1 mean(16) - m128| 3D | 8.44 / 8.44 / 9.38 | 2.23 / 2.23 / 2.44 | 7.27 / 7.27 / 7.27 | 9.61 / 9.61 / 9.61 | 1.96 / 1.96 / 1.96 | 2.50 / 2.50 / 2.50 |
| m128 standard error (noise floor) | 0.63 / 0.63 / 0.71 | 0.40 / 0.40 / 0.44 | 0.72 / 0.72 / 0.72 | 0.54 / 0.54 / 0.54 | 0.35 / 0.35 / 0.35 | 0.45 / 0.45 / 0.45 |
| |zero1 - m128| at own event step | 5.10 / 5.10 / 6.32 | 3.73 / 3.73 / 3.73 | 6.62 / 6.62 / 6.62 | 3.58 / 3.58 / 3.58 | 3.73 / 3.73 / 3.73 | 3.73 / 3.73 / 3.73 |
| |zero1 - m128| chunk max | 10.97 / 10.97 / 12.19 | 6.28 / 6.28 / 6.53 | 12.49 / 12.49 / 12.49 | 9.44 / 9.44 / 9.44 | 5.95 / 5.95 / 5.95 | 6.60 / 6.60 / 6.60 |
| plain sample10 seed vs m128 (median over seeds) | 2.09 / 2.09 / 2.19 | 1.92 / 1.92 / 2.34 | 1.96 / 1.96 / 1.96 | 2.21 / 2.21 / 2.21 | 1.39 / 1.39 / 1.39 | 2.44 / 2.44 / 2.44 |
| mean8 seed vs m128 (median over seeds) | 1.26 / 1.26 / 1.28 | 0.65 / 0.65 / 0.86 | 1.28 / 1.28 / 1.28 | 1.23 / 1.23 / 1.23 | 0.39 / 0.39 / 0.39 | 0.91 / 0.91 / 0.91 |
| steps1 seed vs m128 | 8.50 / 8.50 / 9.42 | 2.67 / 2.67 / 2.92 | 7.35 / 7.35 / 7.35 | 9.65 / 9.65 / 9.65 | 2.38 / 2.38 / 2.38 | 2.98 / 2.98 / 2.98 |
| seed spread plain (sqrt tr cov) | 2.82 / 2.82 / 2.99 | 1.11 / 1.11 / 1.34 | 2.61 / 2.61 / 2.61 | 3.03 / 3.03 / 3.03 | 1.40 / 1.40 / 1.40 | 0.82 / 0.82 / 0.82 |
| seed spread mean8 | 1.23 / 1.23 / 1.41 | 0.23 / 0.23 / 0.24 | 1.00 / 1.00 / 1.00 | 1.46 / 1.46 / 1.46 | 0.22 / 0.22 / 0.22 | 0.24 / 0.24 / 0.24 |
| seed spread steps1 | 3.45 / 3.45 / 4.00 | 2.43 / 2.43 / 2.54 | 4.13 / 4.13 / 4.13 | 2.77 / 2.77 / 2.77 | 2.57 / 2.57 / 2.57 | 2.28 / 2.28 / 2.28 |

| bias vs recorded command (3D mm, median / mean / p90) | release | grasp | release b1 | release b2 | grasp b1 | grasp b2 |
|---|---|---|---|---|---|---|
| m128 | 1.89 / 1.89 / 2.29 | 1.13 / 1.13 / 1.47 | 1.38 / 1.38 / 1.38 | 2.39 / 2.39 / 2.39 | 1.55 / 1.55 / 1.55 | 0.70 / 0.70 / 0.70 |
| zero1 | 5.58 / 5.58 / 6.99 | 4.50 / 4.50 / 4.97 | 7.34 / 7.34 / 7.34 | 3.82 / 3.82 / 3.82 | 5.08 / 5.08 / 5.08 | 3.92 / 3.92 / 3.92 |
| steps1_mean | 8.25 / 8.25 / 8.39 | 2.73 / 2.73 / 2.91 | 8.42 / 8.42 / 8.42 | 8.08 / 8.08 / 8.08 | 2.96 / 2.96 / 2.96 | 2.49 / 2.49 / 2.49 |
| plain_seedmean | 2.30 / 2.30 / 2.97 | 1.84 / 1.84 / 2.07 | 1.46 / 1.46 / 1.46 | 3.14 / 3.14 / 3.14 | 1.56 / 1.56 / 1.56 | 2.13 / 2.13 / 2.13 |
| steps1_seedmean | 8.25 / 8.25 / 8.38 | 2.73 / 2.73 / 2.92 | 8.42 / 8.42 / 8.42 | 8.08 / 8.08 / 8.08 | 2.96 / 2.96 / 2.96 | 2.50 / 2.50 / 2.50 |
| mean8_seedmean | 2.64 / 2.64 / 3.09 | 1.46 / 1.46 / 1.74 | 2.07 / 2.07 / 2.07 | 3.21 / 3.21 / 3.21 | 1.81 / 1.81 / 1.81 | 1.11 / 1.11 / 1.11 |

Mean bias vector vs recorded (x, y, z mm, world): release_block1: zero1 [5.132, -2.449, 4.649], m128 [1.089, 0.587, -0.616]; release_block2: zero1 [-2.669, -2.537, -1.006], m128 [-2.203, 0.351, -0.856]; grasp_block1: zero1 [2.116, -2.524, -3.872], m128 [1.048, -0.241, -1.119]; grasp_block2: zero1 [1.28, -0.242, -3.693], m128 [-0.215, 0.551, -0.373]

| events (fraction of windows) | release | grasp | all |
|---|---|---|---|
| zero1 identical to m128 | 1.000 | 1.000 | 1.000 |
| zero1 same kinds as m128 | 1.000 | 1.000 | 1.000 |
| zero1 within +-1 step of m128 | 1.000 | 1.000 | 1.000 |
| steps1 mean identical to m128 | 1.000 | 1.000 | 1.000 |
| plain seed identical to m128 (mean over seeds) | 0.750 | 0.750 | 0.750 |
| mean8 seed identical to m128 | 1.000 | 1.000 | 1.000 |
| steps1 seed identical to m128 | 1.000 | 1.000 | 1.000 |
| zero1 identical to recorded | 0.000 | 1.000 | 0.500 |
| m128 identical to recorded | 0.000 | 1.000 | 0.500 |
| plain identical to recorded | 0.250 | 0.750 | 0.500 |
| m128 has the event in the chunk | 1.000 | 1.000 | 1.000 |
| zero1 has the event in the chunk | 1.000 | 1.000 | 1.000 |
