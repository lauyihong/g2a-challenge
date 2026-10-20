---
name: official-camera-orientation-task13
description: "On the official site, Task1–3 static-camera images (left_back, right_front) reach the model rotated 180° relative to the training dataset; every model sent before 2026-10-16 saw them upside down"
metadata:
  node_type: memory
  type: project
  originSessionId: 5d7cefe4-2aed-4081-b311-40031020aa9f
  modified: 2026-10-16T01:36:05.985Z
---

Verified on 2026-10-16. The official Task3-2 evaluation sends `left_back_camera` and `right_front_camera` rotated 180° relative to the training data. The wrist cameras arrive in the same orientation as the training data.

Evidence:
- The training HDF5 root attributes are `schema_version=jenga_nero_hdf5_v8_camera_orientation`, `image_source=isaac_rgb_role_oriented` and `camera_transforms={"left_back":"rotate_180","right_front":"rotate_180","left_wrist":"identity","back_wrist":"identity"}`. All 55 Task3-2 episodes carry the same values, so the dataset JPEGs were stored after rotating the raw Isaac image.
- The official docs say that the original video files and the model-input images keep their original bytes (results.md). They promise dataset orientation only for Task4/5 (observations.md), and they say participants must apply any needed transform in their own adapter.
- Two official recorded videos were compared. The left_back tile correlates 0.06 with the training frames as-is and 0.996 after a 180° rotation. The wrist tiles correlate 0.999 as-is.
- A peer session (v007 replica work, "Isaac环境配置与RL训练") found the same issue first.

**Why it matters:** every official evaluation run before 2026-10-16 (A15000, G15000-hold100, ACT, Y) received a flipped left_back view. This may explain why grasps succeeded but placements failed. The v005/v006 replicas feed images in dataset orientation, so they never showed the problem.

**How to apply:**
- Any Task1–3 endpoint must rotate the static cameras by 180° inside its adapter. Do this only for Task1–3, never for Task4/5.
- The fix is implemented in `deployment/task32_v4_20261016/serve_v4.py` (CamFixCandidate). The rotation setting is part of the artifact identity.
- The fix was tested with `test_camfix_equivalence.py`: serve_v4 on official-orientation images gives bit-identical actions to serve_v3 on dataset-orientation images.
- To test a camfix server in the v006 replica, put the test-only `evaluation/pi05_v4_20261015/serve/rot_proxy.py` in front of it.

Related: [[official-eval-unavailable-use-local-sim]], [[official-sim-config-in-hdf5]], [[rented-sim-server-autodl]]
