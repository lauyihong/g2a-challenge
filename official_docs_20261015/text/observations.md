<!-- source: https://challenge.tower-benchmark.com/docs/observations/ | fetched 2026-10-15T03:27:24.205Z -->

# Inference request and observations

Every request carries the identity envelope below. Echo these five identity fields unchanged in the response.

```
{
    "protocol": "tower-infer-v1",
    "type": "infer",
    "session_id": "connection-uuid",
    "trial_id": "episode-uuid",
    "request_id": "request-uuid",
    "policy_id": "my-policy",
    "observation": {
        "schema": "tower-challenge-observation-v1",
        "step_index": 0,
        "sim_time_s": 0.0,
        "task_variant": "task2-3_cross_tower_transfer_3",
        "instruction": "Use both arms cooperatively to transfer the cross-shaped Jenga tower to the designated target position.",
        "joint_positions": joint_positions,  # numpy float32 [2, 7]
        "gripper_widths_m": gripper_widths,  # numpy float32 [2]
        "images": images,                  # camera ID → numpy uint8 [H, W, 3]
    },
}
```

Examples use Python dictionaries and NumPy arrays; transmit them with `pack()`.

Field |
Meaning |

`joint_positions` |
Absolute angles in radians. Row 0: left arm; row 1: back arm. Seven joints per arm, in released robot order. |

`gripper_widths_m` |
Full opening widths in metres, left then back. |

`images` |
RGB images keyed by camera name. Use the release’s exact `[height, width]`; consume arrays as delivered. |

`step_index` |
Control actions already executed, not the inference-call index. |

`sim_time_s` |
Simulation time at this observation. |

The current camera names are `left_back_camera`, `right_front_camera`, `left_wrist_camera` and `back_wrist_camera`. Read images by name, not dictionary order. The result player's upright display transform is separate from the image arrays delivered to the model.

Official Task4/5 observations match the JPEG orientation in the pinned public dataset. Consume the delivered arrays and decoded dataset JPEGs directly, without adding a rotation. Both wrist views retain their original orientation. Apply any transformation needed by your own checkpoint inside its model adapter.
