<!-- source: https://challenge.tower-benchmark.com/docs/actions/ | fetched 2026-10-15T03:27:24.205Z -->

# Return absolute joint actions

Return finite, little-endian `float32[H,16]`, with `1 ≤ H ≤ track["max_chunk_actions"]`. Each row contains:

```
[left_j1, left_j2, left_j3, left_j4, left_j5, left_j6, left_j7,
 left_gripper_full_width_m,
 back_j1, back_j2, back_j3, back_j4, back_j5, back_j6, back_j7,
 back_gripper_full_width_m]
```

Joint targets are absolute radians; gripper targets are full opening widths in metres. Decode model-specific delta, normalized or end-effector outputs in your adapter before returning these 16 values. Every value must lie within the release’s `action_lower` and `action_upper` bounds.

```
from tower_protocol import sample_seed

identity = {key: request[key] for key in (
    "protocol", "session_id", "trial_id", "request_id", "policy_id"
)}
await websocket.send(pack({
    **identity,
    "type": "infer_result",
    "plugin": "my-model-adapter",
    "plugin_version": "1",
    "base_seed": base_seed,
    "seed_scheme": "tower-seed-stream-v1",
    "sample_index": sample_index,
    "sample_seed": sample_seed(base_seed, sample_index),
    "actions": actions.astype("<f4"),
    "dt_s": track["action_dt_s"],
}))
sample_index += 1
```

`plugin` and `plugin_version` must match metadata. `dt_s` must match the released control period; `sample_index` increases once per inference call, regardless of chunk length. Invalid chunks fail validation before execution.

## Control rate

Choose 10 Hz or 30 Hz when starting an evaluation and download the matching `track.json`. Each action row is applied for that file's `action_dt_s`: `0.1` seconds at 10 Hz, or exactly `1 / 30` seconds at 30 Hz. Use the value from the file in both `action_spec["dt_s"]` and every inference response. Do not round it to `0.0333` or label a 10 Hz trajectory as 30 Hz.

The simulator advances by one 30 Hz tick per action at 30 Hz, and three ticks per action at 10 Hz. It pauses simulated time while waiting for inference. A 30 Hz control rate therefore does not require an Internet response every 33 milliseconds. The released inference and episode wall-clock timeouts still apply.

The chunk limit remains 16 actions. A full chunk covers 1.6 simulated seconds at 10 Hz or about 0.533 seconds at 30 Hz, so a full 30 Hz episode needs about three times as many inference calls. Robustness releases use the same ten scene cases and 210-second simulation budget at both rates.
