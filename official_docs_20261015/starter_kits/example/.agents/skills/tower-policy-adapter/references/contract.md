
# Connection and metadata

The worker adds `X-Tower-Task-Variant`, `X-Tower-Track-Version`, and
`X-Tower-Evaluation-Version` headers. `X-Tower-Track-Version` uses the release's
`policy_track_version` when declared, otherwise its `version`. This keeps an
unchanged model interface compatible through evaluation runtime updates.
`X-Tower-Evaluation-Version` always identifies the actual evaluation release.
Use the task header for routing and the published observation/action schemas for
compatibility. Do not reject a connection solely because its evaluation release
number changed; infrastructure updates can retain the same policy interface.

Send a binary metadata message immediately after accepting the connection,
within 10 seconds. Keep independent state for each connection.

```python
from tower_protocol import pack, unpack, observation_spec, action_spec

await websocket.send(pack({
    "protocol": "tower-infer-v1",
    "type": "metadata",
    "ready": True,
    "policy_id": "my-policy",
    "artifact_identity": "sha256:" + checkpoint_sha256,
    "plugin": "my-model-adapter",
    "plugin_version": "1",
    "seed_scheme": "tower-seed-stream-v1",
    "seed_mode": "sample_seed",  # or "deterministic"
    "supports_seed_reset": True,
    "observation_spec": observation_spec(track),
    "action_spec": action_spec(track),
}))
```

`policy_id` is 1–128 letters, digits, underscores, dots or hyphens. The checkpoint identity is `sha256:` followed by 64 lowercase hex characters. Qualification discovers and pins both values. Later connections must advertise the same identity.

Use the spec helpers to match the release exactly: camera IDs, image dimensions, array types, arm order, action representation and time step are part of the contract. Update `plugin_version` when your adapter changes.

1. Server: metadata
2. Worker: reset → Server: reset_ack
3. Worker: infer → Server: infer_result
4. Repeat infer until the episode ends



# Inference request and observations

Every request carries the identity envelope below. Echo these five identity fields unchanged in the response.

```python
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

| Field | Meaning |
| --- | --- |
| `joint_positions` | Absolute angles in radians. Row 0: left arm; row 1: back arm. Seven joints per arm, in released robot order. |
| `gripper_widths_m` | Full opening widths in metres, left then back. |
| `images` | RGB images keyed by camera name. Use the release’s exact `[height, width]`; consume arrays as delivered. |
| `step_index` | Control actions already executed, not the inference-call index. |
| `sim_time_s` | Simulation time at this observation. |

The current camera names are `left_back_camera`, `right_front_camera`, `left_wrist_camera` and `back_wrist_camera`. Read images by name, not dictionary order. The result player's upright display transform is separate from the image arrays delivered to the model.

Official Task4/5 observations match the JPEG orientation in the pinned public dataset. Consume the delivered arrays and decoded dataset JPEGs directly, without adding a rotation. Both wrist views retain their original orientation. Apply any transformation needed by your own checkpoint inside its model adapter.



# Return absolute joint actions

Return finite, little-endian `float32[H,16]`, with `1 ≤ H ≤ track["max_chunk_actions"]`. Each row contains:

```python
[left_j1, left_j2, left_j3, left_j4, left_j5, left_j6, left_j7,
 left_gripper_full_width_m,
 back_j1, back_j2, back_j3, back_j4, back_j5, back_j6, back_j7,
 back_gripper_full_width_m]
```

Joint targets are absolute radians; gripper targets are full opening widths in metres. Decode model-specific delta, normalized or end-effector outputs in your adapter before returning these 16 values. Every value must lie within the release’s `action_lower` and `action_upper` bounds.

```python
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

Choose **10 Hz** or **30 Hz** when starting an evaluation and download the matching `track.json`. Each action row is applied for that file's `action_dt_s`: `0.1` seconds at 10 Hz, or exactly `1 / 30` seconds at 30 Hz. Use the value from the file in both `action_spec["dt_s"]` and every inference response. Do not round it to `0.0333` or label a 10 Hz trajectory as 30 Hz.

The simulator advances by one 30 Hz tick per action at 30 Hz, and three ticks per action at 10 Hz. It pauses simulated time while waiting for inference. A 30 Hz control rate therefore does not require an Internet response every 33 milliseconds. The released inference and episode wall-clock timeouts still apply.

The chunk limit remains 16 actions. A full chunk covers 1.6 simulated seconds at 10 Hz or about 0.533 seconds at 30 Hz, so a full 30 Hz episode needs about three times as many inference calls. Robustness releases use the same ten scene cases and 210-second simulation budget at both rates.



# Reset model state and sampling

Before inference, the worker sends `type: "reset"` with the same five identity fields and an unsigned 32-bit `seed`. Clear temporal buffers and per-episode model state, retain the weights, then acknowledge:

```python
base_seed = request["seed"]
sample_index = 0
await websocket.send(pack({
    **identity,  # copied from this reset request
    "type": "reset_ack",
    "base_seed": base_seed,
    "seed_scheme": "tower-seed-stream-v1",
    "next_sample_index": 0,
}))
```

Derive each call’s sample seed with `sample_seed(base_seed, sample_index)`. The helper takes the first eight bytes of SHA-256 over `b"tower-seed-stream-v1\0" + base_seed.to_bytes(4, "big") + sample_index.to_bytes(8, "big")`, interpreted as an unsigned big-endian integer.

In `sample_seed` mode, use that seed for sampling. In `deterministic` mode, return the same seed fields while inference remains deterministic. A reset can occur again on the same connection. Independent connections must not share mutable episode state.

The reset seed controls model sampling. It does not select or identify an evaluation scene case. Robustness scene settings are frozen independently, and retries retain the same scene configuration.

Releases declaring `policy_seed_mode: "fixed"` use the same reset seed for all ten scene cases. Resubmitting or changing case execution order does not change a case's model sampling seed. Always clear per-episode state on reset, even when the seed repeats. Historical releases without this setting retain their original seed sequence.



# Binary encoding

Use binary MessagePack frames, with a 64 MiB maximum per message. The shared [codec helpers in the starter kit](https://challenge.tower-benchmark.com/docs/downloads/tower-policy-example.zip) implement the array format:

```python
# NumPy arrays use MessagePack extension type 42:
msgpack.ExtType(42, msgpack.packb([
    dtype_string, shape_list, contiguous_array_bytes
], use_bin_type=True))

# Allowed wire dtypes: "|u1", "<f4", "<f8"
# Images use "|u1"; action chunks must use "<f4".
request = unpack(await websocket.recv())
await websocket.send(pack(response))
```

Disable WebSocket compression in the reference setup. Serve raw RGB arrays through the codec; JSON lists, base64 images and JPEG bytes are not the observation format.
