<!-- source: https://challenge.tower-benchmark.com/docs/websocket/ | fetched 2026-10-15T03:27:24.205Z -->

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

```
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

- Server: metadata

- Worker: reset → Server: reset_ack

- Worker: infer → Server: infer_result

- Repeat infer until the episode ends
