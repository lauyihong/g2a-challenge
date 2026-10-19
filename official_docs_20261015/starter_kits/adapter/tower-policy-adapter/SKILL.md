---
name: tower-policy-adapter
description: Adapt an existing model inference implementation to the TOWER Challenge tower-infer-v1 WebSocket interface and validate its observation, action, reset, and seed mapping locally.
---

# TOWER policy adapter

Build a working adapter around the participant's existing inference code and
checkpoint. Preserve their model framework, preprocessing, and inference behavior.

## Contract and starting point

Read [references/contract.md](references/contract.md) before editing the adapter.
It contains the maintained public WebSocket contract. The selected `track.json`
supplies exact camera shapes, action bounds, chunk limit, control period, and
timeouts; use the participant's selected release rather than inventing defaults.
If it is missing, ask for that public release while inspecting the model code.

The `assets/` directory contains a standalone reference server, NumPy MessagePack
helpers, and pinned wire dependencies. Reuse an existing starter-kit copy, or copy
these files into an adapter directory in the participant's project. Merge the
wire dependencies with the model's environment; keep its required versions and
resolve conflicts explicitly. The default `hold_policy` is only an interface
example. Replace it with real checkpoint inference before reporting an adaptation
as complete.

## Establish the model mapping

Inspect the inference entry point, checkpoint configuration, normalization
statistics, and training-time input/output conventions. Establish:

- Camera name mapping, RGB preprocessing, resizing, layout, and value range.
- State vector order and units, including any model-specific derived state.
- Text input: map each request's `observation["instruction"]` to the model's prompt.
- Action representation, arm/joint order, gripper convention, normalization, and
  chunk timing.
- Episode caches, recurrent state, and the model's sampling API.

Resolve missing mappings from the participant's code/configuration or ask for the
specific missing information. Do not guess a camera correspondence, pad a state
vector to fit a model, or treat end-effector outputs as joint positions.

## Implement the inference boundary

The reference hook is:

```python
def predict(observation, *, prompt: str, seed: int):
    # Run the loaded model and return physical absolute joint targets.
    # Result: little-endian numpy float32[H, 16].
    ...
```

Load weights once. Map observations into the existing model's input format, run
inference, then decode its outputs into the wire action representation:

```text
left joints 1..7 (radians), left full gripper width (metres),
back joints 1..7 (radians), back full gripper width (metres)
```

Read images by name. The wire arrays are RGB `[height, width, 3]`; the video
player's display transform does not change these arrays. Apply only the model's
documented preprocessing. Keep `instruction` as the wire field even if the model
calls its text input `prompt`.

Undo output normalization using the checkpoint's statistics. For delta actions,
use the model's documented reference state and chunk accumulation semantics. For
end-effector outputs, use the participant's robot-specific kinematics/controller
to obtain absolute joint targets. Convert gripper commands to full opening widths
in metres. Check finite values, `[H,16]`, `1 <= H <= max_chunk_actions`, and the
release bounds. Do not hide a mapping error through arbitrary clipping. Return
contiguous `<f4` arrays and the released `action_dt_s`; do not change the release
to fit model output.

## Preserve the WebSocket lifecycle

Reuse `pack`, `unpack`, `sample_seed`, `observation_spec`, and `action_spec` from
`tower_protocol.py`; do not replace the binary NumPy codec with JSON.
Keep identity echoes and seed counters as implemented in the reference server.
Set `policy_id`, the actual checkpoint's `sha256:` identity, plugin name/version,
and seed mode consistently in metadata and responses. The reference's placeholder
identity and `hold-example` plugin must be replaced for the real adapter.

The reference hook is stateless. For a stateful model, create a separate adapter
instance for each connection and clear its temporal buffers, cached actions, and
episode state **before** sending `reset_ack`. Another reset can arrive on the same
connection. Share immutable weights, not mutable episode state.

Use the supplied `sample_seed(base_seed, sample_index)` for stochastic inference.
It is an unsigned 64-bit seed; if a model API has a narrower range, document the
deterministic mapping at that boundary while echoing the original seed on the
wire. Prefer per-session generators. If the model relies on process-global RNG or
non-thread-safe inference, serialize the seed-setting and inference together.
Use `deterministic` metadata only when inference is deterministic. Increment the
sample index once per inference call, independent of the action chunk length.

## Validate and hand over

Run the adapted server on loopback first. Use a binary WebSocket client with the
packaged codec and release spec helpers to exercise real inference:

- Metadata agrees with the selected release and loaded checkpoint.
- Reset, two successive inference calls, and a second reset on the same connection
  echo the correct IDs, counters, and seeds; episode state is cleared.
- Distinct task instructions reach the model, named cameras and state are mapped
  correctly, and decoded actions have the intended physical meaning.
- Two simultaneous connections have independent episode state and random streams.
- Chunks satisfy the dtype, bounds, timing, and length contract within the released
  inference timeout. Include malformed/unsupported model outputs in local tests.

Synthetic observations check the interface, not task performance. When available,
also compare the adapter's decoded actions on representative observations with the
original inference path. Use a fixture only as a smoke test when real weights or
model dependencies are unavailable, and identify which path was actually tested.

Provide the adapter files, input/output mapping, launch command, and test results.
Keep it local unless the participant requests exposing the endpoint. When they
choose to connect it, direct them to [Getting started](https://challenge.tower-benchmark.com/docs/getting-started/)
and the challenge's **Check endpoint** flow; a local test does not submit an
evaluation.
