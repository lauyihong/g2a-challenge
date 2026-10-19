<!-- source: https://challenge.tower-benchmark.com/docs/reset-seeds/ | fetched 2026-10-15T03:27:24.205Z -->

# Reset model state and sampling

Before inference, the worker sends `type: "reset"` with the same five identity fields and an unsigned 32-bit `seed`. Clear temporal buffers and per-episode model state, retain the weights, then acknowledge:

```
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
