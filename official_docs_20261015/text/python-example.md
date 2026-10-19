<!-- source: https://challenge.tower-benchmark.com/docs/python-example/ | fetched 2026-10-15T03:27:24.205Z -->

# Python reference server

Download the Python starter kit (../downloads/tower-policy-example.zip), then follow Getting started (../getting-started/).

To adapt an existing model with a coding agent, use the bundled TOWER policy adapter skill (../agent-skill/).

The reference server implements the WebSocket envelope, NumPy MessagePack codec, reset handshake and seed counters. Its default policy holds the current joint positions.

## Model adapter hook

Replace `hold_policy` with a callable accepting:

```
def predict(observation, *, prompt: str, seed: int):
    # prompt is observation["instruction"] for this request.
    # seed is derived from the active reset and inference-call index.
    # Return a numpy array of physical absolute joint16 targets.
    ...
```

The server calls inference in a worker thread. Keep mutable episode state isolated per connection and clear it when handling `reset`. Select the metadata seed mode and plugin identity to match your adapter. The supplied hold policy is stateless.

For models that accept a `prompt` key, populate it from the supplied `prompt` argument. Apply the model’s own camera, state and action conversion at this boundary; return the published joint-action format (../actions/).

## Complete example

```
  1
  2
  3
  4
  5
  6
  7
  8
  9
 10
 11
 12
 13
 14
 15
 16
 17
 18
 19
 20
 21
 22
 23
 24
 25
 26
 27
 28
 29
 30
 31
 32
 33
 34
 35
 36
 37
 38
 39
 40
 41
 42
 43
 44
 45
 46
 47
 48
 49
 50
 51
 52
 53
 54
 55
 56
 57
 58
 59
 60
 61
 62
 63
 64
 65
 66
 67
 68
 69
 70
 71
 72
 73
 74
 75
 76
 77
 78
 79
 80
 81
 82
 83
 84
 85
 86
 87
 88
 89
 90
 91
 92
 93
 94
 95
 96
 97
 98
 99
100
101
102
103
104
105
106
107
108
109
110
111
112
113
114
115
116
117
118
119
120
121
122
123
124
125
126
127
128
129
130
131
132
133
134
135
136
137
138
139
140
141
142
143
144
145
146
147
148
149
150
151
152
153
154
155
156
```

 |
```
"""Reference protocol server. Hold-current-position policy for interface qualification only."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from tower_protocol import action_spec, observation_spec, pack, sample_seed, unpack
from websockets.asyncio.server import serve

def hold_policy(observation, *, prompt, seed):
    """Replace with model inference; prompt is the current observation's instruction."""
    q = np.asarray(observation["joint_positions"], dtype="<f4")
    grip = np.asarray(observation["gripper_widths_m"], dtype="<f4")
    if q.shape != (2, 7) or grip.shape != (2,):
        raise ValueError("invalid_observation")
    return np.concatenate([q[0], grip[:1], q[1], grip[1:]])[None, :].astype("<f4")

def handler_factory(track, policy_id, artifact_identity, predict=hold_policy):
    async def handle(ws):
        await ws.send(
            pack(
                dict(
                    type="metadata",
                    protocol="tower-infer-v1",
                    ready=True,
                    policy_id=policy_id,
                    plugin="hold-example",
                    plugin_version="1",
                    plugin_api_version=1,
                    seed_scheme="tower-seed-stream-v1",
                    seed_mode="deterministic",
                    supports_seed_reset=True,
                    artifact_identity=artifact_identity,
                    observation_spec=observation_spec(track),
                    action_spec=action_spec(track),
                    policy_metadata={},
                    config_metadata={},
                )
            )
        )
        seen = set()
        trials = set()
        session = None
        trial = None
        seed = None
        index = 0
        async for raw in ws:
            r = unpack(raw)
            base = {
                k: r.get(k)
                for k in ("protocol", "session_id", "trial_id", "request_id", "policy_id")
            }
            try:
                if r.get("protocol") != "tower-infer-v1" or r.get("policy_id") != policy_id:
                    raise ValueError("identity_mismatch")
                if r["request_id"] in seen:
                    raise ValueError("duplicate_request")
                seen.add(r["request_id"])
                if session is not None and r["session_id"] != session:
                    raise ValueError("session_mismatch")
                if r["type"] == "reset":
                    if r["trial_id"] in trials:
                        raise ValueError("repeated_trial")
                    seed = r["seed"]
                    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                        raise ValueError("invalid_seed")
                    session = r["session_id"]
                    trial = r["trial_id"]
                    trials.add(trial)
                    index = 0
                    await ws.send(
                        pack(
                            dict(
                                **base,
                                type="reset_ack",
                                base_seed=seed,
                                seed_scheme="tower-seed-stream-v1",
                                next_sample_index=0,
                            )
                        )
                    )
                elif r["type"] == "infer":
                    if trial is None or r["trial_id"] != trial:
                        raise ValueError("reset_required")
                    observation = r["observation"]
                    prompt = observation["instruction"]
                    if not isinstance(prompt, str) or not prompt.strip():
                        raise ValueError("invalid_instruction")
                    actions = await asyncio.to_thread(
                        predict, observation, prompt=prompt, seed=sample_seed(seed, index)
                    )
                    await ws.send(
                        pack(
                            dict(
                                **base,
                                type="infer_result",
                                plugin="hold-example",
                                plugin_version="1",
                                base_seed=seed,
                                sample_index=index,
                                sample_seed=sample_seed(seed, index),
                                seed_scheme="tower-seed-stream-v1",
                                actions=actions,
                                dt_s=track["action_dt_s"],
                                action_metadata={},
                                server_timing={"infer_ms": 0.0},
                            )
                        )
                    )
                    index += 1
                else:
                    raise ValueError("unsupported_request")
            except (ValueError, KeyError) as exc:
                await ws.send(
                    pack(
                        dict(
                            protocol="tower-infer-v1",
                            type="error",
                            request_id=r.get("request_id"),
                            error={"code": str(exc), "message": "Protocol request rejected"},
                        )
                    )
                )
                await ws.close(code=1008)
                return

    return handle

async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9001)
    p.add_argument("--policy-id", default="hold-example")
    p.add_argument("--artifact-identity", default="sha256:" + "c" * 64)
    args = p.parse_args()
    async with serve(
        handler_factory(json.loads(args.track.read_text()), args.policy_id, args.artifact_identity),
        args.host,
        args.port,
        max_size=64 * 1024 * 1024,
        compression=None,
        # The worker enforces the release's inference deadline. Keep pings
        # enabled without closing a busy image exchange after 20 seconds.
        ping_timeout=None,
    ):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
```

 |

## Shared protocol helpers

The implementation in `tower_protocol.py` supplies `pack`, `unpack`, `sample_seed`, `observation_spec` and `action_spec`. Use these helpers with the selected release object to match the evaluator’s wire representation.
