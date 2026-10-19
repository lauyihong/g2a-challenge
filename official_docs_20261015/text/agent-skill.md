<!-- source: https://challenge.tower-benchmark.com/docs/agent-skill/ | fetched 2026-10-15T03:27:24.205Z -->

# Adapt your model with a coding agent

The TOWER policy adapter skill guides your coding agent to connect existing
model inference to `tower-infer-v1`. It includes the Python reference server,
binary codec, and WebSocket contract. Your model continues to run on your machine.

## Install the skill

The Python starter kit (../downloads/tower-policy-example.zip) includes the skill at
`.agents/skills/tower-policy-adapter/SKILL.md`. Keep the hidden `.agents` directory
when extracting it into your model project.

You can also download the standalone skill (../downloads/tower-policy-adapter.zip).
Extract it and place the `tower-policy-adapter` folder in your project's
`.agents/skills/` directory for agents that discover skills there. For other
coding agents, ask them to read the extracted `SKILL.md` directly; it links to
the bundled contract and server assets.

## Give the agent your inference entry point

Save the selected public release as `track.json`, as described in
Getting started (../getting-started/). Provide the model's inference code,
checkpoint path, preprocessing configuration, and normalization statistics.

Use a prompt like this, replacing the paths with your own:

```
Use the tower-policy-adapter skill at
.agents/skills/tower-policy-adapter/SKILL.md.

Adapt inference in ./my_model/infer.py using checkpoint ./checkpoints/model
and the selected TOWER release ./track.json. Read the model configuration
and normalization statistics to establish its camera, state, and action mapping.
Implement a real model adapter using the bundled WebSocket server and codec.
Test it locally, including resets, seed handling, and concurrent connections.
Provide the launch command and test results. Keep the endpoint local for now.
```

The skill asks the agent to resolve camera correspondence, action units, and
gripper semantics from your model configuration. If these details are absent,
provide them so the adapter preserves the behavior of your trained model.

## Connect the adapted server

After local validation, follow Getting started (../getting-started/) to obtain a
public `wss://` URL and run Check endpoint. Qualification validates the wire
interface; evaluation measures task performance with the loaded model.
