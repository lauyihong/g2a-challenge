<!-- source: https://challenge.tower-benchmark.com/docs/ | fetched 2026-10-15T03:27:24.205Z -->

# Build your TOWER submission

Connect your policy to the TOWER Challenge and evaluate bimanual manipulation in simulation.

Get started (getting-started/)
Watch the walkthrough (walkthrough/)
WebSocket reference (websocket/)

-
Connect a model

Run the Python reference server, connect your model, and qualify an endpoint.

Participant guide (getting-started/)

-
Implement the interface

Exchange observations and actions with the evaluator over `tower-infer-v1`.

WebSocket contract (websocket/)

-
Adapt with a coding agent

Give your agent a portable skill with the contract and Python server assets.

Coding agent skill (agent-skill/)

-
Use the task instruction

Map `observation.instruction` to your model’s text prompt on every request.

Task prompts (task-prompts/)

-
Inspect your evaluation

Understand the reported metrics, browse episode videos, and follow publication.

Results and videos (results/)

## From endpoint to evaluation

- Serve your policy at a WebSocket URL reachable by the evaluation worker.

- Connect it in the challenge application and pass the endpoint check.

- Submit an evaluation, then review the scores and recorded episodes.

Open the challenge application → (/)
