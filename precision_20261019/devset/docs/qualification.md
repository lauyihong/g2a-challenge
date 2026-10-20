<!-- source: https://challenge.tower-benchmark.com/docs/qualification/ | fetched 2026-10-15T03:27:24.205Z -->

# Check before submitting

Check endpoint connects from the evaluation worker and validates metadata, reset acknowledgements and inference responses for each selected variant. It performs two fresh resets and probes with synthetic zero-valued RGB images and joint positions inside the published bounds.

Queued means the check is waiting for a free worker or another interface check
from your team to finish. Checking means a worker is running it. Checks can
run during an evaluation, including on the same endpoint, using separate
WebSocket sessions. Keep reset state, seeds, and counters independent per session.

Each team can have up to six queued or running evaluation submissions. Evaluations
run one at a time per team; additional submissions wait in the queue. Episodes
within the active evaluation can run concurrently on up to eight workers. Your
model server must support independent WebSocket sessions, with separate reset
state, sampling counters, and action buffers. A check can add another session.

Keep the model ready to infer when `ready` is true. Reset and inference must each complete within `track["inference_timeout_s"]`. The worker does not replay a timed-out inference call.

Tasks 1–3 use a 210-second simulation budget per episode. Robustness releases run ten episodes per task: one nominal and nine randomized cases. Real elapsed-time limits are separately configured by `episode_wall_timeout_s`. Each episode receives its own policy seed and trial identity. Qualification checks the model interface; the evaluation scene cases are described in Task prompts (../task-prompts/).

For a rejected connection, check the advertised checkpoint identity, exact observation/action specs, echoed IDs, seed counters, action dtype, physical bounds and `dt_s`.

## Logs and interrupted episodes

Open View failure details to read the recorded diagnostic log or download it
for support. Logs include the attempt timing and, when captured, the failure
stage, simulated progress, completed inference count, and WebSocket close event.
Log timestamps use UTC. A connection loss alone does not identify which server
or network component closed it.

After restoring the original model endpoint, use Retry failed episodes in
Your runs → Evaluations to resume an interrupted evaluation. Completed
episodes keep their accepted scores, including scored unsuccessful episodes. Retried episodes retain the
original model identity, evaluation release, control rate, and case seeds.
The button becomes available after the stopped workers release their leases and
while compatible workers for the original release remain available.

Qualification is specific to the selected task and control rate. If you switch between 10 Hz and 30 Hz, load the matching `track.json` in your model adapter and run Check endpoint again before queuing that evaluation.

## Connection closes during evaluation

An `endpoint_disconnected` failure means the WebSocket closed before a complete
model response arrived. Check your model-server and tunnel logs at the reported
failure time, keep both processes running throughout evaluation, and rerun
Check endpoint before submitting again.

For Python servers using `websockets.serve`, set `ping_timeout=None` while leaving
keepalive pings enabled. This prevents its default 20-second heartbeat deadline
from closing a busy image exchange. The evaluation worker still enforces the
selected release's inference timeout. The downloadable example includes this
setting. See WebSocket keepalive (https://websockets.readthedocs.io/en/stable/topics/keepalive.html).

Return to challenge → (/)
