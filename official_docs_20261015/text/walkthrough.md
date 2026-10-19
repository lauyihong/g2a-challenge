<!-- source: https://challenge.tower-benchmark.com/docs/walkthrough/ | fetched 2026-10-15T03:27:24.205Z -->

# From registration to your first result

Follow the video from creating an account to opening a completed evaluation. You can pause at any step and follow along in your own workspace.

  Download the walkthrough video (../assets/walkthrough/tower-challenge-walkthrough.mp4)

Download the video (../assets/walkthrough/tower-challenge-walkthrough.mp4)
Create your account → (/register)

The video uses an example team and illustrative results. Waiting for qualification and evaluation is shortened for the demonstration. English guidance appears on screen; English and Simplified Chinese captions are also available in the player.

## Create your account

Choose Create an account, enter your team name and email, and choose a password with at least 12 characters. Confirm the password, select Create account, and complete the security verification when prompted. Registration signs you into your workspace.

## Choose a task and start your policy server

Under Connect your model, choose the evaluation task and control rate. Select Download track.json and load that file in your policy adapter. Choose 30 Hz if your model produces 30 Hz actions; 10 Hz is the default.

Start your policy server and make its WebSocket endpoint publicly reachable. Use a `wss://` URL. The participant setup guide (../getting-started/) includes the Python starter kit and Cloudflare Tunnel commands; the coding agent skill (../agent-skill/) helps adapt your model to the interface.

Keep both the model server and any tunnel running while your evaluation is queued and throughout the run. The example URL shown in the video is a placeholder; use your own endpoint.

## Save your model

Enter a Model name and Model URL, then select Save model. Wait while the button says Saving model….

When saving succeeds, your model is automatically selected in Registered endpoint, and a confirmation tells you the next step. Saving a model does not start an evaluation.

If saving fails, read the error beside the form, correct the issue, and save again. If no endpoint is registered, the selector stays disabled and asks you to save a model first.

## Check your endpoint

Select Check endpoint in Start an evaluation. The platform checks whether your model implements the required interface for the selected task and control rate.

Queued means the check is waiting for capacity; checking means it is in progress. Keep your server available and wait for Qualification: passed. Passing enables Queue evaluation. If the check fails, open View failure details and follow the recorded guidance before checking again.

Changing the task or control rate requires a check for that selection. More details are in Endpoint qualification (../qualification/).

## Queue and follow the evaluation

Select Queue evaluation. Your run appears in Your runs → Evaluations, with its status and episode progress. The page updates automatically as the run moves from queued to running to evaluated.

Each selected task runs ten episodes with up to 210 seconds of simulated time per episode. Selecting all ten tasks runs 100 episodes; selecting Task1–3 runs 60 episodes. All tasks support 10 Hz and 30 Hz, with separate qualification and results. Real elapsed time depends on worker availability, model inference and recording; the demo's shortened waiting time is not an estimate for your run.

## Open the completed result

When the status is evaluated, choose View result. Review TSR, GSR, PSR, LHPR and ODR. Under Episode videos, select an episode and camera to inspect the rollout; video availability can follow artifact processing.

If a run is interrupted, open View failure details to inspect its recorded log. Eligible runs show Retry failed episodes directly in the evaluation row. Accepted episode scores are kept when you retry.

Evaluation and leaderboard publication are separate steps. The organizers review completed results before publication. See Results and videos (../results/) for the metric definitions and publication status.
