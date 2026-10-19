<!-- source: https://challenge.tower-benchmark.com/docs/getting-started/ | fetched 2026-10-15T03:27:24.205Z -->

# Start with the reference server

If you’re lost, watch the step-by-step walkthrough → (../walkthrough/)

The reference Python server (../python-example/) implements the message exchange with a hold-position policy. Replace `hold_policy` with your model inference.

Download and extract the Python starter kit (../downloads/tower-policy-example.zip). It includes the server, protocol helpers, pinned dependencies, and a coding agent skill (../agent-skill/) for adapting your model. Use Python 3.11 or newer and run these commands from the extracted directory:

```
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python server.py \
  --track track.json --host 127.0.0.1 --port 9001 \
  --policy-id my-policy --artifact-identity sha256:YOUR_CHECKPOINT_SHA256
```

After signing in, choose your evaluation task and Control rate, then click Download track.json. This file supplies the exact camera shapes, action bounds, control period and timeouts for your selection. Replace `YOUR_CHECKPOINT_SHA256` with the actual 64-character lowercase checkpoint digest.

Choose 30 Hz for models trained to produce 30 Hz actions. The default 10 Hz remains available. Start your server with the matching file and run Check endpoint for that selection; qualification at one rate does not qualify the other.

Task4 (Full Tower Pushdown) and Task5 (Tower Insertion), each with two- and three-layer variants, support both 10 Hz and 30 Hz. The all-ten-task selection runs 100 episodes at either rate. Existing Task1–3 endpoints can continue using Task1–3 · six tasks at either rate.

Use the pinned TOWER-SimData release (https://huggingface.co/datasets/tower-benchmark/TOWER-SimData/tree/5ad6adc9eb3d9e268ea8f2e17e6822a3b526fc62) for all ten variants. When downloading with `snapshot_download`, set `revision="5ad6adc9eb3d9e268ea8f2e17e6822a3b526fc62"`.

If you evaluate both rates at the same time, serve each configuration at its own endpoint so queued evaluations keep receiving their qualified action specification.

For official competition evaluation, expose your server through TLS at a public `wss://` URL on port 443, reachable from the evaluation machine. The worker initiates the connection.

## Get a public WSS URL with Cloudflare Tunnel

Cloudflare Tunnel lets the evaluation worker connect to your local policy server through an encrypted WebSocket URL. Your model keeps running on your own machine. A Quick Tunnel (https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) is free and needs no Cloudflare account or domain. Cloudflare supports WebSocket connections (https://developers.cloudflare.com/network/websockets/).

### Install cloudflared

Run these commands on the same machine as your policy server, from the extracted starter-kit directory:

```
# Linux x86_64
curl -fL \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
  -o cloudflared
chmod +x cloudflared
./cloudflared --version
```

For Linux ARM64, replace `cloudflared-linux-amd64` with `cloudflared-linux-arm64`. See installation options (https://developers.cloudflare.com/tunnel/downloads/) for other platforms.

### Start the tunnel

Keep your policy server running at `127.0.0.1:9001` using the command above. In a second terminal on the same machine, run:

```
./cloudflared tunnel --url http://127.0.0.1:9001
```

Cloudflare prints a public address similar to:

```
https://random-words.trycloudflare.com
```

Use the same hostname with `wss://` as your model URL:

```
wss://random-words.trycloudflare.com
```

The public endpoint uses port 443. Keep `:9001` in the local tunnel command; it does not belong in the public URL. If your own server expects a path such as `/tower`, include it in the model URL: `wss://random-words.trycloudflare.com/tower`. The reference server works at the root URL shown above.

### Check your endpoint

Enter the generated `wss://` URL in the challenge interface, save the endpoint, and run Check endpoint. The evaluation worker connects to your server and validates its metadata, reset acknowledgements, and inference responses. Follow Endpoint qualification (../qualification/) if a check fails.

Opening the HTTPS URL in a browser is not an inference test: the policy server exchanges binary WebSocket messages.

### Keep the endpoint available

- Keep both your policy server and cloudflared running while your submission is queued and throughout qualification and evaluation. On a remote machine, use `tmux` or a process supervisor.

- Restarting a Quick Tunnel creates a new URL. Update your endpoint and rerun qualification.

- The URL is publicly reachable. The automated worker cannot complete browser-based login, including Cloudflare's `--allowed-mail` email PIN option.

- Quick Tunnels have no uptime guarantee. For a stable hostname, use a managed Cloudflare Tunnel with your own domain (https://developers.cloudflare.com/tunnel/get-started/). See Quick Tunnel limitations (https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/#limitations).

## Manage registered endpoints

To remove an unused endpoint, select it under Registered endpoint and choose
Unregister endpoint. Past evaluations and results stay available. Wait for
its checks and evaluations to finish, or cancel its evaluations and wait for the
workers to stop, before unregistering. You can then save the endpoint again with
the name you want and run Check endpoint before submitting.
