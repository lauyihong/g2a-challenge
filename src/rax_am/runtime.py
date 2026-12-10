"""One backend per process; frozen sources remain byte-identical."""
import asyncio
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

from .assets import backend, load_module, sha, verify


def load(root, task):
    original_identity = verify(root, task)
    b = backend(root, task)
    tree = root / "tree"
    old = json.loads((tree / b["manifest"]).read_text())
    track_path = tree / old["track"].removeprefix("/nvme4/tower-challenge-training/")
    if sha(track_path) != old["track_sha256"]:
        raise ValueError("Frozen track SHA256 mismatch")
    track = json.loads(track_path.read_text())
    os.environ["TOWER_TRAINING_ROOT"] = str(tree)
    os.environ["RAXAM_SELECTOR"] = "learned"
    os.environ.pop("RAXAM_MODELS", None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(tree / "closed_loop_20261012"))
    bundle = tree / b["bundle"]
    sys.path.insert(0, str(bundle))
    if task == "t123":
        shim_name, controller_name = "serve_am_t123.py", "controller_am"
    elif task.startswith("t4"):
        shim_name, controller_name = "serve_t4am.py", "policy_t4am"
    else:
        shim_name, controller_name = "serve_raxam_t5.py", "controller_t5"
    shim = load_module("rax_portable_shim", (tree / b["manifest"]).parent.parent / shim_name)
    controller = importlib.import_module(controller_name)
    runner = importlib.import_module("runtime")
    if Path(controller.__file__).resolve().parent != bundle.resolve():
        raise ValueError("Backend module collision; use a separate process per task")
    # The wrapper is a new release identity, never the identity of the official submission.
    artifacts = {p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    identity = "sha256:" + hashlib.sha256(json.dumps(
        dict(original=original_identity, wrapper=artifacts, task=task, track=old["track_sha256"]),
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = dict(old, policy_id=f"rax-am-preview-{task}", artifact_identity=identity,
                    plugin="rax-am-portable", plugin_version="0.1.0-" + identity[7:15],
                    evaluated_backend_identity=original_identity)
    shim.A.PLUGIN, shim.A.VERSION = manifest["plugin"], manifest["plugin_version"]
    shared = shim.ProgramCandidate.build(track, manifest, controller, runner)
    return shim, shared, bundle


def neural_smoke(bundle, task):
    """Real exported networks, synthetic feature vectors; no rollout claim."""
    if task == "t123":
        cls = importlib.import_module("am_core").MLP
    elif task.startswith("t4"):
        cls = importlib.import_module("t4am_feat").NumpyMLP
    else:
        cls = importlib.import_module("am_common").NumpyMLP
    results = []
    model_root = bundle if task == "t123" else bundle / "models"
    for p in sorted(model_root.rglob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            if "W0" in z:
                x = z["x_mu"].copy() if "x_mu" in z else np.zeros(z["W0"].shape[1])
            elif "inp.weight" in z:
                x = z["in_mu"].copy()
            else:
                continue
        y = cls(p)(np.atleast_2d(x))
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite network output: {p.name}")
        results.append(dict(model=p.relative_to(bundle).as_posix(), output_shape=list(y.shape)))
    if not results:
        raise ValueError("No networks exercised")
    return results


async def protocol_smoke(port, shim, candidate):
    from websockets.asyncio.client import connect
    A, track = shim.A, candidate.track
    results = []
    for v in track["variants"]:
        async with connect(f"ws://127.0.0.1:{port}", compression=None, max_size=A.MAX_BYTES) as ws:
            md = A.unpack(await asyncio.wait_for(ws.recv(), 15))
            if md["artifact_identity"] != candidate.manifest["artifact_identity"]:
                raise ValueError("Metadata identity mismatch")
            base = dict(protocol="tower-infer-v1", session_id="release-smoke", policy_id=md["policy_id"])
            obs = dict(schema=track["observation_schema"], step_index=0, sim_time_s=0., task_variant=v["id"],
                       instruction=v["instruction"], joint_positions=np.zeros((2, 7), "<f4"),
                       gripper_widths_m=np.full(2, .05, "<f4"),
                       images={k: np.zeros((*hw, 3), np.uint8) for k, hw in track["cameras"].items()})
            for i in range(2):
                await ws.send(A.pack(dict(base, trial_id=f"t{i}", request_id=f"r{i}", type="reset", seed=42)))
                ack = A.unpack(await asyncio.wait_for(ws.recv(), 15))
                if ack.get("type") != "reset_ack":
                    raise ValueError(f"Reset failed: {ack}")
                await ws.send(A.pack(dict(base, trial_id=f"t{i}", request_id=f"i{i}", type="infer", observation=obs)))
                rep = A.unpack(await asyncio.wait_for(ws.recv(), 60))
                if rep.get("type") != "infer_result":
                    raise ValueError(f"Inference failed: {rep}")
                a = rep["actions"]
                if a.dtype.str != "<f4" or not (a.ndim == 2 and 1 <= len(a) <= 16 and a.shape[1] == 16 and np.isfinite(a).all()):
                    raise ValueError("Invalid action shape/dtype/values")
                if rep["dt_s"] != track["action_dt_s"] or np.any(a < candidate.lo) or np.any(a > candidate.hi):
                    raise ValueError("Action rate/bounds mismatch")
            results.append(dict(variant=v["id"], resets=2, status="PASS"))
    return results


async def run(root, task, port=8000, demo=False, output=None):
    from websockets.asyncio.server import serve
    shim, shared, bundle = load(root, task)

    async def handle(ws):
        candidate = shared.connection()
        # Historical Tap emits only small per-message records. Discard them here.
        with open(os.devnull, "w") as log:
            try:
                await shim.A.handler_factory(candidate)(shim.Tap(ws, "portable", log, candidate))
            finally:
                if candidate.runner is not None:
                    candidate.runner.close()

    async with serve(handle, "127.0.0.1", 0 if demo else port, compression=None,
                     max_size=shim.A.MAX_BYTES, ping_timeout=None) as server:
        actual_port = server.sockets[0].getsockname()[1]
        if not demo:
            print(f"READY ws://127.0.0.1:{actual_port} policy_id={shared.manifest['policy_id']}", flush=True)
            await asyncio.Future()
        else:
            report = dict(task=task, software_status="PASS", simulation="NOT_RUN",
                          checked_at=datetime.now(timezone.utc).isoformat(),
                          platform=platform.platform(), python=platform.python_version(),
                          dependencies={p: version(p) for p in ("numpy", "scipy", "Pillow", "msgpack", "websockets")},
                          identity=shared.manifest["artifact_identity"],
                          evaluated_backend_identity=shared.manifest["evaluated_backend_identity"],
                          observation_keys_read=shared.manifest["observation_keys_read"],
                          neural_forward=neural_smoke(bundle, task),
                          synthetic_protocol=await protocol_smoke(actual_port, shim, shared))
            text = json.dumps(report, indent=2)
            if output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_text(text + "\n", encoding="utf-8")
            print(text)
