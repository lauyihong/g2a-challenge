"""Adversarial review: recompute serve_v6 artifact identities from the manifests and check current file hashes."""
import json, hashlib, pathlib
B = pathlib.Path("/nvme4/tower-challenge-training")
S = B / "evaluation/precision_20261019/e5/serve"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()
ent = {}
for mode in ("sample10", "zero1", "mean8"):
    m = json.loads((S / f"e5smoke-{mode}_manifest.json").read_text())
    e = m["artifacts"]
    ident = "sha256:" + hashlib.sha256(json.dumps(e, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    stale = [x["path"] for x in e if not x["path"].startswith("inference_setting:") and sha(B / x["path"]) != x["sha256"]]
    paths = [x["path"] for x in e]
    ent[mode] = {x["path"]: x["sha256"] for x in e}
    print(mode, "identity_recomputed_ok", ident == m["artifact_identity"], "stale_files", stale, "n", len(e),
          "has_mode", "inference_setting:inference_mode" in paths, "has_hold", "inference_setting:done_hold_steps" in paths,
          "has_cam", "inference_setting:camera_transforms" in paths, m["plugin"], m["plugin_version"], m["seed_mode"], m["done_hold_steps"])
    print("  code entries:", [p for p in paths if p.endswith(".py")])
diff = {k for k in ent["sample10"] if ent["sample10"][k] != ent["zero1"].get(k)} | (set(ent["zero1"]) ^ set(ent["sample10"]))
print("entries differing sample10 vs zero1:", sorted(diff))
