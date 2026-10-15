"""Local-only manifest/CLI/privacy audit. Never print private values or use network."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import socket
from unittest.mock import patch

import tower_submit as app


HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / "raw_site" / "MANIFEST.json").read_text(encoding="utf8"))
for row in manifest:
    content = (HERE / "raw_site" / row["file"]).read_bytes()
    assert hashlib.sha256(content).hexdigest() == row["sha256"], "Static resource digest mismatch"
api_gets = [row for row in manifest if "/api/v1/" in row["url"]]
assert len(api_gets) == 1 and api_gets[0]["url"].endswith("/auth/captcha")
print(f"Manifest verified: {len(manifest)} records; public API GETs: {len(api_gets)}")

# Read the already existing private sheet only in memory; no contents are printed.
models = app.load_models()
assert "act" in models, "Expected route absent (no URL displayed)"
secrets = set()
for urls in models.values():
    for url in urls:
        secrets.add(url)
        secrets.add(url.rsplit("/", 1)[-1])
commands = [["save-endpoint", "--model", "act", "--name", "Automation audit"],
            ["check", "--endpoint", "fixture-endpoint", "--wait"],
            ["queue", "--endpoint", "fixture-endpoint", "--precheck", "--model", "act"],
            ["retry", "--run", "fixture-run"]]
with patch.dict(app.os.environ, {"TOWER_SESSION_COOKIE": "", "TOWER_IDEMPOTENCY_KEY": ""}), \
     patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")), \
     patch.object(app.urllib.request, "build_opener", side_effect=AssertionError("Network forbidden")), \
     patch.object(app.subprocess, "run", side_effect=AssertionError("Subprocess forbidden")):
    for command in (None, "whoami", "endpoints", "save-endpoint", "check", "queue", "runs", "retry", "result", "watch"):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                app.main(([command] if command else []) + ["--help"])
            except SystemExit as exit_status:
                assert exit_status.code == 0, "CLI help failed"
            else:
                raise AssertionError("CLI help did not exit normally")
    print("CLI --help verified: main parser and all 9 subcommands")
    for command in commands:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = app.main(command)
        assert rc == 0, "Offline CLI audit failed"
        assert all(secret not in output.getvalue() for secret in secrets), "Output privacy check failed"
        print(f"Offline dry-run verified: {command[0]} (no network/subprocess; output redacted)")

names = ["tower_submit.py", "README.md", "API_NOTES.md", "fetch_public.mjs", "probe_public.mjs",
         "test_tower_submit.py", "audit_delivery.py", "SELF_TEST.md"]
files = [HERE / name for name in names if (HERE / name).exists()] + list((HERE / "raw_site").iterdir())
for path in files:
    data = path.read_bytes()
    for secret in secrets:
        assert secret.encode() not in data, "Deliverable privacy check failed (value suppressed)"
print(f"Private-sheet URL/suffix audit passed for {len(files)} deliverable files; no private values emitted")
