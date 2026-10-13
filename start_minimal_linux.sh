#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p .local
chmod 700 .local
if [ ! -f .local/api-key ]; then
  .venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))' > .local/api-key
  chmod 600 .local/api-key
fi
export TOWER_API_KEY="$(cat .local/api-key)"
exec .venv/bin/python policy_server/serve_policy.py --host 127.0.0.1 --port 8000
