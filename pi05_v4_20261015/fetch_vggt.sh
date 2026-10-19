#!/bin/bash
# E3 (2026-10-15): fetch the frozen VGGT teacher used by sf_vggt_features.py. Run it ONLY after the user has approved this
# download and the weight licence:
#   weights  facebook/VGGT-1B, revision 860abec7937da0a4c03c41d3c269c366e82abdf9, file model.safetensors,
#            5,026,367,224 bytes, sha256 f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e,
#            licence CC BY-NC 4.0 (non-commercial); safetensors = no pickle code on load
#   code     facebookresearch/vggt at commit a288dd0f14786c93483e45524328726ab7b1b4ce (GitHub tarball), VGGT License
# The server's HTTP proxy (127.0.0.1:7890) is set on these command lines only; caches stay on /nvme4
# (HF_HOME=/nvme4/tower-challenge-training/comparison_mt/tmp/hf_home, TMPDIR=evaluation/pi05_v4_20261015/tmp).
# Idempotent: a verified file is not downloaded again. Exit 0 only when both are present and verified.
set -euo pipefail
ROOT=/nvme4/tower-challenge-training
V=$ROOT/evaluation/pi05_v4_20261015
TP=$V/third_party
COMMIT=a288dd0f14786c93483e45524328726ab7b1b4ce
REV=860abec7937da0a4c03c41d3c269c366e82abdf9
SHA=f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e
BYTES=5026367224
CODE=$TP/vggt_${COMMIT:0:7}
WDIR=$TP/VGGT-1B_${REV:0:7}
PY=$ROOT/comparison/vendor/openpi/.venv/bin/python
PROXY=http://127.0.0.1:7890
mkdir -p "$TP" "$V/tmp" "$V/logs" "$ROOT/comparison_mt/tmp/hf_home"
log(){ echo "$(date -u +%FT%TZ) fetch_vggt: $*"; }

free=$(df --output=avail -B1 "$ROOT" | tail -1)
if [ ! -f "$WDIR/VERIFIED.json" ] && [ "$free" -lt $((BYTES + 20 * 1024 * 1024 * 1024)) ]; then
  log "not enough free disk on /nvme4 ($free bytes)"; exit 5
fi

if [ ! -f "$CODE/vggt/models/aggregator.py" ]; then
  tmpd=$(mktemp -d "$V/tmp/vggt_code.XXXXXX")
  log "downloading code tarball at $COMMIT"
  env HTTPS_PROXY=$PROXY HTTP_PROXY=$PROXY https_proxy=$PROXY http_proxy=$PROXY \
    curl -fsSL --retry 3 --max-time 900 -o "$tmpd/vggt.tar.gz" "https://codeload.github.com/facebookresearch/vggt/tar.gz/$COMMIT"
  (cd "$tmpd" && sha256sum vggt.tar.gz) > "$TP/vggt_${COMMIT:0:7}.tar.gz.sha256"
  mkdir "$tmpd/x"
  tar -xzf "$tmpd/vggt.tar.gz" -C "$tmpd/x" --no-same-owner --no-same-permissions
  top=$(ls "$tmpd/x")
  [ "$top" = "vggt-$COMMIT" ] || { log "unexpected archive layout: $top"; exit 1; }
  [ -f "$tmpd/x/$top/vggt/models/aggregator.py" ] || { log "aggregator.py missing in archive"; exit 1; }
  mv "$tmpd/x/$top" "$CODE"
  rm -rf "$tmpd"
  log "code ready: $CODE ($(cat "$TP/vggt_${COMMIT:0:7}.tar.gz.sha256"))"
fi

if [ ! -f "$WDIR/VERIFIED.json" ]; then
  log "downloading weights $REV/model.safetensors ($BYTES bytes)"
  env HTTPS_PROXY=$PROXY HTTP_PROXY=$PROXY https_proxy=$PROXY http_proxy=$PROXY NO_PROXY=localhost,127.0.0.1 \
    HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HOME=$ROOT/comparison_mt/tmp/hf_home TMPDIR=$V/tmp \
    "$PY" -I -c 'import sys; from huggingface_hub import hf_hub_download; print(hf_hub_download("facebook/VGGT-1B", "model.safetensors", revision=sys.argv[1], local_dir=sys.argv[2]))' "$REV" "$WDIR"
  size=$(stat -c %s "$WDIR/model.safetensors")
  [ "$size" = "$BYTES" ] || { log "size mismatch: $size"; exit 1; }
  got=$(sha256sum "$WDIR/model.safetensors" | cut -d' ' -f1)
  [ "$got" = "$SHA" ] || { log "sha256 mismatch: $got"; exit 1; }
  printf '{"repo": "facebook/VGGT-1B", "revision": "%s", "file": "model.safetensors", "bytes": %s, "sha256": "%s", "verified": "%s", "licence": "CC BY-NC 4.0"}\n' \
    "$REV" "$size" "$got" "$(date -u +%FT%TZ)" > "$WDIR/VERIFIED.json"
  log "weights verified: $WDIR/model.safetensors"
fi
log "ok"
