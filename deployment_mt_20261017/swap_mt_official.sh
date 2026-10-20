#!/bin/sh
# Replace tower-mt-camfix (local six-variant TEST track) with tower-task123-mt-camfix: the same model (pi05mt_t123_s42_20261015
# step 30000), checkpoint argument, GPU5, port 127.0.0.1:9260 and artifact identity, now served with the official Task1-3
# 10 Hz track (tower-sim-all 20261010-v2-ood, downloaded by the user 2026-10-19) under a new key and policy id.
# Localhost only: no gateway, route, tunnel or private-sheet change.
#
# usage (root, on the server): sh swap_mt_official.sh
#   1. waits (up to 4 h) for evaluation/precision_20261019/gpu5.lock, the lock the precision jobs take before using GPU5:
#      serve_mt.py refuses to start unless GPU5 is idle, so no GPU5 job of another session may start during the swap;
#   2. stops before any change unless: track sha256 is the downloaded one, the new unit is not already active, the only
#      compute process on GPU5 is the old unit's MainPID, and no client is connected to 9260;
#   3. archives the old unit definition, stops it, waits for GPU5 idle, starts the new unit, waits for READY_LOCALHOST and
#      checks the new frozen manifest (policy id, identity, official track sha);
#   4. on any failure after the stop: restores the old unit with its exact arguments (rollback).
# The lock is released when this script exits; the services are started by systemd and do not inherit it.
# Output lines go to swap_mt_official.out next to this script; the last line is SWAP_DONE, NOT_CHANGED, ROLLED_BACK or FAILED.
set -u
B=/nvme4/tower-challenge-training
D=$B/deployment/task_mt_20261017
OUT=$D/swap_mt_official.out
TRACK=$D/official_track_task123_10hz.json
TRACK_SHA=4ef1c2adee97662630a05e23ec20628c81f35ca68d078c9792384bee28c7af3c
OLD=tower-mt-camfix
NEW=tower-task123-mt-camfix
KEY=pi05-mtc
POLICY=task123-pi05-MT30000-camfix-v1
IDENTITY=sha256:2539cf13a4d1fe1b1b0228d393287bcde6f343b540f76b1947869086b0c63ff7
GPU=5
PORT=9260
LOCK=$B/evaluation/precision_20261019/gpu5.lock
ARCHIVE=$B/evaluation/pi05_v4_20261015/tmp/stopped_units_20261017.txt
OLD_DESC='Task1-3 multitask pi05 camfix server (localhost only; local six-variant test track)'
OLD_ARGS="5 pi05-mtc-local task123-pi05-MT30000-camfix-local-v1 9260 .40 $D/test_track_task123_local.json best"
NEW_DESC='Frozen Task1-3 multitask pi05 MT30000 camfix model (official Task1-3 10 Hz track) for manual official evaluation'
NEW_ARGS="$GPU $KEY $POLICY $PORT .40 $TRACK best"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT"; }
uuid5() { nvidia-smi --query-gpu=uuid --format=csv,noheader -i $GPU; }
gpu5_pids() { nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', *' -v u="$(uuid5)" '$1==u {print $2}'; }
gpu5_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $GPU | tr -d ' '; }
wait_idle() {   # serve_mt.py's own rule: no compute process and < 1 GiB used
    i=0
    while [ $i -lt 60 ]; do
        [ -z "$(gpu5_pids)" ] && [ "$(gpu5_used)" -lt 1024 ] && return 0
        i=$((i + 1)); sleep 2
    done
    return 1
}
wait_ready() {  # $1 unit, $2 log, $3 byte offset of the log before the start
    i=0
    while [ $i -lt 450 ]; do
        tail -c +$(($3 + 1)) "$2" 2>/dev/null | grep -q '^READY_LOCALHOST' && return 0
        [ "$(systemctl show -p NRestarts --value "$1")" != 0 ] && return 1
        [ "$(systemctl show -p ActiveState --value "$1")" = failed ] && return 1
        i=$((i + 1)); sleep 2
    done
    return 1
}
size() { [ -f "$1" ] && wc -c < "$1" || echo 0; }
rollback() {
    say "rollback: $*"
    systemctl stop $NEW 2>/dev/null; systemctl reset-failed $NEW 2>/dev/null
    wait_idle || { say "FAILED rollback: GPU5 not idle ($(gpu5_used) MiB, pids $(gpu5_pids)); $OLD not restarted"; exit 3; }
    off=$(size $D/pi05-mtc-local.log)
    systemctl reset-failed $OLD 2>/dev/null
    systemd-run --unit $OLD --description "$OLD_DESC" -p Restart=on-failure -p RestartSec=15s /bin/sh $D/run_serve_mt.sh $OLD_ARGS >/dev/null 2>&1
    if wait_ready $OLD $D/pi05-mtc-local.log "$off"; then
        say "ROLLED_BACK $OLD is serving again (local test track); nothing else changed"; exit 2
    fi
    say "FAILED rollback: $OLD did not become ready; see $D/pi05-mtc-local.log"; exit 3
}

[ "$(sha256sum "$TRACK" | cut -d' ' -f1)" = "$TRACK_SHA" ] || { say "NOT_CHANGED track sha256 differs"; exit 1; }
systemctl is-active --quiet $NEW && { say "NOT_CHANGED $NEW is already active"; exit 1; }
systemctl is-active --quiet $OLD || { say "NOT_CHANGED $OLD is not active"; exit 1; }
exec 9>>"$LOCK"
say "waiting for $LOCK"
flock -w 14400 9 || { say "NOT_CHANGED gpu5.lock not acquired in 4 h"; exit 1; }
say "lock acquired"
OLDPID=$(systemctl show -p MainPID --value $OLD)
others=$(gpu5_pids | grep -vx "$OLDPID")
[ -z "$others" ] || { say "NOT_CHANGED other compute processes on GPU5: $(echo $others)"; exit 1; }
est=$(ss -H -tn state established "( sport = :$PORT )" | wc -l)
[ "$est" -eq 0 ] || { say "NOT_CHANGED $est client(s) connected to $PORT"; exit 1; }

{ echo; echo "## $(date -u +%FT%TZ) $OLD stopped by deployment/task_mt_20261017/swap_mt_official.sh (replaced by $NEW)"; systemctl cat $OLD; } >> "$ARCHIVE"
say "stopping $OLD (pid $OLDPID)"
systemctl stop $OLD
wait_idle || rollback "GPU5 not idle after stopping $OLD ($(gpu5_used) MiB, pids $(gpu5_pids))"
off=$(size $D/$KEY.log)
systemctl reset-failed $NEW 2>/dev/null
systemd-run --unit $NEW --description "$NEW_DESC" -p Restart=on-failure -p RestartSec=15s /bin/sh $D/run_serve_mt.sh $NEW_ARGS >/dev/null 2>&1 \
    || rollback "systemd-run $NEW failed"
say "started $NEW, waiting for READY_LOCALHOST"
wait_ready $NEW $D/$KEY.log "$off" || rollback "$NEW not ready (see $D/$KEY.log)"
check=$(python3 - "$D/${KEY}_manifest.json" "$POLICY" "$IDENTITY" "$TRACK_SHA" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
bad = [k for k, want in [('policy_id', sys.argv[2]), ('artifact_identity', sys.argv[3]), ('track_sha256', sys.argv[4]),
                         ('track_official', True), ('checkpoint_step', 30000)] if m.get(k) != want]
print('OK' if not bad else 'BAD ' + ','.join(bad))
EOF
)
[ "$check" = OK ] || rollback "manifest check: $check"
say "SWAP_DONE $NEW serving $POLICY on 127.0.0.1:$PORT (GPU$GPU, $(gpu5_used) MiB), identity ${IDENTITY%${IDENTITY#sha256:????????????????}}...; releasing gpu5.lock"
