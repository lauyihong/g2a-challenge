#!/bin/bash
# queue_autodl_mt2v007.sh -- v007 Task3-2 round for the MT v2 multi-task model (serve_mt2.py, mean8), AutoDL side.
# Local replica only; NOT an official score. PREPARED 2026-10-20; started only by the main session.
# Modelled on precision_20261019/e6aux_v007/queue_autodl_e6aux.sh (not edited); one chain.
#
# 0. Pre-checks (nothing started on failure): no result tag exists yet; dev-set dry-run of the dev tag passes.
# 1. Waits (bounded, 40 h, 60 s polls) for precision_20261019/e6aux_v007/state/CHAIN2_DONE (the E6/AUX queue is done:
#    this round never overlaps it).
# 2. Waits (bounded, 3 h) for the MT2 greeting on 127.0.0.1:18814 (reverse tunnel to Aliyun serve_mt2.py on 9285,
#    started by queue_aliyun_mt2v007.sh after the same CHAIN2_DONE): greeting_probe_mt2.py checks plugin
#    task123-pi05-mt2-events-camfix 1-mean8, inference_mode mean8, phase_input events, seed_mode, the official Task3-2
#    track sha, and a policy id in ALLOWED_IDS (stage-2 final preferred by the Aliyun side, stage-1 final fallback).
#    The first matching greeting PINS the policy id and artifact identity for the whole chain.
# 3. Chain (official image orientation, --video):
#      dev_MT2_mean8_s42                          pose dev set, 21 scenes, seed 42: run_dev_v007_v2.py via isaac_run.sh
#      cl_MT2_mean8_official_s0 / _s42 / _s43     v007 nominal validation scenes (7), seeds 0 / 42 / 43
# 4. Writes state/MT2_DONE (the Aliyun queue then stops its server and tunnel units).
# Rules kept here (as the E6/AUX queue):
# - v007 code, scenes and configs and the frozen dev-set runner are used unmodified; they only create their own
#   v007/results/<tag>, devset/results/<tag>, devset/runs/<tag>.json. Refuses to start if any tag exists; each tag is
#   re-checked right before its job. A start-up segfault (rc 139, no summary yet) is retried once as <tag>_try2.
# - Before every job the endpoint greeting is re-verified against the pinned policy id and identity.
# - At most 2 Isaac processes of this queue; if any other GPU compute or Isaac process is present (the user's data
#   generation / RL, a peer session), at most 1 of ours runs and new launches wait; with 2 or more foreign processes
#   nothing new starts. Other people's processes are never touched; running jobs of ours are not killed.
# - Every loop is bounded. Logs: mt2_v007_20261020/logs/queue.log and logs/<tag>.log.
# Start (detached; main session only):
#   cd /root/autodl-tmp/tower_sim/mt2_v007_20261020 && setsid nohup bash queue_autodl_mt2v007.sh > logs/queue_stdout.log 2>&1 < /dev/null &
set -u
W=/root/autodl-tmp/tower_sim
V=$W/v007
DEV=$W/precision_20261019/devset
Q=$W/mt2_v007_20261020
E6ST=$W/precision_20261019/e6aux_v007/state
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
LOG=$Q/logs/queue.log
ST=$Q/state
QPID=$$
PORT=18814; MODE=mean8
ALLOWED_IDS=eval-pi05-MT2-s2final-camfix-mean8,eval-pi05-MT2-s1final-camfix-mean8
DRY_ID=eval-pi05-MT2-s2final-camfix-mean8          # dry-run only (the dev runner needs an id string; no connection)
JOBS="D:dev_MT2_mean8_s42:42 N:cl_MT2_mean8_official_s0:0 N:cl_MT2_mean8_official_s42:42 N:cl_MT2_mean8_official_s43:43"
mkdir -p "$Q/logs" "$ST"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

exec 8>>"$ST/queue.lock"
flock -n 8 || { log "REFUSED: another queue instance holds $ST/queue.lock"; exit 3; }

nom_exists(){ [ -e "$V/results/$1" ]; }
dev_exists(){ [ -e "$DEV/results/$1" ] || [ -e "$DEV/runs/$1.json" ]; }
nom_episodes(){ "$PY" -I -B -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$V/results/$1/summary.json" 2>/dev/null || echo 0; }
dev_status(){ "$PY" -I -B -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status"), "code_pinned=%s" % d.get("closed_loop_code_matches_pinned"))' "$DEV/runs/$1.json" 2>/dev/null || echo "no-run-record"; }

PIN_ID=; PIN_IDENT=; LAST_GREETING=
wait_greeting(){ # tries(30 s apart) -> 0 when the greeting matches (and the pin, once set)
  local i out rc pin
  for i in $(seq 1 "$1"); do
    pin=""; [ -n "$PIN_ID" ] && pin="--policy-id $PIN_ID --identity $PIN_IDENT"
    out=$("$PY" -I -B "$Q/greeting_probe_mt2.py" --port "$PORT" --mode "$MODE" --allowed-ids "$ALLOWED_IDS" $pin 2>&1); rc=$?
    if [ $rc -eq 0 ]; then
      LAST_GREETING=$(printf '%s\n' "$out" | grep '^GREETING_OK' | cut -c1-500)
      if [ -z "$PIN_ID" ]; then
        PIN_ID=$(printf '%s\n' "$out" | sed -n 's/^POLICY_ID=\([^ ]*\) IDENTITY=.*/\1/p')
        PIN_IDENT=$(printf '%s\n' "$out" | sed -n 's/^POLICY_ID=[^ ]* IDENTITY=\(.*\)$/\1/p')
        log "pinned policy id $PIN_ID identity $PIN_IDENT"
      fi
      return 0
    fi
    out=$(printf '%s\n' "$out" | tail -n 1 | cut -c1-400)
    [ $((i % 10)) -eq 1 ] && log "greeting on $PORT not ready ($i/$1): $out"
    [ "$i" -lt "$1" ] && sleep 30
  done
  log "greeting on $PORT FAILED after $1 tries: $out"; return 1
}

# Processes. Ours = descendants of this queue (QPID). Isaac-like = argv[0] is python with 'isaac' in the command
# line, or kit. Foreign = max(Isaac-like not ours, GPU compute processes minus our Isaac processes).
is_mine(){ local p=$1 i
  for i in $(seq 1 40); do
    [ "$p" = "$QPID" ] && return 0
    case "$p" in ''|0|1) return 1;; esac
    p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
  done
  return 1
}
isaac_pids(){ ps -eo pid=,args= | awk '{n = split($2, a, "/"); b = a[n]} (b ~ /^python/ && tolower($0) ~ /isaac/) || b == "kit" {print $1}'; }
FOREIGN=0; MINE=0; GPUP=0
counts(){ local p all=0 mine=0 g f1 f2
  for p in $(isaac_pids); do all=$((all + 1)); is_mine "$p" && mine=$((mine + 1)); done
  g=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u | grep -c .)
  f1=$((all - mine)); f2=$((g - mine)); [ $f2 -lt 0 ] && f2=0
  FOREIGN=$f1; [ $f2 -gt $FOREIGN ] && FOREIGN=$f2
  MINE=$mine; GPUP=$g
}
pick_gpu(){ # $1 = GPUs to avoid (space separated) -> least-used other GPU (else least-used overall)
  local avoid=" $1 " best
  best=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -t, -k2 -n |
         while IFS=, read -r i m; do case "$avoid" in *" $i "*) ;; *) echo "$i";; esac; done | head -n 1)
  [ -n "$best" ] || best=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | tr -d ' ' | sort -t, -k2 -n | head -n 1 | cut -d, -f1)
  echo "$best"
}
dev_gpu(){ local t; t=$(cat "$ST/dev_current" 2>/dev/null) || return 0
  grep '^START ' "$Q/logs/$t.log" 2>/dev/null | tail -n 1 | grep -o ' gpu=[0-9]*' | cut -d= -f2; }

run_nominal(){ # tag seed gpu  (runs in a background subshell)
  local tag=$1 seed=$2 gpu=$3 cores attempt rc t
  case "$gpu" in 0) cores=0-11;; 1) cores=12-23;; *) log "$tag bad gpu '$gpu'"; return 2;; esac
  t=$tag
  for attempt in 1 2; do
    if nom_exists "$t"; then log "$t REFUSED: v007/results/$t exists"; return 3; fi
    log "$t START gpu=$gpu cores=$cores seed=$seed port=$PORT id=$PIN_ID"
    ( cd "$V" && PYTHONDONTWRITEBYTECODE=1 exec timeout 7200 taskset -c "$cores" nice -n 19 "$PY" closed_loop_v007.py \
        --port "$PORT" --expected-policy-id "$PIN_ID" --episodes validation --seed "$seed" --image-orientation official \
        --gpu "$gpu" --tag "$t" --video ) > "$Q/logs/$t.log" 2>&1 < /dev/null
    rc=$?
    log "$t END rc=$rc episodes=$(nom_episodes "$t")/7 aggregate=$([ -e "$V/results/$t/aggregate.json" ] && echo yes || echo no)"
    if [ $rc -eq 139 ] && [ "$attempt" -eq 1 ] && [ ! -e "$V/results/$t/summary.json" ]; then
      log "$t start-up segfault before any result; one retry as ${tag}_try2"; t=${tag}_try2; sleep 30; continue
    fi
    return $rc
  done
}

run_dev(){ # tag seed  (runs in a background subshell)
  local tag=$1 seed=$2 t=$1 rc k segv=0
  for k in $(seq 1 14); do
    if dev_exists "$t"; then log "$t REFUSED: dev tag exists"; return 3; fi
    echo "$t" > "$ST/dev_current"
    log "$t START via isaac_run.sh (21 scenes, seed $seed, port $PORT, id $PIN_ID, launch $k)"
    ( cd "$DEV" && exec ./isaac_run.sh "$Q/logs/$t.log" 14400 run_dev_v007_v2.py --tag "$t" --scenes all --port "$PORT" \
        --expected-policy-id "$PIN_ID" --seed "$seed" --video ) > /dev/null 2>&1 < /dev/null
    rc=$?
    log "$t END rc=$rc status=$(dev_status "$t")"
    if { [ $rc -eq 75 ] || [ $rc -eq 76 ]; } && [ ! -e "$DEV/runs/$t.json" ]; then
      log "$t not started by isaac_run.sh (rc $rc: lock timeout / too many GPU processes); retry in 5 min"; sleep 300; continue
    fi
    if [ $rc -eq 139 ] && [ $segv -eq 0 ] && [ ! -e "$DEV/results/$t/summary.json" ]; then
      log "$t start-up segfault before any result; one retry as ${tag}_try2"; segv=1; t=${tag}_try2; sleep 30; continue
    fi
    return $rc
  done
  log "$tag: gave up after 14 bounded launch attempts"; return 1
}

ABORTED=0
run_chain(){ # jobs...
  local pend=("$@") SP=("" "") SK=("" "") SG=("" "") it k j rc now last=0 allowed running prevF=-1 idx x kind rest tag seed gpu busy
  log "chain BEGIN mode=$MODE port=$PORT policy_id=$PIN_ID jobs=[$*]"
  for it in $(seq 1 2880); do                       # 30 s ticks, bounded at 24 h
    for k in 0 1; do
      if [ -n "${SP[$k]}" ] && ! kill -0 "${SP[$k]}" 2>/dev/null; then
        wait "${SP[$k]}"; rc=$?
        log "chain slot$k finished ${SK[$k]} rc=$rc"
        SP[$k]=; SK[$k]=; SG[$k]=
      fi
    done
    running=0; for k in 0 1; do [ -n "${SP[$k]}" ] && running=$((running + 1)); done
    if [ ${#pend[@]} -eq 0 ] && [ $running -eq 0 ]; then log "chain END"; return 0; fi
    counts
    if [ "$FOREIGN" != "$prevF" ]; then log "chain processes: foreign=$FOREIGN ours_isaac=$MINE gpu_compute=$GPUP"; prevF=$FOREIGN; fi
    allowed=2; [ "$FOREIGN" -ge 1 ] && allowed=1; [ "$FOREIGN" -ge 2 ] && allowed=0
    now=$(date +%s)
    if [ ${#pend[@]} -gt 0 ] && [ $running -lt $allowed ] && [ $((now - last)) -ge 120 ]; then
      if ! wait_greeting 40; then
        log "chain ABORT: endpoint greeting failed; not run: ${pend[*]}"; pend=(); ABORTED=1; continue
      fi
      log "chain greeting: $LAST_GREETING"
      idx=0
      if [ $allowed -lt 2 ]; then                       # yield mode: one job at a time, nominal seeds first
        for k in "${!pend[@]}"; do case "${pend[$k]}" in N:*) idx=$k; break;; esac; done
      fi
      x=${pend[$idx]}; pend=("${pend[@]:0:$idx}" "${pend[@]:$((idx + 1))}")
      kind=${x%%:*}; rest=${x#*:}; tag=${rest%%:*}; seed=${rest##*:}
      k=0; [ -n "${SP[0]}" ] && k=1
      if [ "$kind" = D ]; then
        run_dev "$tag" "$seed" &
        SP[$k]=$!; SK[$k]="D:$tag"; SG[$k]=
        log "chain slot$k launched $tag (dev, pid ${SP[$k]})"
      else
        busy=""; for j in 0 1; do
          [ -n "${SP[$j]}" ] || continue
          if [ -n "${SG[$j]}" ]; then busy="$busy ${SG[$j]}"; else busy="$busy $(dev_gpu)"; fi
        done
        gpu=$(pick_gpu "$busy")
        run_nominal "$tag" "$seed" "$gpu" &
        SP[$k]=$!; SK[$k]="N:$tag"; SG[$k]=$gpu
        log "chain slot$k launched $tag (seed $seed, GPU$gpu, avoiding '$busy', pid ${SP[$k]})"
      fi
      last=$now
    fi
    sleep 30
  done
  log "chain TIMEOUT after 24 h; waiting for our running jobs (each has its own timeout); not run: ${pend[*]}"
  wait
  return 1
}

log "queue START pid=$QPID host=$(hostname)"
bad=0
for x in $JOBS; do
  kind=${x%%:*}; rest=${x#*:}; tag=${rest%%:*}; seed=${rest##*:}
  if [ "$kind" = N ]; then
    nom_exists "$tag" && { log "REFUSED: v007/results/$tag exists"; bad=1; }
  else
    dev_exists "$tag" && { log "REFUSED: dev tag $tag exists"; bad=1; }
    out=$(cd "$DEV" && "$PY" -I -B run_dev_v007_v2.py --dry-run --tag "$tag" --scenes all --port "$PORT" \
          --expected-policy-id "$DRY_ID" --seed "$seed" --video 2>&1); rc=$?
    log "dev dry-run $tag rc=$rc: $(printf '%s\n' "$out" | tail -n 1 | cut -c1-120)"
    [ $rc -eq 0 ] || bad=1
  fi
done
[ -e "$ST/MT2_DONE" ] && { log "REFUSED: state/MT2_DONE already exists"; bad=1; }
[ $bad -eq 0 ] || { log "queue REFUSED at pre-checks; nothing started"; exit 3; }

for i in $(seq 1 2400); do                          # <= 40 h
  [ -e "$E6ST/CHAIN2_DONE" ] && break
  [ $((i % 60)) -eq 1 ] && log "waiting for E6/AUX state/CHAIN2_DONE (poll $i/2400)"
  sleep 60
done
if [ ! -e "$E6ST/CHAIN2_DONE" ]; then
  echo "MT2_DONE $(date -u +%FT%TZ) status=8 (E6/AUX CHAIN2_DONE not seen within 40 h; nothing run)" > "$ST/MT2_DONE"
  log "E6/AUX CHAIN2_DONE not seen within 40 h; wrote state/MT2_DONE; queue END"; exit 1
fi
log "E6/AUX done: $(cat "$E6ST/CHAIN2_DONE")"

if wait_greeting 360; then                          # <= 3 h (the Aliyun side waits for GPU7 headroom / its lock)
  log "greeting: $LAST_GREETING"
  run_chain $JOBS; s=$?
else
  s=9; log "chain ABORT: no matching MT2 greeting within 3 h"
fi
echo "MT2_DONE $(date -u +%FT%TZ) status=$s aborted=$ABORTED policy_id=$PIN_ID identity=$PIN_IDENT" > "$ST/MT2_DONE"
log "wrote state/MT2_DONE (status $s, aborted $ABORTED); queue END"
