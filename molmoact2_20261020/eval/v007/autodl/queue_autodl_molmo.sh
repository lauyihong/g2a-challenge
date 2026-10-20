#!/bin/bash
# queue_autodl_molmo.sh -- v007 round for the FINAL MolmoAct2-E1 checkpoint, AutoDL side (2026-10-20). Local replica
# only; NOT an official score. Prepared by the molmo_eval task (modelled on precision_20261019/e6aux_v007/
# queue_autodl_e6aux.sh, same job runner, slot and yield rules); installed and launched only by the main session:
#   install: /root/autodl-tmp/tower_sim/precision_20261019/molmo_v007/{queue_autodl_molmo.sh,greeting_probe_molmo.py}
#   check:   cd /root/autodl-tmp/tower_sim/precision_20261019/molmo_v007 && QUEUE_DRY_RUN=1 bash queue_autodl_molmo.sh
#   start:   cd /root/autodl-tmp/tower_sim/precision_20261019/molmo_v007 && \
#            setsid nohup bash queue_autodl_molmo.sh > logs/queue_stdout.log 2>&1 < /dev/null &
#
# Order (explicit, via state files; every wait is bounded):
#   1. Writes state/QUEUED (time + predecessor list), then waits (<= 48 h, 120 s polls) until EVERY marker in AFTER
#      exists. Default AFTER (space-separated absolute paths):
#        /root/autodl-tmp/tower_sim/precision_20261019/e6aux_v007/state/CHAIN2_DONE    (end of the E6/AUX queue)
#      If the MT2 v007 chain is queued before this one, start with AFTER="<E6/AUX CHAIN2_DONE> <MT2 final marker>".
#      A chain queued after this one waits for molmo_v007/state/CHAIN_DONE (written at the very end of this queue).
#   2. Writes state/PREDECESSORS_DONE. The Aliyun queue (eval/v007/queue_aliyun_molmo.sh) polls for it, then starts the
#      reverse tunnel (here 127.0.0.1:18818 -> Aliyun 9391) and serve_molmo (mean8, DTYPE, hold 100).
#   3. Waits (<= 12 h, 60 s polls) for the matching greeting on 18818 (greeting_probe_molmo.py: policy_id, plugin,
#      plugin_version 1-mean8-<DTYPE>-hold100, inference_mode, serve_dtype, done-hold, dryrun False, seed_mode).
#   4. Chain (tags fixed by the task):
#        dev_MOLMO_mean8_s42                          pose dev set, 21 scenes, seed 42 (run_dev_v007_v2.py via isaac_run.sh)
#        cl_MOLMO_mean8_official_s0 / _s42 / _s43     v007 nominal validation scenes (7), seeds 0 / 42 / 43
#   5. Writes state/CHAIN_DONE (the Aliyun queue then stops its server and tunnel).
# Rules kept here (unchanged from the E6/AUX queue):
# - v007 code, scenes and configs and the frozen dev-set runner are used unmodified; they only create their own
#   v007/results/<tag>, devset/results/<tag>, devset/runs/<tag>.json. Refuses to start if any tag exists; each tag is
#   re-checked right before its job. A start-up segfault (rc 139, no summary yet) is retried once as <tag>_try2.
# - Before every job the endpoint greeting is verified (greeting only, no reset/infer).
# - At most 2 Isaac processes of this queue; with any foreign GPU compute / Isaac process at most 1 of ours runs and
#   new launches wait; with 2 or more foreign processes nothing new starts. Other people's processes are never
#   touched; running jobs of ours are not killed.
# - Per-job timeouts: nominal 10800 s (mean8 MolmoAct2 is ~1 s per request on H20: ~4x E1's policy time), dev 21600 s.
# QUEUE_DRY_RUN=1: runs the pre-checks (tags, dev-runner --dry-run, probe and python present, predecessor markers)
#   and prints the plan to stdout; creates no file or directory and starts nothing.
set -u
W=/root/autodl-tmp/tower_sim
V=$W/v007
DEV=$W/precision_20261019/devset
Q=$W/precision_20261019/molmo_v007
PY=/root/autodl-tmp/envs/isaacsim51/bin/python
ST=$Q/state
LOG=$Q/logs/queue.log
QPID=$$
HOLD=100
DTYPE=${DTYPE:-fp32-amp}
CKSTEP=${CKSTEP:-006000}
AFTER=${AFTER:-$W/precision_20261019/e6aux_v007/state/CHAIN2_DONE}
DRY=${QUEUE_DRY_RUN:-0}
C_PORT=18818; C_MODE=mean8
C_ID=eval-molmo-E1-$CKSTEP-$(printf '%s' "$DTYPE" | tr -d '-')-hold$HOLD-camfix-$C_MODE
C_JOBS="D:dev_MOLMO_mean8_s42:42 N:cl_MOLMO_mean8_official_s0:0 N:cl_MOLMO_mean8_official_s42:42 N:cl_MOLMO_mean8_official_s43:43"
NOM_TIMEOUT=10800; DEV_TIMEOUT=21600

if [ "$DRY" = 1 ]; then
  log(){ echo "$(date -u +%FT%TZ) DRY $*"; }
else
  mkdir -p "$Q/logs" "$ST"
  log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
  exec 8>>"$ST/queue.lock"
  flock -n 8 || { log "REFUSED: another queue instance holds $ST/queue.lock"; exit 3; }
fi
case "$DTYPE" in fp32-amp|bf16|fp32) ;; *) log "REFUSED DTYPE=$DTYPE"; exit 2;; esac
case "$CKSTEP" in [0-9][0-9][0-9][0-9][0-9][0-9]) ;; *) log "REFUSED CKSTEP=$CKSTEP"; exit 2;; esac

nom_exists(){ [ -e "$V/results/$1" ]; }
dev_exists(){ [ -e "$DEV/results/$1" ] || [ -e "$DEV/runs/$1.json" ]; }
nom_episodes(){ "$PY" -I -B -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$V/results/$1/summary.json" 2>/dev/null || echo 0; }
dev_status(){ "$PY" -I -B -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("status"), "code_pinned=%s" % d.get("closed_loop_code_matches_pinned"))' "$DEV/runs/$1.json" 2>/dev/null || echo "no-run-record"; }

LAST_GREETING=
wait_greeting(){ # port policy_id mode tries(60 s apart) -> 0 when the greeting matches
  local i out rc
  for i in $(seq 1 "$4"); do
    out=$("$PY" -I -B "$Q/greeting_probe_molmo.py" --port "$1" --policy-id "$2" --mode "$3" --dtype "$DTYPE" --hold "$HOLD" 2>&1); rc=$?
    out=$(printf '%s\n' "$out" | tail -n 1 | cut -c1-400)
    if [ $rc -eq 0 ]; then LAST_GREETING=$out; return 0; fi
    [ $((i % 15)) -eq 1 ] && log "greeting on $1 not ready ($i/$4): $out"
    [ "$i" -lt "$4" ] && sleep 60
  done
  log "greeting on $1 FAILED after $4 tries: $out"; return 1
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

run_nominal(){ # tag seed port policy_id gpu  (runs in a background subshell)
  local tag=$1 seed=$2 port=$3 id=$4 gpu=$5 cores attempt rc t
  case "$gpu" in 0) cores=0-11;; 1) cores=12-23;; *) log "$tag bad gpu '$gpu'"; return 2;; esac
  t=$tag
  for attempt in 1 2; do
    if nom_exists "$t"; then log "$t REFUSED: v007/results/$t exists"; return 3; fi
    log "$t START gpu=$gpu cores=$cores seed=$seed port=$port"
    ( cd "$V" && PYTHONDONTWRITEBYTECODE=1 exec timeout "$NOM_TIMEOUT" taskset -c "$cores" nice -n 19 "$PY" closed_loop_v007.py \
        --port "$port" --expected-policy-id "$id" --episodes validation --seed "$seed" --image-orientation official \
        --gpu "$gpu" --tag "$t" --video ) > "$Q/logs/$t.log" 2>&1 < /dev/null
    rc=$?
    log "$t END rc=$rc episodes=$(nom_episodes "$t")/7 aggregate=$([ -e "$V/results/$t/aggregate.json" ] && echo yes || echo no)"
    if [ $rc -eq 139 ] && [ "$attempt" -eq 1 ] && [ ! -e "$V/results/$t/summary.json" ]; then
      log "$t start-up segfault before any result; one retry as ${tag}_try2"; t=${tag}_try2; sleep 30; continue
    fi
    return $rc
  done
}

run_dev(){ # tag seed port policy_id  (runs in a background subshell)
  local tag=$1 seed=$2 port=$3 id=$4 t=$1 rc k segv=0
  for k in $(seq 1 14); do
    if dev_exists "$t"; then log "$t REFUSED: dev tag exists"; return 3; fi
    echo "$t" > "$ST/dev_current"
    log "$t START via isaac_run.sh (21 scenes, seed $seed, port $port, launch $k)"
    ( cd "$DEV" && exec ./isaac_run.sh "$Q/logs/$t.log" "$DEV_TIMEOUT" run_dev_v007_v2.py --tag "$t" --scenes all --port "$port" \
        --expected-policy-id "$id" --seed "$seed" --video ) > /dev/null 2>&1 < /dev/null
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
run_chain(){ # port policy_id mode jobs...
  local port=$1 id=$2 mode=$3; shift 3
  local pend=("$@") SP=("" "") SK=("" "") SG=("" "") it k j rc now last=0 allowed running prevF=-1 idx x kind rest tag seed gpu busy
  log "chain BEGIN mode=$mode dtype=$DTYPE port=$port policy_id=$id jobs=[$*]"
  for it in $(seq 1 3600); do                       # 30 s ticks, bounded at 30 h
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
      if ! wait_greeting "$port" "$id" "$mode" 20; then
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
        run_dev "$tag" "$seed" "$port" "$id" &
        SP[$k]=$!; SK[$k]="D:$tag"; SG[$k]=
        log "chain slot$k launched $tag (dev, pid ${SP[$k]})"
      else
        busy=""; for j in 0 1; do
          [ -n "${SP[$j]}" ] || continue
          if [ -n "${SG[$j]}" ]; then busy="$busy ${SG[$j]}"; else busy="$busy $(dev_gpu)"; fi
        done
        gpu=$(pick_gpu "$busy")
        run_nominal "$tag" "$seed" "$port" "$id" "$gpu" &
        SP[$k]=$!; SK[$k]="N:$tag"; SG[$k]=$gpu
        log "chain slot$k launched $tag (seed $seed, GPU$gpu, avoiding '$busy', pid ${SP[$k]})"
      fi
      last=$now
    fi
    sleep 30
  done
  log "chain TIMEOUT after 30 h; waiting for our running jobs (each has its own timeout); not run: ${pend[*]}"
  wait
  return 1
}

# ---------------------------------------------------------------- pre-checks
log "queue START pid=$QPID host=$(hostname) dtype=$DTYPE ckstep=$CKSTEP policy_id=$C_ID port=$C_PORT after=[$AFTER]"
bad=0
[ -x "$PY" ] || { log "REFUSED: $PY missing"; bad=1; }
[ -f "$Q/greeting_probe_molmo.py" ] || { log "REFUSED: $Q/greeting_probe_molmo.py missing"; bad=1; }
for m in $AFTER; do case "$m" in /*) ;; *) log "REFUSED: predecessor marker '$m' is not an absolute path"; bad=1;; esac; done
for x in $C_JOBS; do
  kind=${x%%:*}; rest=${x#*:}; tag=${rest%%:*}
  if [ "$kind" = N ]; then nom_exists "$tag" && { log "REFUSED: v007/results/$tag exists"; bad=1; }
  else dev_exists "$tag" && { log "REFUSED: dev tag $tag exists"; bad=1; }; fi
  case "$x" in D:*) seed=${rest##*:}
    out=$(cd "$DEV" && "$PY" -I -B run_dev_v007_v2.py --dry-run --tag "$tag" --scenes all --port "$C_PORT" \
          --expected-policy-id "$C_ID" --seed "$seed" --video 2>&1); rc=$?
    log "dev dry-run $tag rc=$rc: $(printf '%s\n' "$out" | tail -n 1 | cut -c1-160)"
    [ $rc -eq 0 ] || bad=1;;
  esac
done
for f in PREDECESSORS_DONE CHAIN_DONE; do [ -e "$ST/$f" ] && { log "REFUSED: state/$f already exists"; bad=1; }; done
for m in $AFTER; do log "predecessor $m: $([ -e "$m" ] && echo "present ($(head -c 120 "$m"))" || echo absent)"; done
[ $bad -eq 0 ] || { log "queue REFUSED at pre-checks; nothing started"; exit 3; }
if [ "$DRY" = 1 ]; then log "DRY_RUN_OK jobs=[$C_JOBS] (nothing written, nothing started)"; exit 0; fi

# ---------------------------------------------------------------- 1. predecessors
echo "QUEUED $(date -u +%FT%TZ) pid=$QPID after=[$AFTER] policy_id=$C_ID" > "$ST/QUEUED"
ok=0
for i in $(seq 1 1440); do                                    # <= 48 h, 120 s polls
  miss=""; for m in $AFTER; do [ -e "$m" ] || miss="$miss $m"; done
  if [ -z "$miss" ]; then ok=1; break; fi
  [ $((i % 30)) -eq 1 ] && log "waiting for predecessors (poll $i/1440):$miss"
  sleep 120
done
if [ $ok -ne 1 ]; then
  echo "CHAIN_DONE $(date -u +%FT%TZ) status=8 predecessors_timeout" > "$ST/CHAIN_DONE"
  log "predecessors not done within 48 h; wrote CHAIN_DONE (status 8); nothing started"; exit 1
fi
for m in $AFTER; do log "predecessor done: $m: $(head -c 160 "$m")"; done
echo "PREDECESSORS_DONE $(date -u +%FT%TZ) after=[$AFTER]" > "$ST/PREDECESSORS_DONE"
log "wrote state/PREDECESSORS_DONE; waiting <= 12 h for the $C_MODE $DTYPE endpoint on $C_PORT"

# ---------------------------------------------------------------- 2-4. greeting, chain, done
if wait_greeting "$C_PORT" "$C_ID" "$C_MODE" 720; then
  log "greeting: $LAST_GREETING"
  run_chain "$C_PORT" "$C_ID" "$C_MODE" $C_JOBS; s=$?
else
  s=9; log "chain ABORT: no matching greeting within 12 h"
fi
echo "CHAIN_DONE $(date -u +%FT%TZ) status=$s aborted=$ABORTED" > "$ST/CHAIN_DONE"
log "wrote state/CHAIN_DONE (status $s, aborted $ABORTED); queue END"
