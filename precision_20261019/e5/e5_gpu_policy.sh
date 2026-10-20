# e5_gpu_policy.sh -- sourced (". e5_gpu_policy.sh", POSIX sh) by run_serve_eval6.sh, smoke_serve_v6.sh and
# run_offline_gate.sh. GPU policy for E5 GPU work from 2026-10-19 18:15 UTC (AGENTS.md, 2026-10-19 supplementary
# approval item 3, evening supplement: GPU7 headroom goes to E5, e2hc is not touched; GPU5 hosts an official endpoint):
#   GPU5      refused: official evaluation endpoint since 18:15 UTC (gpu5.lock is no longer used by E5).
#   GPU6      refused: production endpoint.
#   GPU2      refused: may be used by another project.
#   GPU7      E5 work next to the production e2hc endpoint (never touched): MEM_FRACTION <= 0.22, free memory
#             >= 30 GiB and >= MEM x total + 1 GiB, exclusive flock on evaluation/precision_20261019/gpu7.lock.
#   GPU4      only with E5_ALLOW_GPU=4 (the main session assigns it), evaluation/precision_20261019/GPU4_OPEN present
#             and no compute process on GPU4; exclusive flock on gpu4.lock.
#   GPU0/1/3  only with E5_ALLOW_GPU=<gpu> and no compute process (MT v2 main training); no lock file exists for them.
# Lock files are never created here: a missing gpu7.lock / gpu4.lock is a refusal (nothing is written outside e5/).
# Test hooks, honoured only with E5_DRY_RUN=1 or E5_DRY_RUN=exec (see run_serve_eval6.sh): E5_TEST_FREE_MIB (pretend free MiB), E5_TEST_LOCK_DIR (directory of
# the lock files), E5_TEST_BUSY=1 (pretend a compute process runs on the GPU).

E5_PRECISION=/nvme4/tower-challenge-training/evaluation/precision_20261019

e5_test_mode() {   # test hooks only in dry-run (1) or exec-test (exec) mode
  case "${E5_DRY_RUN:-0}" in 1|exec) return 0;; esac
  return 1
}

# usage: e5_gpu_check GPU MEM_FRACTION
# Success (0): sets E5_GPU_LOCK to the lock file path, or to 'none' (GPU0/1/3). Refusal: one 'REFUSED ...' line on
# stderr and return 3 (policy) or 2 (bad argument).
e5_gpu_check() {
  _g=$1; _m=$2; _minfree=0; _idle=0; E5_GPU_LOCK=
  _lockdir=$E5_PRECISION
  if e5_test_mode && [ -n "${E5_TEST_LOCK_DIR:-}" ]; then _lockdir=$E5_TEST_LOCK_DIR; fi
  case "$_m" in ''|*[!0-9.]*) echo "REFUSED bad MEM_FRACTION '$_m'" >&2; return 2;; esac
  awk -v m="$_m" 'BEGIN{exit !(m > 0 && m <= 0.9)}' || { echo "REFUSED MEM_FRACTION $_m outside (0, 0.9]" >&2; return 2; }
  case "$_g" in
    5) echo "REFUSED GPU5: official evaluation endpoint since 2026-10-19 18:15 UTC" >&2; return 3;;
    6) echo "REFUSED GPU6: production endpoint" >&2; return 3;;
    2) echo "REFUSED GPU2: may be used by another project" >&2; return 3;;
    7) awk -v m="$_m" 'BEGIN{exit !(m <= 0.22)}' || { echo "REFUSED GPU7: MEM_FRACTION $_m > 0.22 (headroom next to the production e2hc endpoint)" >&2; return 3; }
       _minfree=30720; E5_GPU_LOCK=$_lockdir/gpu7.lock;;
    4) [ "${E5_ALLOW_GPU:-}" = 4 ] || { echo "REFUSED GPU4: export E5_ALLOW_GPU=4 only when the main session assigns GPU4 to E5" >&2; return 3; }
       [ -e "$E5_PRECISION/GPU4_OPEN" ] || { echo "REFUSED GPU4: $E5_PRECISION/GPU4_OPEN does not exist" >&2; return 3; }
       _idle=1; E5_GPU_LOCK=$_lockdir/gpu4.lock;;
    0|1|3) [ "${E5_ALLOW_GPU:-}" = "$_g" ] || { echo "REFUSED GPU$_g: MT v2 main training (export E5_ALLOW_GPU=$_g only once the main session frees it)" >&2; return 3; }
       _idle=1; E5_GPU_LOCK=none;;
    *) echo "REFUSED bad GPU '$_g'" >&2; return 2;;
  esac
  if [ "$E5_GPU_LOCK" != none ] && [ ! -e "$E5_GPU_LOCK" ]; then
    echo "REFUSED GPU$_g: lock file $E5_GPU_LOCK does not exist (not created by E5)" >&2; return 3
  fi
  if [ $_idle = 1 ]; then
    if e5_test_mode && [ -n "${E5_TEST_BUSY:-}" ]; then
      _busy=$E5_TEST_BUSY
    else
      _uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$_g") || { echo "REFUSED GPU$_g: nvidia-smi failed" >&2; return 3; }
      _busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$_uuid")
    fi
    [ "$_busy" = 0 ] || { echo "REFUSED GPU$_g: busy (compute process present)" >&2; return 3; }
  fi
  _total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i "$_g") || { echo "REFUSED GPU$_g: nvidia-smi failed" >&2; return 3; }
  if e5_test_mode && [ -n "${E5_TEST_FREE_MIB:-}" ]; then
    _free=$E5_TEST_FREE_MIB
  else
    _free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$_g") || { echo "REFUSED GPU$_g: nvidia-smi failed" >&2; return 3; }
  fi
  _need=$(awk -v m="$_m" -v t="$_total" -v f="$_minfree" 'BEGIN{n = m * t + 1024; if (f > n) n = f; printf "%d", n}')
  [ "$_free" -ge "$_need" ] || { echo "REFUSED GPU$_g: ${_free} MiB free, needs ${_need} MiB" >&2; return 3; }
  echo "GPU_CHECK_OK GPU$_g mem_fraction=$_m free_mib=$_free need_mib=$_need lock=$E5_GPU_LOCK" >&2
  return 0
}

# usage: e5_lock_probe LOCKFILE -> 0 if the exclusive lock is free right now (taken and released at once), 3 if held.
e5_lock_probe() {
  [ "$1" = none ] && return 0
  flock -n "$1" true || { echo "REFUSED lock busy: $1" >&2; return 3; }
}
