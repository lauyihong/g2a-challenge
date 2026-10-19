#!/bin/sh
# Morning wrap-up: protocol self-check of the recommended checkpoint, comparison videos, integrity checks.
B=/nvme4/tower-challenge-training; P=$B/evaluation/pi05_v2_20261013
PI=$B/comparison/vendor/openpi/.venv/bin/python; SIM=$B/evaluation/simulation/.venv/bin/python; F=/usr/local/bin/ffmpeg
RUN=pi05v2_A_long_s42_20261013; CK=final; PORT=9160
cd "$P" || exit 1
mkdir -p videos
export XLA_FLAGS=--xla_gpu_enable_triton_gemm=false HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=2 $PI -u policy_server_v2.py --run $RUN --checkpoint $CK --port $PORT > logs/server_protocol_check.log 2>&1 &
SERVER=$!
# Videos while the model loads. Calibrated environment, scene 40 (frozen model above, A-final below) and a 2x2 of scene 46.
C=closed_loop
$F -hide_banner -loglevel error -y -t 50 -i $C/pi05_full_s42_20261012__best/calibrated/000040/rollout.mp4 -t 50 -i $C/${RUN}__final/calibrated/000040/rollout.mp4 \
  -filter_complex "[0:v][1:v]vstack=inputs=2[v]" -map "[v]" -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart videos/scene40_calibrated_frozen_vs_A_final.mp4
$F -hide_banner -loglevel error -y -t 70 -i $C/${RUN}__final/calibrated/000046/rollout.mp4 -t 70 -i $C/pi05v2_B_robust_s42_20261013__best/calibrated/000046/rollout.mp4 \
  -t 70 -i $C/pi05v2_E_optim_s42_20261013__best/calibrated/000046/rollout.mp4 -t 70 -i $C/pi05v2_C_nostate_s42_20261013__final/calibrated/000046/rollout.mp4 \
  -filter_complex "[0:v]scale=960:408[a];[1:v]scale=960:408[b];[2:v]scale=960:408[c];[3:v]scale=960:408[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]" \
  -map "[v]" -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart videos/scene46_calibrated_A_B_E_C_first70s.mp4
$F -hide_banner -loglevel error -y -ss 44 -i $C/${RUN}__final/calibrated/000040/rollout.mp4 -frames:v 1 -q:v 3 videos/scene40_A_final_end.jpg
n=0
until grep -q READY_LOCALHOST logs/server_protocol_check.log; do sleep 5; n=$((n+1)); if [ $n -gt 120 ] || ! kill -0 $SERVER 2>/dev/null; then break; fi; done
$SIM -u local_protocol_check.py --port $PORT --output candidate_protocol_check.json
kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null
# Integrity: both environments, and the source files the public pi05 service verifies at start-up.
python3 - <<'EOF'
import json, hashlib, subprocess
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
B = '/nvme4/tower-challenge-training'
frozen = json.load(open(B + '/evaluation/policy_only_20261012/PROTOCOL.json'))['environment_files']
cal = {B + '/evaluation/simulation/controller_debug_20261012/calibrated_env.py': '2c0903383487e1a198c7a4d1e625917272360dfab8ee6cef3b10a74070323925',
       B + '/evaluation/simulation/controller_debug_20261012/controller_fit.json': '3dbcff65c94dded20f56d68f3e13ab0bf87d09503bb0d0237576275aa3fe1517'}
manifest = json.load(open(B + '/comparison/current_interface/20261012T175303_422795814/pi05/candidate_manifest.json'))
out = dict(frozen_environment_unchanged=all(sha(f['path']) == f['sha256'] for f in frozen),
           calibrated_environment_unchanged=all(sha(p) == h for p, h in cal.items()),
           public_service_sources_unchanged=all(sha(p) == h for p, h in manifest['sources'].items()),
           tower_services_running=int(subprocess.run("systemctl --no-pager --type=service --state=running | grep -c -i tower", shell=True, capture_output=True, text=True).stdout.strip()),
           gpu_memory_mib=subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.split(),
           disk_free=subprocess.run("df -h /nvme4 | tail -n 1", shell=True, capture_output=True, text=True).stdout.split()[3])
json.dump(out, open(B + '/evaluation/pi05_v2_20261013/final_integrity.json', 'w'), indent=2)
print('INTEGRITY', json.dumps(out))
EOF
ls -la videos
