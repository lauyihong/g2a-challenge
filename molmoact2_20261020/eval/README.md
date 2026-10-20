# molmoact2_20261020/eval: evaluation preparation for the MolmoAct2-E1 run (2026-10-20)

- Server directory: `/nvme4/tower-challenge-training/molmoact2_20261020/eval/`. The local mirror is this directory.
- Written by the molmo_eval task (Claude subagent).
- Nothing here is a closed-loop or official result.
- No service, unit, tunnel, gateway or route was started by this task. The only GPU jobs were the short parity tests
  on GPU7 headroom, under `evaluation/precision_20261019/gpu7b.lock`.

| path | what |
|---|---|
| `parity_gate.py` | Train-to-serve parity replay. It feeds the 7 validation demos (112 E1 windows) through `serve/serve_molmo.py`'s own `MolmoPredictor`, exactly as the server feeds it. It also checks the server request path (`MolmoCandidate.raw`) and the flow loss. One process handles one (model, dtype). |
| `run_parity_gpu7.sh` | Wrapper for the above. It enforces the GPU7 rules: holds `gpu7b.lock`, needs ≥ 35 GiB free, sets `CUDA_VISIBLE_DEVICES=7`, caps the process at memory fraction 0.40, and applies a 3600 s timeout. |
| `parity_report.py` | Combines the results into the gate verdict. Writes `parity/<step>/parity_report.json` and `parity/<step>/PARITY_REPORT.md`. The criteria are in its docstring. |
| `parity/<step>/` | Results (`<model>_<dtype>.json`, `_preds.npz`), logs and the report, per checkpoint step (002000 = the gate). |
| `PREREG.md` | Pre-registered mechanism metric and adoption rule for MOLMO against E1 mean8. |
| `prereg_verdict.py` | Applies PREREG.md mechanically to a `compare_v007.py` JSON. |
| `v007/run_serve_molmo_eval.sh` | Guarded eval-only launcher for `serve_molmo.py`. Runs on GPU4 after training, or GPU7. Holds `gpu<N>.lock`. `MOLMO_DRY_RUN=1` runs the checks without starting anything. |
| `v007/queue_aliyun_molmo.sh` | Aliyun side of the v007 chain. Waits for the end of training and for AutoDL `PREDECESSORS_DONE`, then starts the tunnel (18816→9391, 18817→9392) and the server, waits for `CHAIN_DONE`, and stops its own units. |
| `v007/autodl/queue_autodl_molmo.sh`, `greeting_probe_molmo.py` | AutoDL side, staged here; the main session installs it on AutoDL. Waits for the predecessor markers, writes `PREDECESSORS_DONE`, runs `dev_MOLMO_mean8_s42` and `cl_MOLMO_mean8_official_s0/_s42/_s43`, then writes `CHAIN_DONE`. |
| `v007/tests/test_greeting_probe.py` | CPU test of the probe against the real `MolmoCandidate.metadata()` greeting. |

## Launch (main session only)

```
# 0. after the final checkpoint exists: parity on 006000 is optional; the gate on 002000 is in parity/002000/; for 006000: bash run_parity_gpu7.sh <run>/checkpoints/006000 ckpt:fp32-amp:flow ckpt:bf16, then parity_report.py --parity-dir parity/006000 --step 6000 --base-dir parity/002000
# 1. AutoDL: install + dry run + start (E6/AUX CHAIN2_DONE is the default predecessor)
ssh -i ~/.ssh/mit_media_tower -p 17157 root@connect.westd.seetacloud.com 'mkdir -p /root/autodl-tmp/tower_sim/precision_20261019/molmo_v007/logs'
scp -P 17157 -i ~/.ssh/mit_media_tower molmoact2_20261020/eval/v007/autodl/queue_autodl_molmo.sh \
    molmoact2_20261020/eval/v007/autodl/greeting_probe_molmo.py \
    root@connect.westd.seetacloud.com:/root/autodl-tmp/tower_sim/precision_20261019/molmo_v007/
ssh ... 'cd /root/autodl-tmp/tower_sim/precision_20261019/molmo_v007 && QUEUE_DRY_RUN=1 DTYPE=fp32-amp bash queue_autodl_molmo.sh'
ssh ... 'cd /root/autodl-tmp/tower_sim/precision_20261019/molmo_v007 && DTYPE=fp32-amp setsid nohup bash queue_autodl_molmo.sh > logs/queue_stdout.log 2>&1 < /dev/null &'
#    if the MT2 chain is queued first:  AFTER="/root/autodl-tmp/tower_sim/precision_20261019/e6aux_v007/state/CHAIN2_DONE <MT2 final marker>" DTYPE=... setsid nohup bash ...
# 2. Aliyun
systemd-run --unit=tower-eval-molmo-queue --collect -p Environment=GPU=4 -p Environment=GPU_FALLBACK=7 -p Environment=DTYPE=fp32-amp \
  -p Environment=CKSTEP=006000 /bin/bash /nvme4/tower-challenge-training/molmoact2_20261020/eval/v007/queue_aliyun_molmo.sh
# 3. results
ssh <AutoDL> '/root/autodl-tmp/envs/isaacsim62/bin/python -I - --cand MOLMO --mech MOLMO=none --print-json' \
  < precision_20261019/analysis/compare_v007.py > compare_MOLMO.out && python3 -I -B molmoact2_20261020/eval/prereg_verdict.py compare_MOLMO.out
```
