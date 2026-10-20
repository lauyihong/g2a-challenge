#!/bin/bash
# Sequential smoke runs (2026-10-20 09:57Z): final dryrun (mean8, sample; bf16), test-only fake checkpoint (mean8 bf16), dryrun fp32-amp (mean8).
cd /nvme4/tower-challenge-training/molmoact2_20261020/serve
GPU=4 PORT=9391 MODES="mean8 sample" DTYPE=bf16 TAG=dry2_20261020T0957Z SERVE=--dryrun bash /nvme4/tower-challenge-training/molmoact2_20261020/serve/smoke_serve_molmo.sh
GPU=4 PORT=9391 MODES="mean8" DTYPE=bf16 TAG=fake1_20261020T0957Z SERVE="--checkpoint /nvme4/tower-challenge-training/molmoact2_20261020/tmp/servetest_fakeckpt_20261020" PREFIX=servetest-fakeckpt bash /nvme4/tower-challenge-training/molmoact2_20261020/serve/smoke_serve_molmo.sh
GPU=4 PORT=9391 MODES="mean8" DTYPE=fp32-amp TAG=dryamp_20261020T0957Z SERVE=--dryrun bash /nvme4/tower-challenge-training/molmoact2_20261020/serve/smoke_serve_molmo.sh
echo CHAIN_DONE $(date -u +%FT%TZ)
