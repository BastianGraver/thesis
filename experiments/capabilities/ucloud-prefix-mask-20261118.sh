#!/usr/bin/env bash
# Prefix-mask check (exploratory, decisions-log 2026-11-18): ARC-Challenge, 200 test questions, three arms
# (masked / causal / patched) on base Mimir v1.5 and GRPO-DFM264 seed 42 checkpoint 40. One GPU, about 15 min.
# Needs the drive that holds models/grpo-dfm264-s42 (the preflight stops if it is missing).
#   nohup env PYTHONUNBUFFERED=1 bash ucloud-prefix-mask-20261118.sh > /work/prefix-mask.log 2>&1 &
set -euo pipefail
PY=/work/thesis_work/venv-grpo/bin/python
C=/work/code/experiments/capabilities
CK=/work/thesis_work/models/grpo-dfm264-s42/trainer/checkpoint-40
export CUDA_VISIBLE_DEVICES=0

echo "[$(date -u +%T)] preflight"
ls $CK/config.json > /dev/null
$PY -c "import datasets, torch, transformers; print('transformers', transformers.__version__, '| datasets', datasets.__version__, '| torch', torch.__version__)"
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | drive $(df -h /work/thesis_work | tail -1 | awk '{print $1}')"

echo "[$(date -u +%T)] base"
$PY $C/prefix_mask.py --probe --tag base-521b40b3
echo "[$(date -u +%T)] GRPO-DFM264 s42 checkpoint 40"
$PY $C/prefix_mask.py --probe --tag grpo-dfm264-s42-ckpt40 --model $CK
echo "[$(date -u +%T)] all done: download data/capabilities/ and /work/prefix-mask.log"
