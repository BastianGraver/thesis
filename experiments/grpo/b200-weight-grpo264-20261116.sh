#!/usr/bin/env bash
# Weight change against base for GRPO-264 (decisions-log 2026-11-16), next to SFT-264 / DPO-264's in data/sft/weight-delta:
# seeds 42-44 at checkpoint 40 (the evaluated models), and the 2026-11-16 retraining's checkpoints 20 / 60 where present
# (the change over training). CPU only (weight_delta.py, base from the Hub at 521b40b3), B200 thesis_work, a few minutes
# per checkpoint. Outputs go where compare_ablations.py reads them.
#   nohup bash b200-weight-grpo264-20261116.sh > /work/weight-grpo264.log 2>&1 &
set -euo pipefail
PY=/work/thesis_work/venv-grpo/bin/python
M=/work/thesis_work/models
OUT=/work/code/data/sft/weight-delta
mkdir -p $OUT
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | CPU | B200 thesis_work"
for s in 42 43 44; do
  c=$M/grpo-dfm264-s$s/trainer/checkpoint-40
  echo "[$(date -u +%T)] grpo264-s$s checkpoint 40"
  CUDA_VISIBLE_DEVICES= $PY /work/code/experiments/grpo/weight_delta.py --out $OUT/grpo264-s$s.json $c > /work/weight-grpo264-s$s.log 2>&1
  for k in 20 60; do
    r=$M/grpo-dfm264r-s$s/trainer/checkpoint-$k
    if [ -e $r/config.json ]; then
      echo "[$(date -u +%T)] grpo264r-s$s checkpoint $k"
      CUDA_VISIBLE_DEVICES= $PY /work/code/experiments/grpo/weight_delta.py --out $OUT/grpo264r-s$s-ckpt$k.json $r > /work/weight-grpo264r-s$s-ckpt$k.log 2>&1
    fi
  done
done
echo "[$(date -u +%T)] all done"
