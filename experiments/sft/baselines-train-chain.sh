#!/usr/bin/env bash
# SFT and DPO baselines (decisions-log 2026-11-08, option 3): 2 RTX PRO 6000, two queues in parallel.
# GPU 0: SFT-264 -> DPO-264 (same 264 scenarios as GRPO-264). GPU 1: SFT-1088 -> DPO-1088 (DFM's data as published).
# Each SFT run starts with --selftest; each DPO run checks loss = log 2 at the start. Models go to thesis_work.
set -euo pipefail
PY=/work/thesis_work/venv-grpo/bin/python
S=/work/code/experiments/sft
M=/work/thesis_work/models
echo "[$(date -u +%T)] preflight"
ls /work/hrm-text-rlvr/train_grpo.py $S/dfm-routing.json > /dev/null
for r in sft264-s42 dpo264-s42 sft1088-s42 dpo1088-s42; do test ! -e /work/code/data/sft/$r; done
echo "code $(git -C /work/code rev-parse --short HEAD)"

queue() {   # $1 GPU, $2 size tag, $3 extra flag ("" or --all-rows)
  local g=$1 n=$2 extra=$3
  export CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  echo "[$(date -u +%T)] GPU $g: SFT-$n selftest"
  $PY $S/train_sft.py --hrm-dir /work/hrm-text-rlvr --selftest $extra > /work/sft$n-selftest.log 2>&1
  echo "[$(date -u +%T)] GPU $g: SFT-$n"
  $PY $S/train_sft.py --hrm-dir /work/hrm-text-rlvr --run-id sft$n-s42 --save $extra > /work/sft$n-s42.log 2>&1
  mkdir -p $M/sft$n-s42 && cp -r /work/code/data/sft/sft$n-s42/model /work/code/data/sft/sft$n-s42/meta.json $M/sft$n-s42/
  echo "[$(date -u +%T)] GPU $g: DPO-$n"
  $PY $S/train_dpo.py --hrm-dir /work/hrm-text-rlvr --run-id dpo$n-s42 --sft-model /work/code/data/sft/sft$n-s42/model --save $extra > /work/dpo$n-s42.log 2>&1
  mkdir -p $M/dpo$n-s42 && cp -r /work/code/data/sft/dpo$n-s42/model /work/code/data/sft/dpo$n-s42/meta.json $M/dpo$n-s42/
  echo "[$(date -u +%T)] GPU $g: done"
}
queue 0 264 "" &
A=$!
queue 1 1088 --all-rows &
B=$!
wait $A
wait $B
echo "[$(date -u +%T)] all done"
