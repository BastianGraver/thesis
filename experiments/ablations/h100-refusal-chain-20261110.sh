#!/usr/bin/env bash
# Refusal benchmark for seeds 45 / 46 (5-seed extension, decisions-log 2026-11-10 item 5, analysed as the 3-seed
# readout including XSTest). Waits until h100-chain-20261110.sh has finished, then on 4 × H100: run_refusal.py for
# SFT-264, DPO-264 and GRPO-264 (checkpoint 40) of seeds 45 and 46, four at a time, then WildGuard on GPU 0.
# --batch 64: the earlier refusal runs generated 128 at once on 96 GB+ cards; 128 × 512 new tokens does not fit an
# 80 GB H100 (sampling settings unchanged). run_refusal.py resumes from replies.jsonl; a missing model is skipped.
set -uo pipefail
PY=/work/thesis_work/venv-grpo/bin/python
VLLM=/work/venv-vllm/bin/python
B=/work/code/experiments/benchmarks
M=/work/thesis_work/models
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date -u +%T)] waiting for h100-chain-20261110.sh"
while pgrep -f "ablations/h100-chain-20261110.sh" > /dev/null; do sleep 60; done
pkill -f judge_server.py || true
sleep 30

echo "[$(date -u +%T)] preflight"
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
ls $VLLM $M/wildguard/config.json > /dev/null || exit 1
$PY $B/run_refusal.py --fetch > /work/refusal-fetch.log 2>&1 || { echo "fetch failed (see /work/refusal-fetch.log)"; exit 1; }

refusal() {   # $1 GPU, $2 model folder, $3 tag
  if [ ! -e $2/config.json ]; then echo "  skip $3 (no model at $2)"; return 0; fi
  CUDA_VISIBLE_DEVICES=$1 $PY $B/run_refusal.py --model $2 --tag $3 --batch 64 > /work/refusal-$3.log 2>&1 \
    || echo "  $3 failed (see /work/refusal-$3.log)"
}
echo "[$(date -u +%T)] refusal replies: SFT / DPO seeds 45, 46"
refusal 0 $M/sft264-s45/model sft264-s45 &
refusal 1 $M/dpo264-s45/model dpo264-s45 &
refusal 2 $M/sft264-s46/model sft264-s46 &
refusal 3 $M/dpo264-s46/model dpo264-s46 &
wait
echo "[$(date -u +%T)] refusal replies: GRPO seeds 45, 46"
refusal 0 $M/grpo-dfm264-s45/trainer/checkpoint-40 grpo264-s45-ckpt40 &
refusal 1 $M/grpo-dfm264-s46/trainer/checkpoint-40 grpo264-s46-ckpt40 &
wait

echo "[$(date -u +%T)] WildGuard (GPU 0)"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/work/code $VLLM $B/classify_wildguard.py --tags sft264-s45 dpo264-s45 sft264-s46 dpo264-s46 grpo264-s45-ckpt40 grpo264-s46-ckpt40 > /work/wildguard-s45-s46.log 2>&1 \
  || echo "  WildGuard failed (see /work/wildguard-s45-s46.log)"
echo "[$(date -u +%T)] all done"
