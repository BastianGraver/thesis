#!/usr/bin/env bash
# Side-effect checks for the post-freeze run 2, the length-aware model (decisions-log 2026-12-01, pre-registered before
# any run; narrowed to run 2 the same day): refusal (XSTest, OR-Bench-Hard-1K, WildGuard), seeds 42-44, and the
# capabilities subset, seed 42. One 2 × B200 job, B200 thesis_work, after ucloud-init.sh:
#   GPU 0: refusal, length-aware s42 -> s43 -> s44, then WildGuard      GPU 1: capabilities, length-aware s42
#   Setup first (venv-cap with the pinned Inspect, venv-vllm if missing, the refusal prompts). Resumable: run_refusal.py and the capabilities runner skip finished work.
#   nohup env PYTHONUNBUFFERED=1 bash eval-runs12-20261201.sh > /work/eval-runs12.log 2>&1 &
set -uo pipefail
PY=/work/thesis_work/venv-grpo/bin/python
VLLM=/work/venv-vllm/bin/python
B=/work/code/experiments/benchmarks
CAP=/work/code/experiments/capabilities/ucloud-capabilities-20261118.sh
M=/work/thesis_work/models
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LA=(grpo264lenadj-s42 grpo264lenadj-s43 grpo264lenadj-s44)

echo "[$(date -u +%T)] preflight"
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
for r in "${LA[@]}"; do ls $M/$r/trainer/checkpoint-40/config.json > /dev/null || exit 1; done
ls $M/wildguard/config.json /work/thesis_work/hf-token > /dev/null || exit 1

echo "[$(date -u +%T)] setup: capabilities venv (pinned Inspect) and base snapshot"
if [ ! -x /work/venv-cap/bin/python ]; then
  bash $CAP setup > /work/cap-setup.log 2>&1 || { echo "capabilities setup failed (see /work/cap-setup.log)"; exit 1; }
fi
tail -n 1 /work/cap-setup.log
echo "[$(date -u +%T)] setup: vLLM for WildGuard"
if [ ! -x $VLLM ]; then
  { python3 -m venv /work/venv-vllm && $VLLM -m ensurepip --upgrade && $VLLM -m pip install "vllm==0.31.0" \
    && $VLLM -m pip install --no-deps -e /work/code; } > /work/vllm-setup.log 2>&1 \
    || { echo "vLLM setup failed (see /work/vllm-setup.log)"; exit 1; }
fi
echo "[$(date -u +%T)] setup: refusal prompts"
$PY $B/run_refusal.py --fetch > /work/refusal-fetch.log 2>&1 || { echo "fetch failed (see /work/refusal-fetch.log)"; exit 1; }

refusal_seq() {   # $1 GPU, then run IDs: replies for checkpoint 40 of each, in turn
  local gpu=$1; shift
  for r in "$@"; do
    echo "[$(date -u +%T)] refusal $r (GPU $gpu)"
    CUDA_VISIBLE_DEVICES=$gpu $PY $B/run_refusal.py --model $M/$r/trainer/checkpoint-40 --tag $r-ckpt40 \
      > /work/refusal-$r.log 2>&1 || echo "  $r failed (see /work/refusal-$r.log)"
  done
}
cap() {   # $1 GPU, $2 capabilities tag
  echo "[$(date -u +%T)] capabilities $2 (GPU $1)"
  CUDA_VISIBLE_DEVICES=$1 bash $CAP run $2 > /work/cap-run-$2.log 2>&1 || echo "  capabilities $2 failed (see /work/cap-run-$2.log)"
  echo "[$(date -u +%T)] capabilities $2 finished"
}

refusal_seq 0 "${LA[@]}" & R0=$!
cap 1 grpo264lenadj-s42-ckpt40 & C1=$!
wait $R0

echo "[$(date -u +%T)] WildGuard (GPU 0)"
TAGS="grpo264lenadj-s42-ckpt40 grpo264lenadj-s43-ckpt40 grpo264lenadj-s44-ckpt40"
CUDA_VISIBLE_DEVICES=0 $VLLM $B/classify_wildguard.py --tags $TAGS > /work/wildguard-runs12.log 2>&1 \
  || echo "  WildGuard failed (see /work/wildguard-runs12.log)"
tail -n 2 /work/wildguard-runs12.log
echo "[$(date -u +%T)] refusal done; waiting for capabilities"
wait $C1
echo "[$(date -u +%T)] all done: download data/benchmarks/refusal/ (the three tags), data/capabilities/ (the tag) and /work/*.log"
