#!/usr/bin/env bash
# Base levels for the training-reward curve (decisions-log 2026-11-16): base Mimir's answers to GRPO-264's 264 training
# prompts, sampled and judged as in training ("dfm-scen", T 0.7, top_p 0.95, cap 1,280), 4 per prompt, so each round's
# reward can be read against the same prompts' base score. Three shards of 88 prompts (sets/dfm264base-split-<n>.json),
# one per GPU of a multi-GPU B200 job, each with its own judge. B200 thesis_work.
#   nohup env PYTHONUNBUFFERED=1 GPU=0 PORT=8100 bash b200-base264-ref-20261116.sh 0 > /work/base264-s0.log 2>&1 &
set -euo pipefail
SHARD=${1:?shard 0, 1 or 2}
GPU=${GPU:-0}
PORT=${PORT:-8100}
trap 'kill ${JUDGE:-} 2>/dev/null || true' EXIT   # only this shard's judge
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
M=/work/thesis_work/models
TAG=train264base-s$SHARD
OUT=/work/code/data/grpo/heldout/heldout-$TAG.jsonl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[$(date -u +%T)] preflight (shard $SHARD)"
ls $M/pplx-decider-v1.1-27b/config.json $G/sets/dfm264base-split-$SHARD.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | shard $SHARD | GPU $GPU, port $PORT | B200 thesis_work"
if [ -e $OUT ] && [ "$(wc -l < $OUT)" -ge 352 ]; then echo "  done before: $OUT"; exit 0; fi

echo "[$(date -u +%T)] judge dfm-scen (GPU $GPU, port $PORT)"
CUDA_VISIBLE_DEVICES=$GPU $DEC /work/code/experiments/v3-judge/judge_server.py --model $M/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port $PORT --doc dfm-scen > /work/judge-$PORT.log 2>&1 &
JUDGE=$!
$PY -c "
import time, urllib.request
for _ in range(90):
    try:
        urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=5)
        break
    except Exception:
        time.sleep(20)
else:
    raise SystemExit('judge not up after 30 min')
"

echo "[$(date -u +%T)] base answers, 88 prompts x 4"
CUDA_VISIBLE_DEVICES=$GPU $PY $G/heldout_eval.py --doc dfm-scen --split $G/sets/dfm264base-split-$SHARD.json --judge-url http://127.0.0.1:$PORT --tag $TAG > /work/heldout-$TAG.log 2>&1
tail -1 /work/heldout-$TAG.log
echo "[$(date -u +%T)] all done"
