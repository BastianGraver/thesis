#!/usr/bin/env bash
# The existing models on the 132 GLM-5.3 test scenarios (decisions-log 2026-11-24, exploratory): base,
# GRPO-DFM264 s42 and GRPO-DA112 s42 (run 2a), both checkpoint 40, judged with "dfm-scen" as in glm1050-chain.sh.
# One B200, judge on PORT (default 8101), stopped by its own pid, so glm1050-chain.sh can run beside it.
set -euo pipefail
PORT=${PORT:-8101}
PY=/work/thesis_work/venv-grpo/bin/python
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
M=/work/thesis_work/models
declare -A MODELS=(
  [grpo264-ckpt40]=$M/grpo-dfm264-s42/trainer/checkpoint-40
  [run2a-ckpt40]=$M/grpo-run2a-lr1e5-20261017/trainer/checkpoint-40
)
JPID=
trap '[ -n "$JPID" ] && kill $JPID 2>/dev/null || true' EXIT
wait_judge() {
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
}
echo "[$(date -u +%T)] preflight"
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json $SETS/glmtest132-split.json $SETS/glmtest132-add-prompts.jsonl > /dev/null
for t in base-521b40b3 "${!MODELS[@]}"; do test ! -e /work/code/data/grpo/heldout/heldout-glmtest-$t.jsonl; done
for t in "${!MODELS[@]}"; do ls ${MODELS[$t]}/config.json > /dev/null; done
echo "code $(git -C /work/code rev-parse --short HEAD) | GPU ${CUDA_VISIBLE_DEVICES:-all} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) | port $PORT"

echo "[$(date -u +%T)] 1/2 judge dfm-scen"
/work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port $PORT --doc dfm-scen > /work/judge-glmtest-existing.log 2>&1 &
JPID=$!
wait_judge

echo "[$(date -u +%T)] 2/2 GLM test set"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --judge-url http://127.0.0.1:$PORT --doc dfm-scen --split $SETS/glmtest132-split.json --tag glmtest-base-521b40b3 > /work/heldout-glmtest-base-521b40b3.log 2>&1
echo "[$(date -u +%T)] base done"
for t in grpo264-ckpt40 run2a-ckpt40; do
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --judge-url http://127.0.0.1:$PORT --doc dfm-scen --split $SETS/glmtest132-split.json --tag glmtest-$t --model ${MODELS[$t]} > /work/heldout-glmtest-$t.log 2>&1
  echo "[$(date -u +%T)] $t done"
done
echo "[$(date -u +%T)] all done"
