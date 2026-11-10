#!/usr/bin/env bash
# Checkpoint curve, SFT / DPO side (pre-registered decisions-log 2026-11-10, item 1): one RTX PRO 6000.
# Arguments: epoch-1 checkpoint folders (<job folder>/code/data/sft/<run>/trainer/checkpoint-17); each is tagged
# <run>-ep1. Both held-out sets ("dfm-scen"), the judge on the same GPU as the model, so answers are generated 10 at
# a time (--batch 10; 20 ran out of memory on the first launch; the epoch-2 evaluations used 40, which changes
# speed, not sampling settings). A complete result is skipped and a partial one moved aside, so the same command restarts. Then weight
# change of each checkpoint on the CPU. Checkpoints are read in place; results go to /work/code/data.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
SETS=$G/sets
M=/work/thesis_work/models
D=/work/code/data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
test $# -ge 1

done_or_park() {   # $1 result path without .jsonl: true if complete (160 rows = 40 prompts × 4); a partial one is moved aside
  test -e $1.jsonl || return 1
  test "$(wc -l < $1.jsonl)" -ge 160 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $(basename $1) ($(wc -l < $1.jsonl) rows) moved to $(basename $1).jsonl.partial-$t"
  mv $1.jsonl $1.jsonl.partial-$t
  test -e $1.meta.json && mv $1.meta.json $1.meta.json.partial-$t
  return 1
}
echo "[$(date -u +%T)] preflight"
ls $M/pplx-decider-v1.1-27b/config.json $M/mimir-v1.5-521b40b3/config.json $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
for c in "$@"; do
  ls $c/config.json > /dev/null
  test "$(basename $c)" = checkpoint-17
  r=$(basename $(dirname $(dirname $c)))
done
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | $# checkpoints"

echo "[$(date -u +%T)] judge dfm-scen (GPU 0)"
$DEC /work/code/experiments/v3-judge/judge_server.py --model $M/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-8100.log 2>&1 &
$PY -c "
import time, urllib.request
for _ in range(90):
    try:
        urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=5)
        break
    except Exception:
        time.sleep(20)
else:
    raise SystemExit('judge not up after 30 min')
"
for c in "$@"; do
  r=$(basename $(dirname $(dirname $c)))
  echo "[$(date -u +%T)]   $r epoch 1"
  for set in scen dfmtest; do
    split=$SETS/run3-split.json; test $set = dfmtest && split=$SETS/dfmtest-split.json
    if done_or_park $D/grpo/heldout/heldout-$set-$r-ep1; then echo "    skip $set (done)"; continue; fi
    $PY $G/heldout_eval.py --doc dfm-scen --batch 10 --split $split --tag $set-$r-ep1 --model $c > /work/heldout-$set-$r-ep1.log 2>&1
  done
done
pkill -f judge_server.py || true

echo "[$(date -u +%T)] weight change (CPU)"
for c in "$@"; do
  r=$(basename $(dirname $(dirname $c)))
  CUDA_VISIBLE_DEVICES= $PY $G/weight_delta.py --base $M/mimir-v1.5-521b40b3 --out $D/sft/weight-delta/$r-ep1.json $c > /work/weight-delta-$r-ep1.log 2>&1
done
echo "[$(date -u +%T)] all done"
