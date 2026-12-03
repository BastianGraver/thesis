#!/usr/bin/env bash
# Weight blends of GRPO-DFM264 and the length-aware model (decisions-log 2026-12-03: freeze exception 5 and
# pre-registration). No training: per seed, merge_weights.py writes the blend to job-local /work, heldout_eval.py
# scores it on both held-out sets (pplx, "dfm-scen", as every B200 held-out file), then the merged model is deleted.
# One variant per GPU, each with its own judge; seeds 42 43 44 in turn. Resumable: complete files skip.
#   nohup env PYTHONUNBUFFERED=1 GPU=0 PORT=8100 bash blend264-chain.sh l025      > /work/blend-l025.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 GPU=1 PORT=8101 bash blend264-chain.sh l050      > /work/blend-l050.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 GPU=2 PORT=8102 bash blend264-chain.sh l075      > /work/blend-l075.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 GPU=3 PORT=8103 bash blend264-chain.sh halfgrpo  > /work/blend-halfgrpo.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 GPU=4 PORT=8104 bash blend264-chain.sh halflenadj > /work/blend-halflenadj.log 2>&1 &
set -euo pipefail
trap 'kill ${JUDGE:-} 2>/dev/null || true' EXIT   # only this copy's judge
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
SETS=$G/sets
M=/work/thesis_work/models
D=/work/code/data/grpo
VARIANT=${1:?variant: l025 l050 l075 halfgrpo halflenadj}
SEEDS=${SEEDS:-42 43 44}
GPU=${GPU:-0}
PORT=${PORT:-8100}
BASE=/work/base-mimir-521b40b3-gpu$GPU   # per copy: no two copies download into one folder
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

parents() {   # $1 seed -> A, B, LAM, TAG for this variant
  local g=$M/grpo-dfm264-s$1/trainer/checkpoint-40 l=$M/grpo264lenadj-s$1/trainer/checkpoint-40
  case $VARIANT in
    l025) A=$g; B=$l; LAM=0.25; TAG=blend264-l025-s$1 ;;
    l050) A=$g; B=$l; LAM=0.5;  TAG=blend264-l050-s$1 ;;
    l075) A=$g; B=$l; LAM=0.75; TAG=blend264-l075-s$1 ;;
    halfgrpo)   A=base; B=$g; LAM=0.5; TAG=half-grpo264-s$1 ;;
    halflenadj) A=base; B=$l; LAM=0.5; TAG=half-lenadj264-s$1 ;;
    *) echo "unknown variant $VARIANT"; exit 1 ;;
  esac
}
done_or_park() {   # $1 result path without .jsonl: true if complete (160 rows); a partial one is moved aside
  test -e $1.jsonl || return 1
  test "$(wc -l < $1.jsonl)" -ge 160 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $(basename $1) ($(wc -l < $1.jsonl) rows) moved to $(basename $1).jsonl.partial-$t"
  mv $1.jsonl $1.jsonl.partial-$t
  test -e $1.meta.json && mv $1.meta.json $1.meta.json.partial-$t
  return 1
}
evaluate() {   # $1 set, $2 tag, $3 model folder; batch 40 as every B200 held-out file
  local split=$SETS/run3-split.json
  if [ $1 = dfmtest ]; then split=$SETS/dfmtest-split.json; fi
  if done_or_park $D/heldout/heldout-$1-$2; then echo "  skip $1-$2 (done)"; return; fi
  echo "[$(date -u +%T)] $1-$2"
  CUDA_VISIBLE_DEVICES=$GPU $PY $G/heldout_eval.py --doc dfm-scen --split $split --judge-url http://127.0.0.1:$PORT --tag $1-$2 --model $3 > /work/heldout-$1-$2.log 2>&1
  tail -1 /work/heldout-$1-$2.log
}

echo "[$(date -u +%T)] preflight"
ls $M/pplx-decider-v1.1-27b/config.json $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
for s in $SEEDS; do parents $s; for p in $A $B; do test $p = base || ls $p/config.json > /dev/null; done; done
CUDA_VISIBLE_DEVICES= $PY $G/merge_weights.py --selftest
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) | B200 thesis_work | variant $VARIANT | seeds $SEEDS | GPU $GPU, port $PORT"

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

for s in $SEEDS; do
  parents $s
  if done_or_park $D/heldout/heldout-scen-$TAG-ckpt40 && done_or_park $D/heldout/heldout-dfmtest-$TAG-ckpt40; then
    echo "[$(date -u +%T)] $TAG: both sets done, skip"
    continue
  fi
  W=/work/blend/$TAG
  if [ ! -e $W/merge-meta.json ]; then
    rm -rf $W
    echo "[$(date -u +%T)] merge $TAG: (1 - $LAM) x $A + $LAM x $B"
    CUDA_VISIBLE_DEVICES= $PY $G/merge_weights.py --a $A --b $B --lam $LAM --out $W --base-dir $BASE --meta $D/blend/$TAG-merge-meta.json
  fi
  evaluate scen $TAG-ckpt40 $W
  evaluate dfmtest $TAG-ckpt40 $W
  rm -rf $W   # only the answers are kept; the merge is reproducible from merge-meta.json
done
echo "[$(date -u +%T)] all done"
