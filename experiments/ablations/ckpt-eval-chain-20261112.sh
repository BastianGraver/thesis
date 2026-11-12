#!/usr/bin/env bash
# One GPU, judge and generation on the same card (decisions-log 2026-11-10 item 1, 2026-11-12). Argument: the
# generation batch, 40 on a B200 (as every B200 held-out file), 10 on one RTX PRO 6000 (as rtx-ckpt-chain-20261110.sh;
# 20 ran out of memory there); it changes speed, not sampling settings.
# Part 1 (exploratory): run 2a seeds 42-44, checkpoint 40, answer DFM's test split, scored with "dfm-scen" (the
# home-advantage check of run 2a against GRPO-264). Part 2 (pre-registered checkpoint curve, GRPO side of the budget
# match): GRPO-264 seeds 42-44 at checkpoints 20 and 60, both held-out sets (on the B200's drive). Checkpoints are
# looked up under thesis_work/models and any mounted job folder; a missing one is reported and skipped.
# Resumable: a complete file is skipped, a partial one moved aside.
#   bash ckpt-eval-chain-20261112.sh 10    (RTX)        bash ckpt-eval-chain-20261112.sh 40    (B200)
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
SETS=$G/sets
M=/work/thesis_work/models
D=/work/code/data/grpo/heldout
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BATCH=${1:?generation batch: 40 on a B200, 10 on an RTX PRO 6000}

done_or_park() {   # $1 result path without .jsonl: true if complete (160 rows); a partial one is moved aside
  test -e $1.jsonl || return 1
  test "$(wc -l < $1.jsonl)" -ge 160 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $(basename $1) ($(wc -l < $1.jsonl) rows) moved to $(basename $1).jsonl.partial-$t"
  mv $1.jsonl $1.jsonl.partial-$t
  test -e $1.meta.json && mv $1.meta.json $1.meta.json.partial-$t
  return 1
}
find_ckpt() {   # $1 run folder name, $2 checkpoint number: first checkpoint-N with a config.json, else empty
  local d roots
  roots=$(ls -d $M /work/*/ 2>/dev/null | grep -v -E "^/work/(code|thesis_work|hrm-text-rlvr)/$" || true)
  for d in $(find $roots -maxdepth 7 -type d -name "checkpoint-$2" -path "*/$1/*" 2>/dev/null || true); do
    if [ -e $d/config.json ]; then echo $d; return 0; fi
  done
  return 0
}
evaluate() {   # $1 set (scen | dfmtest), $2 tag, $3 checkpoint folder
  local split=$SETS/run3-split.json
  test $1 = dfmtest && split=$SETS/dfmtest-split.json
  if done_or_park $D/heldout-$1-$2; then echo "  skip $1-$2 (done)"; return; fi
  echo "[$(date -u +%T)] $1-$2 from $3"
  $PY $G/heldout_eval.py --doc dfm-scen --batch $BATCH --split $split --judge-url http://127.0.0.1:8100 --tag $1-$2 --model $3 > /work/heldout-$1-$2.log 2>&1
  tail -1 /work/heldout-$1-$2.log
}

echo "[$(date -u +%T)] preflight"
ls $M/pplx-decider-v1.1-27b/config.json /work/hrm-text-rlvr/train_grpo.py $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) | generation batch $BATCH | thesis_work $(df -h /work/thesis_work | tail -1 | awk '{print $1}')"
declare -A RUN2A=([run2a-ckpt40]=grpo-run2a-lr1e5-20261017 [run2a-seed43-ckpt40]=grpo-run2a-seed43-20261104 [run2a-seed44-ckpt40]=grpo-run2a-seed44-20261104)
declare -A FOUND
for t in run2a-ckpt40 run2a-seed43-ckpt40 run2a-seed44-ckpt40; do FOUND[$t]=$(find_ckpt ${RUN2A[$t]} 40); done
for s in 42 43 44; do
  p=grpo264-s$s; test $s = 42 && p=grpo264
  for c in 20 60; do FOUND[$p-ckpt$c]=$(find_ckpt grpo-dfm264-s$s $c); done
done
for t in "${!FOUND[@]}"; do echo "  $t: ${FOUND[$t]:-NOT FOUND, skipped}"; done | sort

echo "[$(date -u +%T)] judge dfm-scen (GPU 0)"
CUDA_VISIBLE_DEVICES=0 $DEC /work/code/experiments/v3-judge/judge_server.py --model $M/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-8100.log 2>&1 &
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

echo "[$(date -u +%T)] part 1: run 2a on DFM's test split"
for t in run2a-ckpt40 run2a-seed43-ckpt40 run2a-seed44-ckpt40; do
  if [ -n "${FOUND[$t]}" ]; then CUDA_VISIBLE_DEVICES=0 evaluate dfmtest $t ${FOUND[$t]}; fi
done
echo "[$(date -u +%T)] part 2: GRPO-264 checkpoints 20 and 60, both sets"
for s in 42 43 44; do
  p=grpo264-s$s; test $s = 42 && p=grpo264
  for c in 20 60; do
    if [ -z "${FOUND[$p-ckpt$c]}" ]; then continue; fi
    CUDA_VISIBLE_DEVICES=0 evaluate scen $p-ckpt$c ${FOUND[$p-ckpt$c]}
    CUDA_VISIBLE_DEVICES=0 evaluate dfmtest $p-ckpt$c ${FOUND[$p-ckpt$c]}
  done
done
echo "[$(date -u +%T)] all done"
