#!/usr/bin/env bash
# The DFM charter classifier on one RTX PRO 6000 (decisions-log 2026-11-16, pre-registered), one phase per call so each
# is checked before the next. RTX thesis_work (venv-grpo; base Mimir from the Hub at 521b40b3). The trained model is
# copied to thesis_work/models/clf-dfm1088-s42 so later phases (and later jobs) score with it.
#   smoke    5 training steps, then 10 validation rows scored (phase 2)
#   train    full training, seed 42, best epoch by validation loss; then the validation pairs scored (phase 3)
#   test     DFM's 272 test pairs (phase 4)
#   bakeoff  the 60 bake-off answers (phase 5)
#   panel    the 19 models' stored held-out answers, both sets (phase 6); tags after "panel" score only those
#   nohup env PYTHONUNBUFFERED=1 bash rtx-clf-20261116.sh smoke > /work/clf-smoke.log 2>&1 &
set -euo pipefail
MODE=${1:?smoke, train, test, bakeoff or panel}
PY=/work/thesis_work/venv-grpo/bin/python
C=/work/code/experiments/classifier
D=/work/code/data/classifier
M=/work/thesis_work/models
R=clf-dfm1088-s42
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
cd /work/code

echo "[$(date -u +%T)] preflight ($MODE)"
ls /work/hrm-text-rlvr/train_grpo.py $D/dfm1088-train.jsonl $D/dfm1088-val.jsonl $D/dfm1088-test.jsonl $D/meta.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | RTX thesis_work"

case $MODE in
  smoke)
    S=clf-smoke-$(date -u +%Y%m%dT%H%M)
    $PY $C/train_clf.py --run-id $S --smoke > /work/$S.log 2>&1
    tail -3 /work/$S.log
    $PY $C/score_clf.py --model $D/$S/model --smoke 10
    ;;
  train)
    if [ -e $M/$R/model/config.json ]; then echo "  $R trained before: $M/$R"; else
      $PY $C/train_clf.py --run-id $R > /work/$R.log 2>&1
      tail -2 /work/$R.log
      mkdir -p $M/$R && cp -r $D/$R/model $D/$R/meta.json $M/$R/
    fi
    $PY $C/score_clf.py --model $M/$R/model --pairs val
    ;;
  test)    $PY $C/score_clf.py --model $M/$R/model --pairs test ;;
  bakeoff) $PY $C/score_clf.py --model $M/$R/model --bakeoff ;;
  panel)   shift; $PY $C/score_clf.py --model $M/$R/model --panel ${1:+--tags "$@"} ;;   # optional tags after "panel"
  *) echo "mode must be smoke, train, test, bakeoff or panel" >&2; exit 2 ;;
esac
echo "[$(date -u +%T)] all done ($MODE)"
