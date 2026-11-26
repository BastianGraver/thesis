#!/usr/bin/env bash
# Clef as the third panel judge (decisions-log 2026-11-12): one B200, B200 thesis_work, Clef in-process from
# thesis_work/models/clef (revision 171287b2; only the reviewed joint_schema_model.py loads, jev_judge.clef_load),
# one question per record exactly as pplx gets it.
#   bakeoff: the 60 bake-off answers Bastian rated, twice (Clef sorts its options itself, so the reversed-order run of
#            DeepSeek's stage 2 has no Clef counterpart). Read with bakeoff_report.py before anything else runs.
#   panel:   the stored held-out answers of the 19 panel models (rejudge_panel.py --judge clef), only after the check.
# Start with nohup (see the command below), so a closed terminal does not stop it.
#   nohup bash b200-clef-20261112.sh bakeoff > /work/clef-bakeoff.log 2>&1 &
set -euo pipefail
MODE=${1:?bakeoff or panel}
PY=/work/thesis_work/venv-clef/bin/python
CLEF=/work/thesis_work/models/clef
OUT=/work/code/data/judge-panel
export PYTHONUNBUFFERED=1

echo "[$(date -u +%T)] preflight ($MODE)"
ls $CLEF/joint_schema_model.py $CLEF/joint_head.safetensors $CLEF/config.json > /dev/null
test "$(cat $CLEF/REVISION)" = 171287b2571042abec9e7b99752aee58216b0ed0
$PY -m pip install --quiet -e /work/code
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | clef $(cut -c1-8 $CLEF/REVISION) | B200 thesis_work"

if [ "$MODE" = bakeoff ]; then
  for run in a b; do
    echo "[$(date -u +%T)] bake-off 60, run $run"
    $PY /work/code/experiments/v3-judge/jev_judge.py --backend clef --model $CLEF --doc dfm --setting clef-171287b2 --out $OUT/clef-bakeoff60-run-$run.jsonl > /work/clef-bakeoff60-run-$run.log 2>&1
    tail -2 /work/clef-bakeoff60-run-$run.log
  done
  echo "[$(date -u +%T)] bake-off done: download $OUT/clef-bakeoff60-run-a.jsonl and -run-b.jsonl; the panel waits for the check"
elif [ "$MODE" = panel ]; then
  echo "[$(date -u +%T)] panel: stored held-out answers"
  shift; cd /work/code && $PY experiments/judge-panel/rejudge_panel.py --judge clef ${1:+--tags "$@"}   # optional tags after "panel"
  echo "[$(date -u +%T)] panel done: download data/grpo/heldout-panel/clef/"
else
  echo "mode must be bakeoff or panel" >&2
  exit 2
fi
echo "[$(date -u +%T)] all done"
