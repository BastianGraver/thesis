#!/usr/bin/env bash
# Run 2a (Bastian's corpus), seeds 42-44, on the "dfm-scen" questions (decisions-log 2026-11-11, judge panel,
# exploratory): one RTX PRO 6000, RTX thesis_work. The stored answers on our 40 (scored with "dfm" in October) are
# scored again, unchanged, by pplx-decider on "dfm-scen" (heldout_eval --rejudge; truncated answers not judged), so
# pplx and the panel judges ask the same questions of the same answers. No checkpoints needed: the answers are in git.
# Output data/grpo/heldout/heldout-scen-run2a-*.jsonl. Resumable: a complete file is skipped, a partial one moved aside.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
M=/work/thesis_work/models
D=/work/code/data/grpo/heldout

done_or_park() {   # $1 result path without .jsonl: true if complete (160 rows); a partial one is moved aside
  test -e $1.jsonl || return 1
  test "$(wc -l < $1.jsonl)" -ge 160 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $(basename $1) ($(wc -l < $1.jsonl) rows) moved to $(basename $1).jsonl.partial-$t"
  mv $1.jsonl $1.jsonl.partial-$t
  test -e $1.meta.json && mv $1.meta.json $1.meta.json.partial-$t
  return 1
}

echo "[$(date -u +%T)] preflight"
ls $M/pplx-decider-v1.1-27b/config.json $G/sets/run3-split.json $D/heldout-run2a-ckpt40.jsonl $D/heldout-run2a-seed43-ckpt40.jsonl $D/heldout-run2a-seed44-ckpt40.jsonl > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) | RTX thesis_work"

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

for t in run2a-ckpt40 run2a-seed43-ckpt40 run2a-seed44-ckpt40; do
  if done_or_park $D/heldout-scen-$t; then echo "  skip scen-$t (done)"; continue; fi
  echo "[$(date -u +%T)] re-score our 40: $t"
  $PY $G/heldout_eval.py --doc dfm-scen --split $G/sets/run3-split.json --judge-url http://127.0.0.1:8100 --rejudge $D/heldout-$t.jsonl --tag scen-$t > /work/heldout-scen-$t.log 2>&1
  tail -1 /work/heldout-scen-$t.log
done
echo "[$(date -u +%T)] all done"
