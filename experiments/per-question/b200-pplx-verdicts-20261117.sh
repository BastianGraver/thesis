#!/usr/bin/env bash
# Per-question breakdown (pre-registered decisions-log 2026-11-17): the stored held-out answers of the 19 panel models
# on both sets scored again by pplx ("dfm-scen", v1.1, 14c9d901), unchanged, keeping each question's probabilities.
# Each file's totals are checked against the stored rewards (amended 2026-11-17: the stored files come from three GPU
# types, only B200 files match exactly): |mean diff| <= 0.002, mean |diff| <= 0.005, max <= 0.02 (--expect-close);
# otherwise the file is written as .mismatch and the run stops. A complete file is skipped, so the same command
# restarts. One B200, B200 thesis_work.
#   nohup env PYTHONUNBUFFERED=1 bash b200-pplx-verdicts-20261117.sh smoke > /work/pq-smoke.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 bash b200-pplx-verdicts-20261117.sh all > /work/pq-all.log 2>&1 &
set -euo pipefail
MODE=${1:?smoke or all}
trap 'kill ${JUDGE:-} 2>/dev/null || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
M=/work/thesis_work/models
SRC=/work/code/data/grpo/heldout
OUT=/work/code/data/per-question/pplx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
TAGS="base-521b40b3 sft264-s42 sft264-s43 sft264-s44 dpo264-s42 dpo264-s43 dpo264-s44 grpo264-ckpt40 grpo264-s43-ckpt40 grpo264-s44-ckpt40 grpo264len-s42-ckpt40 grpo264len-s43-ckpt40 grpo264len-s44-ckpt40 run3ctrl-ckpt40 run2a-ckpt40 run2a-seed43-ckpt40 run2a-seed44-ckpt40 sft1088-s42 dpo1088-s42"
SETS="scen dfmtest"
if [ "$MODE" = smoke ]; then TAGS=base-521b40b3; SETS=scen; elif [ "$MODE" != all ]; then echo "smoke or all" >&2; exit 2; fi

echo "[$(date -u +%T)] preflight ($MODE)"
ls $M/pplx-decider-v1.1-27b/config.json $G/sets/run3-split.json $G/sets/dfmtest-split.json > /dev/null
for t in $TAGS; do for s in $SETS; do ls $SRC/heldout-$s-$t.jsonl $SRC/heldout-$s-$t.meta.json > /dev/null; done; done
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | B200 thesis_work"
mkdir -p $OUT

echo "[$(date -u +%T)] judge dfm-scen (GPU 0, port 8100)"
$DEC /work/code/experiments/v3-judge/judge_server.py --model $M/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-8100.log 2>&1 &
JUDGE=$!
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

for t in $TAGS; do
  for s in $SETS; do
    out=$OUT/heldout-$s-$t.jsonl
    if [ -e $out ] && [ "$(wc -l < $out)" -eq "$(wc -l < $SRC/heldout-$s-$t.jsonl)" ]; then echo "  skip $s-$t (done)"; continue; fi
    split=$G/sets/run3-split.json; [ $s = dfmtest ] && split=$G/sets/dfmtest-split.json
    $PY $G/heldout_eval.py --doc dfm-scen --split $split --judge-url http://127.0.0.1:8100 --rejudge $SRC/heldout-$s-$t.jsonl --tag $s-$t --out-dir $OUT --expect-same 0.001 --expect-close 0.002,0.005,0.02 > /work/pq-$s-$t.log 2>&1
    echo "[$(date -u +%T)] $(tail -1 /work/pq-$s-$t.log)"
    $PY -c "import json, sys; m = json.load(open(sys.argv[1]))['expect_same']; print(f\"  totals: {m['compared']} compared, exact within 0.001 except {m['mismatched']}, mean {m['mean_diff']:+.6f}, mean abs {m['mean_abs_diff']:.6f}, max {m['max_abs_diff']:.6f}\")" ${out%.jsonl}.meta.json
  done
done
echo "[$(date -u +%T)] all done: download data/per-question/pplx/ and /work/pq-*.log, /work/judge-8100.log"
