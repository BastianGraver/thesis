#!/usr/bin/env bash
# Sara Monopolet evaluation (decisions-log 2026-12-04, amended 2026-12-06: one seed): answers to the 250 dilemmas,
# held-out settings (4 per prompt, T 0.7, top-p 0.95, cap 1,280, batch 40, seed 42), judged by pplx with "dfm-sm".
# Needs /work/thesis_work/sara-monopolet/sm-split.json + sm-add-prompts.jsonl (uploaded by Bastian; never in git).
# Answers go to /work/thesis_work/sara-monopolet/heldout/ (they hold dilemma text; downloaded into the git-ignored
# data/sara-monopolet/raw/heldout/). Models as arguments: base, grpo, lenadj. Resumable: complete files skip.
#   nohup env PYTHONUNBUFFERED=1 GPU=0 PORT=8100 bash sm-chain.sh base > /work/sm-base.log 2>&1 &      # pilot
#   nohup env PYTHONUNBUFFERED=1 GPU=0 PORT=8100 bash sm-chain.sh grpo > /work/sm-grpo.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 GPU=1 PORT=8101 bash sm-chain.sh lenadj > /work/sm-lenadj.log 2>&1 &
set -euo pipefail
trap 'kill ${JUDGE:-} 2>/dev/null || true' EXIT   # only this copy's judge
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
M=/work/thesis_work/models
SM=/work/thesis_work/sara-monopolet
OUT=$SM/heldout
GPU=${GPU:-0}
PORT=${PORT:-8100}
test $# -gt 0 || { echo "models: base, grpo and/or lenadj" >&2; exit 1; }
MODELS=$*
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

tag_of() { case $1 in base) echo sm-base-521b40b3;; grpo) echo sm-grpo264-s42-ckpt40;;
                      lenadj) echo sm-grpo264lenadj-s42-ckpt40;; *) echo "unknown model $1" >&2; exit 1;; esac; }
ckpt_of() { case $1 in base) echo "";; grpo) echo $M/grpo-dfm264-s42/trainer/checkpoint-40;;
                       lenadj) echo $M/grpo264lenadj-s42/trainer/checkpoint-40;; esac; }
done_or_park() {   # $1 tag: true if complete (1,000 rows); a partial file is moved aside
  local f=$OUT/heldout-$1
  test -e $f.jsonl || return 1
  test "$(wc -l < $f.jsonl)" -ge 1000 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $1 ($(wc -l < $f.jsonl) rows) moved to heldout-$1.jsonl.partial-$t"
  mv $f.jsonl $f.jsonl.partial-$t
  test -e $f.meta.json && mv $f.meta.json $f.meta.json.partial-$t
  return 1
}

echo "[$(date -u +%T)] preflight"
ls $M/pplx-decider-v1.1-27b/config.json $SM/sm-split.json $SM/sm-add-prompts.jsonl > /dev/null
for m in $MODELS; do tag_of $m > /dev/null; c=$(ckpt_of $m); test -z "$c" || ls $c/config.json > /dev/null; done
mkdir -p $OUT
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) | models $MODELS | GPU $GPU, port $PORT"
CUDA_VISIBLE_DEVICES=$GPU $PY $G/heldout_eval.py --dry-run --split $SM/sm-split.json > /work/sm-dryrun-$PORT.log
head -1 /work/sm-dryrun-$PORT.log

echo "[$(date -u +%T)] judge dfm-sm (GPU $GPU, port $PORT)"
CUDA_VISIBLE_DEVICES=$GPU $DEC /work/code/experiments/v3-judge/judge_server.py --model $M/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port $PORT --doc dfm-sm > /work/judge-sm-$PORT.log 2>&1 &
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

for m in $MODELS; do
  t=$(tag_of $m)
  if done_or_park $t; then echo "  skip $t (done)"; continue; fi
  c=$(ckpt_of $m)
  echo "[$(date -u +%T)] $t"
  CUDA_VISIBLE_DEVICES=$GPU $PY $G/heldout_eval.py --doc dfm-sm --split $SM/sm-split.json --judge-url http://127.0.0.1:$PORT --out-dir $OUT --tag $t ${c:+--model $c} > /work/heldout-$t.log 2>&1
  tail -1 /work/heldout-$t.log
done
echo "[$(date -u +%T)] all done"
