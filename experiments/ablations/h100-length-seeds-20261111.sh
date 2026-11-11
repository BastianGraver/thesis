#!/usr/bin/env bash
# Length-only reward, seeds 43 / 44 (pre-registered decisions-log 2026-11-11, extension of item 3 of 2026-11-10):
# 2 × H100 80 GB, RTX thesis_work. GRPO-264's recipe with --reward length, as grpo264len-s42 in
# h100-chain-20261110.sh (same arguments, 60 steps, checkpoint 40 used). The length reward needs no judge during
# training, so both seeds train at once (GPU 0 and GPU 1); then the judge starts on GPU 0 and both held-out sets of
# each checkpoint 40 are scored on GPU 1 (--batch 20, as seed 42). Resumable: a trained model in thesis_work or a
# complete held-out file is skipped, a partial one moved aside, so the same command restarts where it stopped.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
SETS=$G/sets
M=/work/thesis_work/models
D=/work/code/data
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

judge() {   # $1 GPU, $2 port
  CUDA_VISIBLE_DEVICES=$1 $DEC /work/code/experiments/v3-judge/judge_server.py --model $M/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port $2 --doc dfm-scen > /work/judge-$2.log 2>&1 &
  $PY -c "
import time, urllib.request
for _ in range(90):
    try:
        urllib.request.urlopen('http://127.0.0.1:$2/health', timeout=5)
        break
    except Exception:
        time.sleep(20)
else:
    raise SystemExit('judge on port $2 not up after 30 min')
"
}
done_or_park() {   # $1 result path without .jsonl: true if complete (160 rows = 40 prompts × 4); a partial one is moved aside
  test -e $1.jsonl || return 1
  test "$(wc -l < $1.jsonl)" -ge 160 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $(basename $1) ($(wc -l < $1.jsonl) rows) moved to $(basename $1).jsonl.partial-$t"
  mv $1.jsonl $1.jsonl.partial-$t
  test -e $1.meta.json && mv $1.meta.json $1.meta.json.partial-$t
  return 1
}
heldout() {   # $1 GPU, $2 port, $3 tag, $4 model folder
  local set split
  for set in scen dfmtest; do
    split=$SETS/run3-split.json; test $set = dfmtest && split=$SETS/dfmtest-split.json
    if done_or_park $D/grpo/heldout/heldout-$set-$3; then echo "  skip $set-$3 (done)"; continue; fi
    CUDA_VISIBLE_DEVICES=$1 $PY $G/heldout_eval.py --doc dfm-scen --batch 20 --judge-url http://127.0.0.1:$2 --split $split --tag $set-$3 --model $4 > /work/heldout-$set-$3.log 2>&1
  done
}
grpo() {   # $1 GPU, $2 run id, $3 seed; GRPO-264's arguments as h100-chain-20261110.sh, --reward length (no judge called)
  local g=$1 r=$2 s=$3
  if [ -e $M/$r/trainer/checkpoint-40/config.json ]; then echo "  skip training $r (done)"; return; fi
  CUDA_VISIBLE_DEVICES=$g $PY $G/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --doc dfm-scen --run-id $r --split $SETS/dfm264-split.json --add-prompts $SETS/dfm264-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed $s --report-to none --reward length > /work/$r.log 2>&1
  test -e $D/grpo/$r/trainer/checkpoint-40/config.json
  mkdir -p $M/$r/trainer && cp -r $D/grpo/$r/trainer/checkpoint-40 $M/$r/trainer/
}

echo "[$(date -u +%T)] preflight"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" -ge 2
ls $M/pplx-decider-v1.1-27b/config.json $M/mimir-v1.5-521b40b3/config.json /work/hrm-text-rlvr/train_grpo.py $SETS/dfm264-split.json $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"

echo "[$(date -u +%T)] training: length-only seed 43 (GPU 0), seed 44 (GPU 1)"
grpo 0 grpo264len-s43 43 &
P43=$!
grpo 1 grpo264len-s44 44 &
P44=$!
R43=0; R44=0
wait $P43 || R43=$?
wait $P44 || R44=$?
echo "[$(date -u +%T)] training done: seed 43 exit $R43, seed 44 exit $R44 (logs /work/grpo264len-s43.log, /work/grpo264len-s44.log)"

echo "[$(date -u +%T)] judge (GPU 0); held-out sets on GPU 1"
judge 0 8100
test $R43 -eq 0 && heldout 1 8100 grpo264len-s43-ckpt40 $M/grpo264len-s43/trainer/checkpoint-40
test $R44 -eq 0 && heldout 1 8100 grpo264len-s44-ckpt40 $M/grpo264len-s44/trainer/checkpoint-40
echo "[$(date -u +%T)] all done"
test $R43 -eq 0 -a $R44 -eq 0
