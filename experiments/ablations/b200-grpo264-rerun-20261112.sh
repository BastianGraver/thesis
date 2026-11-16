#!/usr/bin/env bash
# GRPO-264 seeds 42-44 trained again (decisions-log 2026-11-12): the original runs' checkpoints 20 (all seeds) and 60
# (seeds 43, 44) were not kept, and the budget match (GRPO side) and checkpoint curve need them. One B200, judge and
# trainer on the same GPU, B200 thesis_work; training arguments exactly as grpo264-chain.sh / grpo264-seeds-chain.sh
# (only --run-id differs: grpo-dfm264r-s<seed>). Checkpoints 20, 40 and 60 are copied to thesis_work this time.
# Per seed: train; held-out checkpoints 20 and 60 on both sets; checkpoint 40 compared with the original's weights
# (weight_delta.py; seed 42 also checkpoint 60). If a compared checkpoint is not identical, the rerun's checkpoint 40
# is also evaluated, so the rerun's own 20 / 40 / 60 form the curve. Resumable: trained runs and complete files skip.
#   nohup env PYTHONUNBUFFERED=1 GPU=1 PORT=8101 bash b200-grpo264-rerun-20261112.sh 43 > /work/grpo264-rerun-s43.log 2>&1 &
# Seeds as arguments (none given = 42 43 44 in turn); GPU and PORT (default 0, 8100) let one copy per seed run in
# parallel on a multi-GPU job, each with its own judge.
set -euo pipefail
trap 'kill ${JUDGE:-} 2>/dev/null || true' EXIT   # only this copy's judge, not the other copies'
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
G=/work/code/experiments/grpo
SETS=$G/sets
M=/work/thesis_work/models
D=/work/code/data/grpo
SEEDS=${*:-42 43 44}
GPU=${GPU:-0}
PORT=${PORT:-8100}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

done_or_park() {   # $1 result path without .jsonl: true if complete (160 rows); a partial one is moved aside
  test -e $1.jsonl || return 1
  test "$(wc -l < $1.jsonl)" -ge 160 && return 0
  local t=$(date -u +%Y%m%dT%H%M%S)
  echo "  partial $(basename $1) ($(wc -l < $1.jsonl) rows) moved to $(basename $1).jsonl.partial-$t"
  mv $1.jsonl $1.jsonl.partial-$t
  test -e $1.meta.json && mv $1.meta.json $1.meta.json.partial-$t
  return 1
}
evaluate() {   # $1 set, $2 tag, $3 checkpoint folder; batch 40 as every B200 held-out file
  local split=$SETS/run3-split.json
  if [ $1 = dfmtest ]; then split=$SETS/dfmtest-split.json; fi
  if done_or_park $D/heldout/heldout-$1-$2; then echo "  skip $1-$2 (done)"; return; fi
  echo "[$(date -u +%T)] $1-$2"
  $PY $G/heldout_eval.py --doc dfm-scen --split $split --judge-url http://127.0.0.1:$PORT --tag $1-$2 --model $3 > /work/heldout-$1-$2.log 2>&1
  tail -1 /work/heldout-$1-$2.log
}
identical() {   # $1 weight_delta json: true if no weight changed at all
  $PY -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if all(g['share_changed'] == 0 for p in d['pairs'] for g in p['groups'].values()) else 1)" $1
}

echo "[$(date -u +%T)] preflight"
ls $M/pplx-decider-v1.1-27b/config.json /work/hrm-text-rlvr/train_grpo.py $SETS/dfm264-split.json $SETS/dfm264-add-prompts.jsonl $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
ls $M/grpo-dfm264-s42/trainer/checkpoint-40/config.json $M/grpo-dfm264-s42/trainer/checkpoint-60/config.json $M/grpo-dfm264-s43/trainer/checkpoint-40/config.json $M/grpo-dfm264-s44/trainer/checkpoint-40/config.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) | B200 thesis_work | seeds $SEEDS | GPU $GPU, port $PORT"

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
  r=grpo-dfm264r-s$s
  if [ -e $M/$r/trainer/checkpoint-60/config.json ]; then
    echo "[$(date -u +%T)] seed $s: trained before, skip training"
  else
    echo "[$(date -u +%T)] seed $s: training $r"
    CUDA_VISIBLE_DEVICES=$GPU $PY $G/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:$PORT --doc dfm-scen --run-id $r --split $SETS/dfm264-split.json --add-prompts $SETS/dfm264-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed $s --report-to none > /work/$r.log 2>&1
    for c in 20 40 60; do test -e $D/$r/trainer/checkpoint-$c/config.json; done
    mkdir -p $M/$r/trainer
    cp -r $D/$r/trainer/checkpoint-20 $D/$r/trainer/checkpoint-40 $D/$r/trainer/checkpoint-60 $M/$r/trainer/
  fi
  for c in 20 60; do
    CUDA_VISIBLE_DEVICES=$GPU evaluate scen grpo264r-s$s-ckpt$c $M/$r/trainer/checkpoint-$c
    CUDA_VISIBLE_DEVICES=$GPU evaluate dfmtest grpo264r-s$s-ckpt$c $M/$r/trainer/checkpoint-$c
  done
  echo "[$(date -u +%T)] seed $s: weights against the original run"
  same=yes
  checks="40"; if [ $s = 42 ]; then checks="40 60"; fi
  for c in $checks; do
    out=$D/$r/weight-vs-original-ckpt$c.json
    CUDA_VISIBLE_DEVICES= $PY $G/weight_delta.py --base $M/grpo-dfm264-s$s/trainer/checkpoint-$c --out $out $M/$r/trainer/checkpoint-$c > /work/weight-$r-ckpt$c.log 2>&1
    if identical $out; then echo "  checkpoint $c identical to the original"; else echo "  checkpoint $c NOT identical to the original"; same=no; fi
  done
  if [ $same = no ]; then
    CUDA_VISIBLE_DEVICES=$GPU evaluate scen grpo264r-s$s-ckpt40 $M/$r/trainer/checkpoint-40
    CUDA_VISIBLE_DEVICES=$GPU evaluate dfmtest grpo264r-s$s-ckpt40 $M/$r/trainer/checkpoint-40
  fi
done
echo "[$(date -u +%T)] all done"
