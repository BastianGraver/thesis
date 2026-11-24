#!/usr/bin/env bash
# GRPO-GLM chain (decisions-log 2026-11-24, exploratory): one B200, judge and trainer on the same GPU.
# Trains on the 1,050 GLM-5.3 scenarios (sets/glm1050-*) with grpo264-chain.sh's flags; only --run-id, --split,
# --add-prompts and --max-steps (260: one pass, 1,040 prompts) differ. Checkpoints 40 (GRPO-DFM264's budget),
# 80, 160 and 260 go to thesis_work and are judged on our 40, DFM's test split and the 132 GLM test scenarios.
# Judge on PORT (default 8100), stopped by its own pid, so glmtest-existing-chain.sh can run beside it.
set -euo pipefail
PORT=${PORT:-8100}
PY=/work/thesis_work/venv-grpo/bin/python
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
RUN=grpo-glm1050-s42
CK=/work/code/data/grpo/$RUN/trainer
KEEP="40 80 160 260"
JPID=
trap '[ -n "$JPID" ] && kill $JPID 2>/dev/null || true' EXIT
wait_judge() {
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
}
echo "[$(date -u +%T)] preflight"
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/hrm-text-rlvr $SETS/glm1050-split.json $SETS/glm1050-add-prompts.jsonl $SETS/glmtest132-split.json $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
test ! -e /work/code/data/grpo/$RUN
test ! -e /work/thesis_work/models/$RUN
for s in $KEEP; do for p in scen dfmtest glmtest; do test ! -e /work/code/data/grpo/heldout/heldout-$p-glm1050-ckpt$s.jsonl; done; done
echo "code $(git -C /work/code rev-parse --short HEAD) | GPU ${CUDA_VISIBLE_DEVICES:-all} $(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1) | port $PORT"
df -h /work /work/thesis_work | tail -n +2

echo "[$(date -u +%T)] 1/3 judge dfm-scen"
/work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port $PORT --doc dfm-scen > /work/judge-$RUN.log 2>&1 &
JPID=$!
wait_judge

echo "[$(date -u +%T)] 2/3 training"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:$PORT --doc dfm-scen --run-id $RUN --split $SETS/glm1050-split.json --add-prompts $SETS/glm1050-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 260 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed 42 --report-to none > /work/$RUN.log 2>&1
mkdir -p /work/thesis_work/models/$RUN/trainer
for s in $KEEP; do
  test -e $CK/checkpoint-$s/config.json
  cp -r $CK/checkpoint-$s /work/thesis_work/models/$RUN/trainer/
done

echo "[$(date -u +%T)] 3/3 held-out sets per checkpoint"
for s in $KEEP; do
  for pair in scen:run3 dfmtest:dfmtest glmtest:glmtest132; do   # tag prefix : split file
    env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --judge-url http://127.0.0.1:$PORT --doc dfm-scen --split $SETS/${pair#*:}-split.json --tag ${pair%%:*}-glm1050-ckpt$s --model $CK/checkpoint-$s > /work/heldout-${pair%%:*}-glm1050-ckpt$s.log 2>&1
    echo "[$(date -u +%T)] checkpoint $s ${pair%%:*} done"
  done
done
echo "[$(date -u +%T)] all done"
