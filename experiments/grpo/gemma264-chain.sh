#!/usr/bin/env bash
# Gemma 4 E2B with GRPO-DFM264's recipe (exploratory, single seed, no prediction; decisions-log 2026-11-26): one B200,
# judge and trainer on the same GPU, as grpo264-chain.sh. google/gemma-4-E2B-it at 4adf157 (not gated) goes to a plain
# folder on thesis_work. train_d3.py and heldout_eval.py take the causal path (no prefix mask, no H/L split) because
# Gemma's config has no prefix_lm. Smoke first (2 steps, stub judge: causal self-check), then 40 steps, then base and
# the last checkpoint on our 40 and DFM's test split. Start with nohup:
#   nohup env PYTHONUNBUFFERED=1 bash /work/code/experiments/grpo/gemma264-chain.sh > /work/gemma264-chain.log 2>&1 &
set -euo pipefail
PORT=${PORT:-8100}
PY=/work/thesis_work/venv-grpo/bin/python
T=/work/code/experiments/grpo/train_d3.py
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
SHA=4adf15748de9e1a0097b6274cee9c15836c41c37
G=/work/thesis_work/models/gemma-4-E2B-it-4adf157
# "-eager": second attempt after the sdpa NaN fix (2026-11-27); the first run's folders stay as they are
RUN=grpo-gemma4e2b-dfm264-s42-eager
SMOKE=grpo-gemma4e2b-smoke-eager
CK=/work/code/data/grpo/$RUN/trainer
BASE=gemma4e2b-4adf157
# GRPO-DFM264's flags (grpo264-chain.sh); only the model, run id and --max-steps differ
FLAGS="--hrm-dir /work/hrm-text-rlvr --model $G --revision none --doc dfm-scen --split $SETS/dfm264-split.json --add-prompts $SETS/dfm264-add-prompts.jsonl --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed 42 --report-to none"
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
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/venv-decider/bin/python /work/hrm-text-rlvr/train_grpo.py $SETS/dfm264-split.json $SETS/dfm264-add-prompts.jsonl $SETS/run3-split.json $SETS/dfmtest-split.json > /dev/null
test ! -e /work/code/data/grpo/$RUN
test ! -e /work/code/data/grpo/$SMOKE
for t in scen-base-$BASE dfmtest-base-$BASE; do test ! -e /work/code/data/grpo/heldout/heldout-$t.jsonl; done
echo "code $(git -C /work/code rev-parse --short HEAD) | GPU ${CUDA_VISIBLE_DEVICES:-all} $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1) | port $PORT"
df -h /work/thesis_work | tail -n 1

echo "[$(date -u +%T)] 1/5 Gemma 4 E2B at ${SHA:0:7} to $G"
if [ ! -e $G/config.json ]; then
  $PY -c "
from huggingface_hub import snapshot_download
snapshot_download('google/gemma-4-E2B-it', revision='$SHA', local_dir='$G')
"
  echo $SHA > $G/REVISION
fi
test "$(cat $G/REVISION)" = $SHA
du -sh $G

echo "[$(date -u +%T)] 2/5 smoke: 2 steps, stub judge"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $T $FLAGS --judge-url stub --run-id $SMOKE --max-steps 2 > /work/$SMOKE.log 2>&1
grep -E "^\[self-check\]|^\[precision\]" /work/$SMOKE.log
# a NaN gradient (the first run, 2026-11-27) shows only from step 3 on, after the smoke run: stop here instead
$PY -c "
import json, math
rows = [json.loads(x) for x in open('/work/code/data/grpo/$SMOKE/train-log.jsonl') if x.strip()]
g = [r['grad_norm'] for r in rows if 'grad_norm' in r]
print('[smoke] grad_norm', g)
assert g and all(math.isfinite(float(x)) for x in g), 'non-finite grad_norm in the smoke run'
"

echo "[$(date -u +%T)] 3/5 judge dfm-scen"
/work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port $PORT --doc dfm-scen > /work/judge-$RUN.log 2>&1 &
JPID=$!
wait_judge

echo "[$(date -u +%T)] 4/5 training"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $T $FLAGS --judge-url http://127.0.0.1:$PORT --run-id $RUN --save-steps 20 --trigger-step 20 --trigger-max 0.5 --max-steps 40 --stream-judge > /work/$RUN.log 2>&1
# the ceiling trigger may stop the run at step 20 (more than half the groups dead): then checkpoint 20 is evaluated
if [ -e $CK/checkpoint-40/config.json ]; then S=40; else S=20; fi
test -e $CK/checkpoint-$S/config.json
mkdir -p /work/thesis_work/models/$RUN/trainer
cp -r $CK/checkpoint-$S /work/thesis_work/models/$RUN/trainer/
echo "  evaluating checkpoint $S"

echo "[$(date -u +%T)] 5/5 base and checkpoint $S on our 40 and DFM's test split"
for pair in scen:run3 dfmtest:dfmtest; do   # tag prefix : split file
  p=${pair%%:*}
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --judge-url http://127.0.0.1:$PORT --doc dfm-scen --split $SETS/${pair#*:}-split.json --base-model $G --base-revision none --tag $p-base-$BASE > /work/heldout-$p-base-$BASE.log 2>&1
  echo "[$(date -u +%T)] base $p done"
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --judge-url http://127.0.0.1:$PORT --doc dfm-scen --split $SETS/${pair#*:}-split.json --base-model $G --base-revision none --model $CK/checkpoint-$S --tag $p-gemma4e2b264-ckpt$S > /work/heldout-$p-gemma4e2b264-ckpt$S.log 2>&1
  echo "[$(date -u +%T)] checkpoint $S $p done"
done
echo "[$(date -u +%T)] all done"
