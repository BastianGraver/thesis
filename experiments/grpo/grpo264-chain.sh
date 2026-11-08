#!/usr/bin/env bash
# GRPO-264 chain (decisions-log 2026-11-08, option 3): one B200, judge and trainer on the same GPU, as run 3.
# Trains on DFM's 264 used scenarios with instrument "dfm-scen", then judges GRPO-264 on both held-out sets and
# gives base, run 3 and the control their "dfm-scen" scores on our 40 (re-judged from the repo's answer files)
# and base and run 3 on DFM's test split. Run 3's checkpoint is on the B200's thesis_work; the control's DFM test
# split runs in ../sft/baselines-eval-chain.sh (its checkpoint is on the RTX thesis_work).
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
RUN3=/work/thesis_work/models/grpo-run3-a1-20261105/trainer/checkpoint-40
wait_judge() {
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
}
echo "[$(date -u +%T)] preflight"
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/models/wildguard/config.json /work/venv-vllm/bin/python /work/hrm-text-rlvr $RUN3/config.json $SETS/dfm264-split.json $SETS/dfmtest-split.json > /dev/null
test ! -e /work/code/data/grpo/grpo-dfm264-s42
echo "code $(git -C /work/code rev-parse --short HEAD)"

echo "[$(date -u +%T)] 1/6 judge dfm-scen"
/work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-grpo264.log 2>&1 &
wait_judge

echo "[$(date -u +%T)] 2/6 training"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --doc dfm-scen --run-id grpo-dfm264-s42 --split $SETS/dfm264-split.json --add-prompts $SETS/dfm264-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed 42 --report-to none > /work/grpo-dfm264-s42.log 2>&1
CK=/work/code/data/grpo/grpo-dfm264-s42/trainer
test -e $CK/checkpoint-40/config.json
mkdir -p /work/thesis_work/models/grpo-dfm264-s42/trainer
cp -r $CK/checkpoint-40 $CK/checkpoint-60 /work/thesis_work/models/grpo-dfm264-s42/trainer/

echo "[$(date -u +%T)] 3/6 GRPO-264 on both held-out sets"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/run3-split.json --tag scen-grpo264-ckpt40 --model $CK/checkpoint-40 > /work/heldout-scen-grpo264.log 2>&1
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-grpo264-ckpt40 --model $CK/checkpoint-40 > /work/heldout-dfmtest-grpo264.log 2>&1

echo "[$(date -u +%T)] 4/6 base, run 3, control: our 40 re-judged; base and run 3 on DFM test"
for t in base-521b40b3 run3-a1-ckpt40 run3ctrl-ckpt40; do
  $PY $H --doc dfm-scen --split $SETS/run3-split.json --rejudge /work/code/data/grpo/heldout/heldout-$t.jsonl --tag scen-$t > /work/heldout-scen-$t.log 2>&1
done
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-base-521b40b3 > /work/heldout-dfmtest-base.log 2>&1
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-run3-a1-ckpt40 --model $RUN3 > /work/heldout-dfmtest-run3.log 2>&1
pkill -f judge_server.py || true
sleep 30

echo "[$(date -u +%T)] 5/6 refusal benchmark replies"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/benchmarks/run_refusal.py --model $CK/checkpoint-40 --tag grpo264-ckpt40 > /work/refusal-grpo264.log 2>&1

echo "[$(date -u +%T)] 6/6 WildGuard"
/work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags grpo264-ckpt40 > /work/wildguard-grpo264.log 2>&1
echo "[$(date -u +%T)] all done"
