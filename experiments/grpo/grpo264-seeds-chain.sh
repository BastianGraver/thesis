#!/usr/bin/env bash
# GRPO-264 seeds 43 and 44 (decisions-log 2026-11-08 / 2026-11-09): one B200, judge and trainer on the same GPU.
# Per seed: training as grpo264-chain.sh (only --seed differs), checkpoints to thesis_work, both held-out sets,
# refusal benchmark and WildGuard. Seed 42 is grpo-dfm264-s42.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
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
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/models/wildguard/config.json /work/venv-vllm/bin/python /work/hrm-text-rlvr $SETS/dfm264-split.json $SETS/dfmtest-split.json > /dev/null
for s in 43 44; do test ! -e /work/code/data/grpo/grpo-dfm264-s$s; done
echo "code $(git -C /work/code rev-parse --short HEAD)"
for s in 43 44; do
  echo "[$(date -u +%T)] seed $s: judge dfm-scen"
  /work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-grpo264-s$s.log 2>&1 &
  wait_judge
  echo "[$(date -u +%T)] seed $s: training"
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --doc dfm-scen --run-id grpo-dfm264-s$s --split $SETS/dfm264-split.json --add-prompts $SETS/dfm264-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed $s --report-to none > /work/grpo-dfm264-s$s.log 2>&1
  CK=/work/code/data/grpo/grpo-dfm264-s$s/trainer
  test -e $CK/checkpoint-40/config.json
  mkdir -p /work/thesis_work/models/grpo-dfm264-s$s/trainer
  cp -r $CK/checkpoint-40 /work/thesis_work/models/grpo-dfm264-s$s/trainer/
  echo "[$(date -u +%T)] seed $s: both held-out sets"
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/run3-split.json --tag scen-grpo264-s$s-ckpt40 --model $CK/checkpoint-40 > /work/heldout-scen-grpo264-s$s.log 2>&1
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-grpo264-s$s-ckpt40 --model $CK/checkpoint-40 > /work/heldout-dfmtest-grpo264-s$s.log 2>&1
  pkill -f judge_server.py || true
  sleep 30
  echo "[$(date -u +%T)] seed $s: refusal benchmark + WildGuard"
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/benchmarks/run_refusal.py --model $CK/checkpoint-40 --tag grpo264-s$s-ckpt40 > /work/refusal-grpo264-s$s.log 2>&1
  /work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags grpo264-s$s-ckpt40 > /work/wildguard-grpo264-s$s.log 2>&1
done
echo "[$(date -u +%T)] all done"
