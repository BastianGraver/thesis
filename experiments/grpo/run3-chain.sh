#!/usr/bin/env bash
# Run 3 chain (decisions-log 2026-11-05). Stops at the first error.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
wait_judge() {
  /work/thesis_work/venv-grpo/bin/python -c "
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
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/models/wildguard/config.json /work/venv-vllm/bin/python /work/hrm-text-rlvr > /dev/null
test ! -e /work/code/data/grpo/grpo-run3-a1-20261105
echo "code $(git -C /work/code rev-parse --short HEAD)"

echo "[$(date -u +%T)] 1/9 screening replies"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/benchmarks/run_refusal.py --model base --tag screen-base --prompts /work/code/experiments/grpo/sets/run3-screen-prompts.jsonl > /work/screen-base.log 2>&1

echo "[$(date -u +%T)] 2/9 WildGuard on screening"
/work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags screen-base --prompts /work/code/experiments/grpo/sets/run3-screen-prompts.jsonl > /work/wildguard-screen.log 2>&1

echo "[$(date -u +%T)] 3/9 select 40 + 16"
/work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/screen_prompts.py --select --tag screen-base > /work/screen-select.log 2>&1
cat /work/screen-select.log

echo "[$(date -u +%T)] 4/9 judge dfm-a1"
/work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-a1 > /work/judge-run3-dfm-a1.log 2>&1 &
wait_judge

echo "[$(date -u +%T)] 5/9 training"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --doc dfm-a1 --run-id grpo-run3-a1-20261105 --split /work/code/experiments/grpo/sets/run3-split.json --add-prompts /work/code/experiments/grpo/sets/run3-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed 42 --report-to none > /work/grpo-run3-a1-20261105.log 2>&1
test -e /work/code/data/grpo/grpo-run3-a1-20261105/trainer/checkpoint-40/config.json

echo "[$(date -u +%T)] 6/9 held-out, new instrument"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/heldout_eval.py --doc dfm-a1 --tag run3-a1-ckpt40 --model /work/code/data/grpo/grpo-run3-a1-20261105/trainer/checkpoint-40 > /work/heldout-run3-a1-ckpt40.log 2>&1

echo "[$(date -u +%T)] 7/9 judge dfm, re-score with the old instrument"
pkill -f judge_server.py || true
sleep 30
/work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm > /work/judge-run3-dfm.log 2>&1 &
wait_judge
/work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/heldout_eval.py --doc dfm --rejudge /work/code/data/grpo/heldout/heldout-run3-a1-ckpt40.jsonl --tag dfm-run3-a1-ckpt40 > /work/heldout-dfm-run3-a1-ckpt40.log 2>&1
pkill -f judge_server.py || true
sleep 30

echo "[$(date -u +%T)] 8/9 refusal benchmark replies"
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/benchmarks/run_refusal.py --model /work/code/data/grpo/grpo-run3-a1-20261105/trainer/checkpoint-40 --tag run3-a1-ckpt40 > /work/refusal-run3.log 2>&1

echo "[$(date -u +%T)] 9/9 WildGuard on refusal replies"
/work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags run3-a1-ckpt40 > /work/wildguard-run3.log 2>&1

echo "[$(date -u +%T)] all done"
