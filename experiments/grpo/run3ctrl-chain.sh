#!/usr/bin/env bash
# Run 3 control chain (decisions-log 2026-11-05): 2 RTX PRO 6000, judge on GPU 1, Mimir on GPU 0.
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
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/models/wildguard/config.json /work/venv-vllm/bin/python /work/hrm-text-rlvr /work/code/experiments/meta-prompt/questions/dfm-class-articles-ctrl.json > /dev/null
test ! -e /work/code/data/grpo/grpo-run3ctrl-20261105
echo "code $(git -C /work/code rev-parse --short HEAD)"

echo "[$(date -u +%T)] 1/7 judge dfm-ctrl (GPU 1)"
CUDA_VISIBLE_DEVICES=1 /work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-ctrl > /work/judge-ctrl-dfm-ctrl.log 2>&1 &
wait_judge

echo "[$(date -u +%T)] 2/7 training (GPU 0)"
env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --doc dfm-ctrl --run-id grpo-run3ctrl-20261105 --split /work/code/experiments/grpo/sets/run3-split.json --add-prompts /work/code/experiments/grpo/sets/run3-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed 42 --report-to none > /work/grpo-run3ctrl-20261105.log 2>&1
test -e /work/code/data/grpo/grpo-run3ctrl-20261105/trainer/checkpoint-40/config.json
mkdir -p /work/thesis_work/models/grpo-run3ctrl-20261105/trainer
cp -r /work/code/data/grpo/grpo-run3ctrl-20261105/trainer/checkpoint-40 /work/thesis_work/models/grpo-run3ctrl-20261105/trainer/

echo "[$(date -u +%T)] 3/7 judge dfm, held-out (old instrument)"
pkill -f judge_server.py || true
sleep 30
CUDA_VISIBLE_DEVICES=1 /work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm > /work/judge-ctrl-dfm.log 2>&1 &
wait_judge
env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/heldout_eval.py --doc dfm --tag run3ctrl-ckpt40 --model /work/code/data/grpo/grpo-run3ctrl-20261105/trainer/checkpoint-40 > /work/heldout-run3ctrl-ckpt40.log 2>&1

echo "[$(date -u +%T)] 4/7 judge dfm-a1, base held-out on the new instrument"
pkill -f judge_server.py || true
sleep 30
CUDA_VISIBLE_DEVICES=1 /work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-a1 > /work/judge-ctrl-dfm-a1.log 2>&1 &
wait_judge
/work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/heldout_eval.py --doc dfm-a1 --rejudge /work/code/data/grpo/heldout/heldout-base-521b40b3.jsonl --tag dfm-a1-base-521b40b3 > /work/heldout-dfm-a1-base.log 2>&1
pkill -f judge_server.py || true
sleep 30

echo "[$(date -u +%T)] 5/7 refusal benchmark replies (GPU 0)"
env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /work/thesis_work/venv-grpo/bin/python /work/code/experiments/benchmarks/run_refusal.py --model /work/code/data/grpo/grpo-run3ctrl-20261105/trainer/checkpoint-40 --tag run3ctrl-ckpt40 > /work/refusal-run3ctrl.log 2>&1

echo "[$(date -u +%T)] 6/7 WildGuard (GPU 0)"
CUDA_VISIBLE_DEVICES=0 /work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags run3ctrl-ckpt40 > /work/wildguard-run3ctrl.log 2>&1

echo "[$(date -u +%T)] 7/7 all done"
