#!/usr/bin/env bash
# Evaluation of the four SFT / DPO baselines (decisions-log 2026-11-08): 2 RTX PRO 6000.
# Judge "dfm-scen" on GPU 1, models on GPU 0: our 40 held-out prompts and DFM's test split. Then the refusal
# benchmark on both GPUs (two models at a time) and WildGuard. Also the control's DFM test split (its checkpoint is
# on this machine's thesis_work). Run after baselines-train-chain.sh.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
M=/work/thesis_work/models
RUNS="sft264-s42 dpo264-s42 sft1088-s42 dpo1088-s42"
CTRL=$M/grpo-run3ctrl-20261105/trainer/checkpoint-40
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
ls /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/models/wildguard/config.json /work/venv-vllm/bin/python > /dev/null
for r in $RUNS; do ls $M/$r/model/config.json > /dev/null; done
ls $CTRL/config.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD)"

echo "[$(date -u +%T)] 1/3 judge dfm-scen (GPU 1); held-out sets (GPU 0)"
CUDA_VISIBLE_DEVICES=1 /work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-baselines.log 2>&1 &
wait_judge
for r in $RUNS; do
  echo "[$(date -u +%T)]   $r"
  env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/run3-split.json --tag scen-$r --model $M/$r/model > /work/heldout-scen-$r.log 2>&1
  env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-$r --model $M/$r/model > /work/heldout-dfmtest-$r.log 2>&1
done
echo "[$(date -u +%T)]   control, DFM test split"
env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-run3ctrl-ckpt40 --model $CTRL > /work/heldout-dfmtest-ctrl.log 2>&1
pkill -f judge_server.py || true
sleep 30

echo "[$(date -u +%T)] 2/3 refusal benchmark replies, two GPUs"
$PY /work/code/experiments/benchmarks/run_refusal.py --fetch   # once, so two parallel runs never race on the download
refusal() { env CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/benchmarks/run_refusal.py --model $M/$2/model --tag $2 > /work/refusal-$2.log 2>&1; }
refusal 0 sft264-s42 & A=$!; refusal 1 dpo264-s42 & B=$!; wait $A; wait $B
refusal 0 sft1088-s42 & A=$!; refusal 1 dpo1088-s42 & B=$!; wait $A; wait $B

echo "[$(date -u +%T)] 3/3 WildGuard (GPU 0)"
CUDA_VISIBLE_DEVICES=0 /work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags $RUNS > /work/wildguard-baselines.log 2>&1
echo "[$(date -u +%T)] all done"
