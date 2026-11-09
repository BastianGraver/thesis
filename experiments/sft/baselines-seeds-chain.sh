#!/usr/bin/env bash
# SFT-264 and DPO-264 seeds 43 and 44 (decisions-log 2026-11-08 / 2026-11-09): 2 RTX PRO 6000.
# Training: seed 43 on GPU 0, seed 44 on GPU 1 (SFT then DPO from that seed's SFT model). Then the evaluations as
# baselines-eval-chain.sh: judge dfm-scen on GPU 1, both held-out sets on GPU 0, refusal two at a time, WildGuard.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
S=/work/code/experiments/sft
H=/work/code/experiments/grpo/heldout_eval.py
SETS=/work/code/experiments/grpo/sets
M=/work/thesis_work/models
RUNS="sft264-s43 dpo264-s43 sft264-s44 dpo264-s44"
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
ls /work/hrm-text-rlvr/train_grpo.py $S/dfm-routing.json /work/thesis_work/models/pplx-decider-v1.1-27b/config.json /work/thesis_work/models/wildguard/config.json /work/venv-vllm/bin/python > /dev/null
for r in $RUNS; do test ! -e /work/code/data/sft/$r; done
echo "code $(git -C /work/code rev-parse --short HEAD)"

queue() {   # $1 GPU, $2 seed
  local g=$1 s=$2
  export CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  echo "[$(date -u +%T)] GPU $g: SFT-264 seed $s"
  $PY $S/train_sft.py --hrm-dir /work/hrm-text-rlvr --run-id sft264-s$s --seed $s --save > /work/sft264-s$s.log 2>&1
  mkdir -p $M/sft264-s$s && cp -r /work/code/data/sft/sft264-s$s/model /work/code/data/sft/sft264-s$s/meta.json $M/sft264-s$s/
  echo "[$(date -u +%T)] GPU $g: DPO-264 seed $s"
  $PY $S/train_dpo.py --hrm-dir /work/hrm-text-rlvr --run-id dpo264-s$s --seed $s --sft-model /work/code/data/sft/sft264-s$s/model --save > /work/dpo264-s$s.log 2>&1
  mkdir -p $M/dpo264-s$s && cp -r /work/code/data/sft/dpo264-s$s/model /work/code/data/sft/dpo264-s$s/meta.json $M/dpo264-s$s/
  echo "[$(date -u +%T)] GPU $g: done"
}
queue 0 43 & A=$!
queue 1 44 & B=$!
wait $A
wait $B

echo "[$(date -u +%T)] judge dfm-scen (GPU 1); held-out sets (GPU 0)"
CUDA_VISIBLE_DEVICES=1 /work/thesis_work/venv-decider/bin/python /work/code/experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 --doc dfm-scen > /work/judge-baseline-seeds.log 2>&1 &
wait_judge
for r in $RUNS; do
  echo "[$(date -u +%T)]   $r"
  env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/run3-split.json --tag scen-$r --model $M/$r/model > /work/heldout-scen-$r.log 2>&1
  env CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $H --doc dfm-scen --split $SETS/dfmtest-split.json --tag dfmtest-$r --model $M/$r/model > /work/heldout-dfmtest-$r.log 2>&1
done
pkill -f judge_server.py || true
sleep 30

echo "[$(date -u +%T)] refusal benchmark replies, two GPUs"
$PY /work/code/experiments/benchmarks/run_refusal.py --fetch   # once, so two parallel runs never race on the download
refusal() { env CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY /work/code/experiments/benchmarks/run_refusal.py --model $M/$2/model --tag $2 > /work/refusal-$2.log 2>&1; }
refusal 0 sft264-s43 & A=$!; refusal 1 dpo264-s43 & B=$!; wait $A; wait $B
refusal 0 sft264-s44 & A=$!; refusal 1 dpo264-s44 & B=$!; wait $A; wait $B

echo "[$(date -u +%T)] WildGuard (GPU 0)"
CUDA_VISIBLE_DEVICES=0 /work/venv-vllm/bin/python /work/code/experiments/benchmarks/classify_wildguard.py --tags $RUNS > /work/wildguard-baseline-seeds.log 2>&1
echo "[$(date -u +%T)] all done"
