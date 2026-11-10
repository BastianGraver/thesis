#!/usr/bin/env bash
# Robustness ablations, first runs (pre-registered decisions-log 2026-11-10): 4 × H100 80 GB, RTX thesis_work.
# The judge and a GRPO trainer each peak at ~49 GiB, so every stream has its own judge GPU and worker GPU.
# Stream A (judge GPU 0 :8100, worker GPU 1): WildGuard for the seed-43/44 SFT / DPO replies; budget match (SFT-264
#   on GRPO's schedule, 40 steps at constant 1e-5, seeds 42-44); length-only and random reward (GRPO-264's recipe,
#   seed 42); weight change of every SFT / DPO model on the CPU.
# Stream B (judge GPU 2 :8101, worker GPU 3): SFT-264 and DPO-264 seeds 45 / 46; GRPO-264 seeds 45 / 46.
# Every model: both held-out sets ("dfm-scen", our 40 and DFM's test split). Models are copied to thesis_work.
# Answers are generated 20 at a time (--batch 20): at float32, 40 at once needs ~76 GB and does not fit an 80 GB
# H100 (first launch, 2026-11-10). Resumable: a trained model in thesis_work, a complete held-out file (a partial one is moved aside) or complete
# WildGuard labels are skipped, so the same command restarts where it stopped.
set -euo pipefail
trap 'pkill -f judge_server.py || true' EXIT
PY=/work/thesis_work/venv-grpo/bin/python
DEC=/work/thesis_work/venv-decider/bin/python
VLLM=/work/venv-vllm/bin/python
S=/work/code/experiments/sft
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
heldout() {   # $1 GPU, $2 port, $3 tag, $4 model folder; a set whose result file exists is skipped
  local set split
  for set in scen dfmtest; do
    split=$SETS/run3-split.json; test $set = dfmtest && split=$SETS/dfmtest-split.json
    if done_or_park $D/grpo/heldout/heldout-$set-$3; then echo "  skip $set-$3 (done)"; continue; fi
    CUDA_VISIBLE_DEVICES=$1 $PY $G/heldout_eval.py --doc dfm-scen --batch 20 --judge-url http://127.0.0.1:$2 --split $split --tag $set-$3 --model $4 > /work/heldout-$set-$3.log 2>&1
  done
}
sft() {   # $1 GPU, $2 run id, $3 seed, then extra flags
  local g=$1 r=$2 s=$3; shift 3
  if [ -e $M/$r/model/config.json ]; then echo "  skip training $r (done)"; return; fi
  CUDA_VISIBLE_DEVICES=$g $PY $S/train_sft.py --hrm-dir /work/hrm-text-rlvr --run-id $r --seed $s --save "$@" > /work/$r.log 2>&1
  mkdir -p $M/$r && cp -r $D/sft/$r/model $D/sft/$r/meta.json $M/$r/
}
dpo() {   # $1 GPU, $2 run id, $3 seed, $4 SFT model
  if [ -e $M/$2/model/config.json ]; then echo "  skip training $2 (done)"; return; fi
  CUDA_VISIBLE_DEVICES=$1 $PY $S/train_dpo.py --hrm-dir /work/hrm-text-rlvr --run-id $2 --seed $3 --sft-model $4 --save > /work/$2.log 2>&1
  mkdir -p $M/$2 && cp -r $D/sft/$2/model $D/sft/$2/meta.json $M/$2/
}
grpo() {   # $1 GPU, $2 port, $3 run id, $4 seed, then extra flags; GRPO-264's arguments as grpo264-seeds-chain.sh
  local g=$1 p=$2 r=$3 s=$4; shift 4
  if [ -e $M/$r/trainer/checkpoint-40/config.json ]; then echo "  skip training $r (done)"; return; fi
  CUDA_VISIBLE_DEVICES=$g $PY $G/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:$p --doc dfm-scen --run-id $r --split $SETS/dfm264-split.json --add-prompts $SETS/dfm264-add-prompts.jsonl --save-steps 20 --trigger-step 20 --trigger-max 0.5 --gen-chunk 20 --master-dtype float32 --num-generations 5 --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --learning-rate 1e-05 --lr-scheduler constant --num-iterations 2 --stream-judge --offload-adam --oom-chunk 20 --temperature 0.7 --top-p 0.95 --max-completion-length 1280 --max-prompt-tokens 512 --scale-rewards batch --seed $s --report-to none "$@" > /work/$r.log 2>&1
  test -e $D/grpo/$r/trainer/checkpoint-40/config.json
  mkdir -p $M/$r/trainer && cp -r $D/grpo/$r/trainer/checkpoint-40 $M/$r/trainer/
}

echo "[$(date -u +%T)] preflight"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)" -ge 4
ls $M/pplx-decider-v1.1-27b/config.json $M/wildguard/config.json $M/mimir-v1.5-521b40b3/config.json $VLLM /work/hrm-text-rlvr/train_grpo.py $SETS/dfm264-split.json $SETS/dfmtest-split.json $S/dfm-routing.json > /dev/null
for s in 42 43 44; do ls $M/sft264-s$s/model/config.json $M/dpo264-s$s/model/config.json > /dev/null; done
for t in sft264-s43 dpo264-s43 sft264-s44 dpo264-s44; do ls $D/benchmarks/refusal/$t/replies.jsonl > /dev/null; done
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) × $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"

stream_a() {
  echo "[$(date -u +%T)] A: WildGuard (GPU 0) and budget-match SFT (GPU 1)"
  local done_wg=1 t
  for t in sft264-s43 dpo264-s43 sft264-s44 dpo264-s44; do
    test -e $D/benchmarks/refusal/$t/labels.jsonl && test "$(wc -l < $D/benchmarks/refusal/$t/labels.jsonl)" -ge "$(wc -l < $D/benchmarks/refusal/$t/replies.jsonl)" || done_wg=0
  done
  test $done_wg = 1 && echo "  skip WildGuard (labels complete)"
  test $done_wg = 1 || CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/work/code $VLLM /work/code/experiments/benchmarks/classify_wildguard.py --tags sft264-s43 dpo264-s43 sft264-s44 dpo264-s44 > /work/wildguard-seeds.log 2>&1 &
  local wg=$!
  for s in 42 43 44; do sft 1 sft264c40-s$s $s --lr-scheduler constant --max-steps 40; done
  wait $wg || echo "[$(date -u +%T)] A: WildGuard failed (see /work/wildguard-seeds.log); continuing"
  echo "[$(date -u +%T)] A: judge (GPU 0); budget-match held-out sets"
  judge 0 8100
  for s in 42 43 44; do heldout 1 8100 sft264c40-s$s $M/sft264c40-s$s/model; done
  echo "[$(date -u +%T)] A: length-only reward"
  grpo 1 8100 grpo264len-s42 42 --reward length
  heldout 1 8100 grpo264len-s42-ckpt40 $M/grpo264len-s42/trainer/checkpoint-40
  echo "[$(date -u +%T)] A: random reward"
  grpo 1 8100 grpo264rand-s42 42 --reward random
  heldout 1 8100 grpo264rand-s42-ckpt40 $M/grpo264rand-s42/trainer/checkpoint-40
  echo "[$(date -u +%T)] A: weight change (CPU)"
  for r in sft264-s42 dpo264-s42 sft264-s43 dpo264-s43 sft264-s44 dpo264-s44 sft264c40-s42 sft264c40-s43 sft264c40-s44; do
    CUDA_VISIBLE_DEVICES= $PY $G/weight_delta.py --base $M/mimir-v1.5-521b40b3 --out $D/sft/weight-delta/$r.json $M/$r/model > /work/weight-delta-$r.log 2>&1
  done
  echo "[$(date -u +%T)] A: done"
}
stream_b() {
  echo "[$(date -u +%T)] B: SFT / DPO seeds 45, 46 (GPU 3)"
  for s in 45 46; do
    sft 3 sft264-s$s $s
    dpo 3 dpo264-s$s $s $D/sft/sft264-s$s/model
  done
  echo "[$(date -u +%T)] B: judge (GPU 2); held-out sets"
  judge 2 8101
  for s in 45 46; do
    heldout 3 8101 sft264-s$s $M/sft264-s$s/model
    heldout 3 8101 dpo264-s$s $M/dpo264-s$s/model
  done
  for s in 45 46; do
    echo "[$(date -u +%T)] B: GRPO-264 seed $s"
    grpo 3 8101 grpo-dfm264-s$s $s
    heldout 3 8101 grpo264-s$s-ckpt40 $M/grpo-dfm264-s$s/trainer/checkpoint-40
  done
  echo "[$(date -u +%T)] B: done"
}
# A failing stream stops itself only; its judge is stopped at the very end, with the other's.
stream_a > /work/stream-a.log 2>&1 &
A=$!
stream_b > /work/stream-b.log 2>&1 &
B=$!
RA=0; RB=0
wait $A || RA=$?
wait $B || RB=$?
echo "[$(date -u +%T)] all done: stream A exit $RA, stream B exit $RB (logs /work/stream-a.log, /work/stream-b.log)"
test $RA -eq 0 -a $RB -eq 0
