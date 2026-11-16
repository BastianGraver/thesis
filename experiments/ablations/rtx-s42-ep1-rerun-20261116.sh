#!/usr/bin/env bash
# SFT-264 / DPO-264 seed 42 trained again for its epoch-1 checkpoint (decisions-log 2026-11-16): the original
# checkpoint-17 was not kept, and the checkpoint curve's SFT / DPO side needs it. One RTX PRO 6000 per method, RTX
# thesis_work. Arguments as baselines-train-chain.sh on 2026-11-08 (train_sft / train_dpo defaults, --save, seed 42);
# DPO starts from SFT-264 seed 42's final model in thesis_work, as the original did. Run IDs sft264r-s42 / dpo264r-s42.
# Then: the final model compared with the original's (weight_delta.py), and checkpoint-17 evaluated on both held-out
# sets by rtx-ckpt-chain-20261110.sh (tags <set>-sft264r-s42-ep1 / <set>-dpo264r-s42-ep1).
#   nohup env PYTHONUNBUFFERED=1 bash rtx-s42-ep1-rerun-20261116.sh sft > /work/s42-ep1-sft.log 2>&1 &
set -euo pipefail
METHOD=${1:?sft or dpo}
PY=/work/thesis_work/venv-grpo/bin/python
S=/work/code/experiments/sft
M=/work/thesis_work/models
D=/work/code/data/sft
R=${METHOD}264r-s42
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0

echo "[$(date -u +%T)] preflight ($METHOD)"
ls /work/hrm-text-rlvr/train_grpo.py $S/dfm-routing.json $M/${METHOD}264-s42/model/config.json $M/sft264-s42/model/config.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | run $R | RTX thesis_work"

if [ -e $D/$R/trainer/checkpoint-17/config.json ] && [ -e $D/$R/model/config.json ]; then
  echo "[$(date -u +%T)] $R trained before, skip training"
elif [ $METHOD = sft ]; then
  echo "[$(date -u +%T)] training $R"
  $PY $S/train_sft.py --hrm-dir /work/hrm-text-rlvr --run-id $R --seed 42 --save > /work/$R.log 2>&1
elif [ $METHOD = dpo ]; then
  echo "[$(date -u +%T)] training $R from $M/sft264-s42/model"
  $PY $S/train_dpo.py --hrm-dir /work/hrm-text-rlvr --run-id $R --seed 42 --sft-model $M/sft264-s42/model --save > /work/$R.log 2>&1
else
  echo "method must be sft or dpo" >&2
  exit 2
fi
ls $D/$R/trainer/checkpoint-17/config.json $D/$R/model/config.json > /dev/null

echo "[$(date -u +%T)] final model against the original ${METHOD}264-s42"
CUDA_VISIBLE_DEVICES= $PY /work/code/experiments/grpo/weight_delta.py --base $M/${METHOD}264-s42/model --out $D/$R/weight-vs-original-final.json $D/$R/model > /work/weight-$R-final.log 2>&1
if $PY -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if all(g['share_changed'] == 0 for p in d['pairs'] for g in p['groups'].values()) else 1)" $D/$R/weight-vs-original-final.json; then
  echo "  final model identical to the original"
else
  echo "  final model NOT identical to the original (versions in $D/$R/meta.json)"
fi

echo "[$(date -u +%T)] epoch 1 on both held-out sets"
bash /work/code/experiments/ablations/rtx-ckpt-chain-20261110.sh $D/$R/trainer/checkpoint-17
echo "[$(date -u +%T)] all done"
