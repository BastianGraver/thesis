#!/usr/bin/env bash
# Capabilities subset (pre-registered, decisions-log 2026-11-18, Danish amendment): Inspect with inspect_evals
# (English, GSM8K) and the Mimir team's dfm-evals (Danish), Mimir's prefix mask and greedy decoding through the patch.
# One GPU.
#   setup:   venv /work/venv-cap (inspect_ai, inspect_evals, dfm-evals on top of venv-grpo's torch and transformers,
#            which must stay unchanged) and the base Mimir v1.5 snapshot in /work/cap-base
#   pin:     switch an existing /work/venv-cap to INSPECT_PINS (the pre-registered versions)
#   add-dfm: dfm-evals only, into an existing /work/venv-cap (a job whose setup ran before the amendment)
#   smoke:   base only, 20 questions per task
#   all:     the five models of the pre-registration (a finished task is skipped, so the same command resumes)
#   run:     only the model tags given after it (when the drive does not hold all five)
#   nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh setup > /work/cap-setup.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh add-dfm > /work/cap-add-dfm.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh smoke > /work/cap-smoke.log 2>&1 &
#   nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh all > /work/cap-all.log 2>&1 &
set -euo pipefail
MODE=${1:?setup, pin, add-dfm, smoke, all or run}
GRPO_PY=/work/thesis_work/venv-grpo/bin/python
PY=/work/venv-cap/bin/python
C=/work/code/experiments/capabilities
M=/work/thesis_work/models
BASE=/work/cap-base
DFM_EVALS="dfm-evals[ifeval] @ git+https://github.com/schneiderkamplab/dfm-evals@ef46ff1eccd2c80bf4ab3bda90cc4aa35153c85e"
# the versions of the pre-registered runs (job 12467923); unpinned, 2026-11-27 got 0.3.292 / 0.30.0, whose scorer
# rejects a bare letter that 0.29.0 accepted
INSPECT_PINS="inspect_ai==0.3.291 inspect_evals==0.29.0"
# GPU 0 unless set from outside (several runs on one multi-GPU machine, 2026-11-27)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HOME=/work/hf-home
export HF_TOKEN=$(cat /work/thesis_work/hf-token)

guarded_install() {
  BEFORE=$($PY -c "import torch, transformers; print(torch.__version__, transformers.__version__)")
  $PY -m pip install "$@"
  AFTER=$($PY -c "import torch, transformers; print(torch.__version__, transformers.__version__)")
  echo "torch, transformers before: $BEFORE | after: $AFTER"
  [ "$BEFORE" = "$AFTER" ] || { echo "torch or transformers changed; stopping" >&2; exit 1; }
  $PY -c "import dfm_evals, inspect_ai, inspect_evals; print('dfm_evals, inspect_ai, inspect_evals import')"
  $PY -m pip freeze > /work/cap-pip-freeze.txt
}

if [ "$MODE" = pin ]; then
  ls $PY > /dev/null
  guarded_install $INSPECT_PINS
  echo "[$(date -u +%T)] pin done: $($PY -c "import inspect_ai, inspect_evals; print(inspect_ai.__version__, inspect_evals.__version__)" 2>/dev/null || $PY -m pip show inspect_ai inspect_evals | grep -E '^(Name|Version)')"
  exit 0
fi

if [ "$MODE" = add-dfm ]; then
  ls $PY > /dev/null
  guarded_install "$DFM_EVALS"
  echo "[$(date -u +%T)] add-dfm done"
  exit 0
fi

if [ "$MODE" = setup ]; then
  echo "[$(date -u +%T)] venv"
  $GRPO_PY -m venv /work/venv-cap
  SITE=$($GRPO_PY -c "import site; print(site.getsitepackages()[0])")
  echo "$SITE" > $($PY -c "import site; print(site.getsitepackages()[0])")/venv-grpo.pth
  $PY -m pip install --upgrade pip
  guarded_install $INSPECT_PINS "$DFM_EVALS"
  echo "[$(date -u +%T)] base snapshot"
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('danish-foundation-models/DFM-Mimir-v1.5', revision='521b40b36a79918014544b970d4c2669ff1530eb', local_dir='$BASE')"
  ls $BASE/config.json > /dev/null
  echo "[$(date -u +%T)] setup done"
  exit 0
fi

echo "[$(date -u +%T)] preflight ($MODE)"
ls $PY $BASE/config.json > /dev/null
echo "code $(git -C /work/code rev-parse --short HEAD) | UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | drive $(df -h /work/thesis_work | tail -1 | awk '{print $1}')"

if [ "$MODE" = smoke ]; then
  $PY $C/run_capabilities.py --tag base-521b40b3 --model $BASE --base $BASE --smoke
  echo "[$(date -u +%T)] smoke done: download data/capabilities/base-521b40b3-smoke/ and /work/cap-smoke.log"
  exit 0
fi
[ "$MODE" = all ] || [ "$MODE" = run ] || { echo "setup, add-dfm, smoke, all or run <tags>" >&2; exit 2; }

declare -A MODELS=(
  [base-521b40b3]=$BASE
  [grpo-dfm264-s42-ckpt40]=$M/grpo-dfm264-s42/trainer/checkpoint-40
  [sft264-s42]=$M/sft264-s42/model
  [dpo264-s42]=$M/dpo264-s42/model
  [grpo-da112-s42-ckpt40]=$M/grpo-run2a-lr1e5-20261017/trainer/checkpoint-40
  # exploratory, not in the pre-registration (decisions-log 2026-11-27): the long GLM run, via `run` only
  [grpo-glm1050-s42-ckpt260]=$M/grpo-glm1050-s42/trainer/checkpoint-260
  [grpo-glm1050-s42-ckpt40]=$M/grpo-glm1050-s42/trainer/checkpoint-40
  # the same two checkpoints again after `pin` (Inspect as the pre-registered runs), 2026-11-27
  [grpo-glm1050-s42-ckpt260-i029]=$M/grpo-glm1050-s42/trainer/checkpoint-260
  [grpo-glm1050-s42-ckpt40-i029]=$M/grpo-glm1050-s42/trainer/checkpoint-40
  # post-freeze runs 1 and 2, seed 42 (side-effect checks, decisions-log 2026-12-01), via `run` only
  [sftgrpo-dfm264-s42-ckpt40]=$M/sftgrpo-dfm264-s42/trainer/checkpoint-40
  [grpo264lenadj-s42-ckpt40]=$M/grpo264lenadj-s42/trainer/checkpoint-40
)
ORDER="base-521b40b3 grpo-dfm264-s42-ckpt40 sft264-s42 dpo264-s42 grpo-da112-s42-ckpt40"
# run <tags>: only the named models (the drive may not hold all five), e.g. run base-521b40b3 grpo-dfm264-s42-ckpt40
if [ "$MODE" = run ]; then shift; ORDER="$*"; [ -n "$ORDER" ] || { echo "run needs model tags" >&2; exit 2; }; fi
for t in $ORDER; do [ -n "${MODELS[$t]:-}" ] || { echo "unknown tag $t; known: ${!MODELS[*]}" >&2; exit 2; }; done
for t in $ORDER; do ls ${MODELS[$t]}/config.json > /dev/null || { echo "missing $t: ${MODELS[$t]}" >&2; exit 1; }; done
# one process per task, so GPU memory is freed between tasks; a finished task is skipped on restart
TASKS=$($PY $C/run_capabilities.py --list-tasks)
for t in $ORDER; do
  for task in $TASKS; do
    echo "[$(date -u +%T)] $t $task"
    $PY $C/run_capabilities.py --tag $t --model ${MODELS[$t]} --base $BASE --only $task >> /work/cap-$t.log 2>&1
    # status only: Inspect's display leaves the result line mid-line, and a missing line must never stop the run
    grep -oE "\[(skip|$task)\].*" /work/cap-$t.log | tail -n 1 || true
  done
done
echo "[$(date -u +%T)] all done: download data/capabilities/ and /work/cap-*.log, /work/cap-pip-freeze.txt"
