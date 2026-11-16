#!/usr/bin/env bash
# Clef setup on UCloud (decisions-log 2026-11-09 judge panel): download Cloudflare/clef (27B, Apache-2.0) into a plain
# folder on the RTX thesis_work, record the revision, and build its own venv (the card's tested versions: torch 2.11,
# transformers 5.10.2). Nothing from the download is imported or run here: its code (joint_schema_model.py) and
# configs are copied to /work/clef-review/ for Bastian to download and Claude to read before any use.
# The HF token is read from thesis_work/hf-token and never printed. Safe to run twice.
set -euo pipefail
TW=/work/thesis_work
DEST=$TW/models/clef
VENV=$TW/venv-clef

echo "[$(date -u +%T)] preflight"
test -s $TW/hf-token
df -h $TW | tail -1
echo "UCloud job ${UCLOUD_JOB_ID:-unknown} | $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) | thesis_work of this job"

echo "[$(date -u +%T)] venv $VENV"
test -x $VENV/bin/python || python3 -m venv $VENV
$VENV/bin/python -m pip install --quiet --upgrade pip
$VENV/bin/python -m pip install --quiet "torch==2.11.*" "transformers==5.10.2" "accelerate==1.15.0" "torchvision==0.26.0" safetensors huggingface_hub pillow
$VENV/bin/python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"

echo "[$(date -u +%T)] download Cloudflare/clef to $DEST (~55 GB)"
HF_TOKEN=$(cat $TW/hf-token) $VENV/bin/python -c "
from huggingface_hub import HfApi, snapshot_download
sha = HfApi().model_info('Cloudflare/clef').sha
snapshot_download('Cloudflare/clef', revision=sha, local_dir='$DEST')
open('$DEST/REVISION', 'w').write(sha + '\n')
print('revision', sha)
"
du -sh $DEST
# loading the processor needs every dependency the full load needs (accelerate and torchvision were missed on 12 Nov)
$VENV/bin/python -c "from transformers import AutoProcessor; print('processor', type(AutoProcessor.from_pretrained('$DEST')).__name__)"

echo "[$(date -u +%T)] files for review"
mkdir -p /work/clef-review
cp $DEST/joint_schema_model.py $DEST/config.json $DEST/joint_head_config.json $DEST/README.md $DEST/REVISION /work/clef-review/
ls -la /work/clef-review
echo "[$(date -u +%T)] all done"
