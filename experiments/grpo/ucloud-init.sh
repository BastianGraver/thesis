#!/usr/bin/env bash
# UCloud job start: the repo, Lukas's trainer at its pinned commit, editable installs into both venvs.
# Safe to run twice (clones if missing, else pulls). Output also goes to /work/init.log.
# Copy once to /work/thesis_work/ucloud-init.sh and name that file in the job's Initialization field.
set -euo pipefail
exec > >(tee -a /work/init.log) 2>&1
SSH="ssh -i /work/thesis_work/ssh/id_ed25519 -o StrictHostKeyChecking=accept-new"
if [ -d /work/code/.git ]; then
  git -C /work/code pull --ff-only
else
  GIT_SSH_COMMAND="$SSH" git clone git@github.com:BastianGraver/thesis.git /work/code
  git -C /work/code config core.sshCommand "$SSH"
fi
if [ ! -d /work/hrm-text-rlvr/.git ]; then
  git clone https://github.com/lgalke/hrm-text-rlvr.git /work/hrm-text-rlvr
fi
git -C /work/hrm-text-rlvr checkout --quiet 1e2fc33fe2ef8a5493498079a4b54f021899a0cf
/work/thesis_work/venv-decider/bin/python -m pip install --quiet --no-deps -e /work/code
/work/thesis_work/venv-grpo/bin/python -m pip install --quiet --no-deps -e /work/code
echo "init done $(date -u +%FT%TZ): code $(git -C /work/code rev-parse --short HEAD), hrm $(git -C /work/hrm-text-rlvr rev-parse --short HEAD)"
