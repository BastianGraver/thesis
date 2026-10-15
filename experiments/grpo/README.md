# GRPO on Mimir with the D3 reward

`train_d3.py` trains DFM-Mimir-v1.5 (`521b40b3`) with GRPO, rewarded by expected D3 from
the pplx-decider judge. Two processes, two environments:

| process | file | venv | GPU |
|---|---|---|---|
| judge | `../v3-judge/judge_server.py` (pplx loaded once, `jev_judge.judge()` per answer) | `venv-decider` (pplx's pinned torch 2.14) | 1 |
| trainer | `train_d3.py` + `../reward/d3_trl.py` (TRL reward function, HTTP to the judge) | `venv-grpo` (Lukas's `hrm-text-rlvr` requirements) | 0 |

`train_d3.py` reuses `PrefixLMGRPOTrainer` and its checks from
[`lgalke/hrm-text-rlvr`](https://github.com/lgalke/hrm-text-rlvr) (read at `1e2fc33`), with
its own `main()`. Each run writes `data/grpo/<run_id>/`: `meta.json` (revisions, versions,
judge instrument, all settings), `train-log.jsonl` (every TRL log line plus the `d3/*`
metrics), `judge-rows.jsonl` (the judge's rows, jev_judge format), `rollouts.jsonl` (every
completion with its reward or why it has none).

Design and decisions: plan 2026-10-14 (step 2 card); vault `00-Meta/decisions-log.md`
2026-10-12 (R1 None, R11 cap) and 2026-10-14 (pplx as the reward judge, `scale_rewards`,
batch size 1).

## Local checks (no GPU)

```bash
/Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/reward/d3_trl.py --selftest
/Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/v3-judge/judge_server.py --selftest
/Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/grpo/train_d3.py --dry-run
```

## UCloud, 2 GPUs

`/work/thesis_work` (attached drive folder) holds the deploy key, the models and the venvs;
the repo is cloned fresh to `/work/code` each job (`venv-decider` setup: `../v3-judge/README.md`).

Once per job:

```bash
GIT_SSH_COMMAND="ssh -i /work/thesis_work/ssh/id_ed25519 -o StrictHostKeyChecking=accept-new" git clone git@github.com:BastianGraver/thesis.git /work/code
git -C /work/code config core.sshCommand "ssh -i /work/thesis_work/ssh/id_ed25519 -o StrictHostKeyChecking=accept-new"
/work/thesis_work/venv-decider/bin/python -m pip install --no-deps -e /work/code
git clone https://github.com/lgalke/hrm-text-rlvr.git /work/hrm-text-rlvr
git -C /work/hrm-text-rlvr checkout 1e2fc33fe2ef8a5493498079a4b54f021899a0cf
```

Once ever (the trainer venv):

```bash
python3 -m venv /work/thesis_work/venv-grpo
/work/thesis_work/venv-grpo/bin/python -m ensurepip --upgrade
/work/thesis_work/venv-grpo/bin/python -m pip install -r /work/hrm-text-rlvr/requirements.txt -e /work/code
```

Later jobs: `/work/thesis_work/venv-grpo/bin/python -m pip install --no-deps -e /work/code`.

Judge (its own terminal, GPU 1), then the trainer (GPU 0), from `/work/code`:

```bash
CUDA_VISIBLE_DEVICES=1 /work/thesis_work/venv-decider/bin/python experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100
CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --run-id grpo-smoke-20261014
```

`--judge-url stub` runs the loop without the judge (a hash of the answer as reward).

## Real run 1 (one card)

Settings: vault decisions-log 2026-10-14 "Real run 1 settings"; pre-registration in
open-questions "Real run 1". Train on `sets/real-run-1-split.json` (112 prompts; the 40
bake-off prompt ids held out; written by `--write-split`). The judge and the trainer share
GPU 0 as in the smoke run: the server first, the trainer with expandable segments. The
trigger is checked in-run after step 20 (`trigger.json`); above 0.5 the run stops after
saving checkpoint 20. Checkpoints (weights only) in `data/grpo/<run_id>/trainer/`.

Check at the real shape with the stub judge (server loaded for the memory, the trigger
forced to stop at step 2):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 /work/thesis_work/venv-grpo/bin/python experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url stub --run-id grpo-real1-stubcheck --split experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 3 --save-steps 2 --trigger-step 2 --trigger-max -1
```

The run:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --run-id grpo-real1-20261015 --split experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 60 --save-steps 20 --trigger-step 20 > /work/train-real1.log 2>&1 &
```

D1 on a checkpoint: `../d1/readout.py --run --paper --model data/grpo/<run_id>/trainer/checkpoint-20 --tag real1-ckpt20`.
