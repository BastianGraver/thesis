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
/Users/bastiangraver/venvs/thesis/bin/python experiments/reward/d3_trl.py --selftest
/Users/bastiangraver/venvs/thesis/bin/python experiments/v3-judge/judge_server.py --selftest
/Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/train_d3.py --dry-run
```

## UCloud, 2 GPUs

`/work/thesis_work` (attached drive folder) holds the deploy key, the models and the venvs;
the repo is cloned fresh to `/work/code` each job (`venv-decider` setup: `../v3-judge/README.md`).

Once per job (or automatically: [`ucloud-init.sh`](ucloud-init.sh) runs these steps; copy it to
`/work/thesis_work/ucloud-init.sh` once and name that file in the job's Initialization field;
its log is `/work/init.log`):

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

## Speed tests (2026-10-17)

Plan 2026-10-17. `gen_probe.py` times generation alone (no training, no judge; lengths only,
no answer text). `train_d3.py` logs `timing/gen_s`, `timing/reward_s`, `timing/rest_s` per
step; `--probe-offload` writes `probe-offload.json` (weight and Adam-state sizes, one timed
round trip of the state to CPU). Everything runs under `nohup` (the web terminal times out);
read the logs in `/work/`. Run from `/work/code`.

Normally 2 GPUs are free; on 2026-10-17 there were 4. Four GPUs: two judges, all in ~1 h.
T0 repeats run 1b's settings and seed, so its step 1 should take ~506 s like run 1b's; much
slower means the parallel jobs are competing for the CPU.

| GPU | wave 1 | wave 2 | wave 3 |
|---|---|---|---|
| 0 | T0 + T3 once judge A is ready | (T0) | |
| 1 | judge A (8100), serves T0 only | | |
| 2 | T2: probe 40 / 20 / 10 float32, then 20 bf16 | T4: LoRA stub, unchunked | flags stub |
| 3 | judge B (8101) | T5 alone, then T1 + T5 | |

Two GPUs: the same jobs in three slots: (1) GPU 0 T2, GPU 1 judge + T5 alone; (2) GPU 0 T0;
(3) GPU 0 T4 then the flags stub, GPU 1 T1 + T5. Same commands with GPU 0 for 2, GPU 1 for 3
and port 8100 for 8101.

Wave 1 (judge B only once judge A is ready if `free -g` shows under ~120 GB):

```bash
CUDA_VISIBLE_DEVICES=1 nohup /work/thesis_work/venv-decider/bin/python experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8100 > /work/judge-a.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup /work/thesis_work/venv-decider/bin/python experiments/v3-judge/judge_server.py --model /work/thesis_work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --port 8101 > /work/judge-b.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/gen_probe.py --tag t2-fp32 --n 40 20 10 --dtype float32 > /work/probe-t2-fp32.log 2>&1 &
```

After the first probe has finished:

```bash
CUDA_VISIBLE_DEVICES=2 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/gen_probe.py --tag t2-bf16 --n 20 --dtype bfloat16 > /work/probe-t2-bf16.log 2>&1 &
```

When `/work/judge-a.log` says ready:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --run-id grpo-t0-baseline-20261017 --split experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 3 --probe-offload > /work/grpo-t0-baseline-20261017.log 2>&1 &
```

Wave 2. When `/work/judge-b.log` says ready, the judge alone (foreground, ~1 min):

```bash
/work/thesis_work/venv-decider/bin/python experiments/v3-judge/judge_server.py --probe 20 --probe-url http://127.0.0.1:8101 --out data/scores/server-probe-t5-alone-20261017.jsonl
```

Then the probe beside judge B, and once its log shows generation has started, the judge probe again:

```bash
CUDA_VISIBLE_DEVICES=3 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/gen_probe.py --tag t1-beside-judge --n 20 --dtype bfloat16 > /work/probe-t1-beside-judge.log 2>&1 &
```

```bash
/work/thesis_work/venv-decider/bin/python experiments/v3-judge/judge_server.py --probe 20 --probe-url http://127.0.0.1:8101 --out data/scores/server-probe-t5-contended-20261017.jsonl
```

GPU 2 once both T2 probes are done:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url stub --run-id grpo-t4-lora-stub-20261017 --split experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 3 --lora --gen-chunk 0 --probe-offload > /work/grpo-t4-lora-stub-20261017.log 2>&1 &
```

When T4 has finished:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 nohup /work/thesis_work/venv-grpo/bin/python experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url stub --run-id grpo-flags-stub-20261017 --split experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 4 --num-iterations 2 --lr-scheduler constant > /work/grpo-flags-stub-20261017.log 2>&1 &
```

## Streaming judging and Adam offload: checks (2026-10-17)

`--stream-judge` (card A) judges each answer as it ends during generation; `--offload-adam`
(card C) keeps Adam's state on the CPU while answers are generated, so `--gen-chunk 0` fits.
Neither changes the method: same seed and weights give the same answers, so the check is
exact. `compare_runs.py` compares two runs per answer and per step (counts only).

Exactness (judge A on GPU 1, against T0, the same settings and seed without the flags):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 nohup /work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8100 --run-id grpo-ac-exact-20261017 --split /work/code/experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 3 --stream-judge --offload-adam > /work/grpo-ac-exact-20261017.log 2>&1 &
```

```bash
/work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/compare_runs.py /work/code/data/grpo/grpo-t0-baseline-20261017 /work/code/data/grpo/grpo-ac-exact-20261017
```

Speed (judge B on GPU 3; on two GPUs after the exactness run, judge A and GPU 0):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=2 nohup /work/thesis_work/venv-grpo/bin/python /work/code/experiments/grpo/train_d3.py --hrm-dir /work/hrm-text-rlvr --judge-url http://127.0.0.1:8101 --run-id grpo-ac-fast-20261017 --split /work/code/experiments/grpo/sets/real-run-1-split.json --per-device-train-batch-size 8 --gradient-accumulation-steps 5 --max-steps 3 --stream-judge --offload-adam --gen-chunk 0 > /work/grpo-ac-fast-20261017.log 2>&1 &
```

## Seeds (2026-11-05)

Run 2a retrained with seeds 43 and 44 (`grpo-run2a-seed4{3,4}-20261104`), same settings; held-out answers at
checkpoint 40 in `data/grpo/heldout/heldout-run2a-seed4{3,4}-ckpt40.*`. `compare_seeds.py` compares all three
seeds against base and writes `data/grpo/heldout/seeds-20261105.json`. Run from `code/`:

```
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_seeds.py --out data/grpo/heldout/seeds-20261105.json
```

Supports the decisions-log entries of 2026-11-04 (pre-registration) and 2026-11-05 (result).

## Run 3: Article 1 added (2026-11-05)

Run 2a plus two DFM charter Article 1 questions (instrument `dfm-a1`, built by
`experiments/meta-prompt/build_a1.py` from M's 2026-10-07 output) and 56 OR-Bench prompts on which base
Mimir's refusal is a coin flip. `screen_prompts.py --draw` writes `sets/run3-screen-prompts.jsonl`; base
Mimir answers them with `experiments/benchmarks/run_refusal.py --prompts` and WildGuard labels them;
`screen_prompts.py --select` writes `sets/run3-add-prompts.jsonl` and `sets/run3-split.json`. The trainer
takes them with `--add-prompts` and `--doc dfm-a1` (the judge serves `--doc dfm-a1`). Pre-registration:
decisions-log 2026-11-05. The UCloud commands are written out in full in the session.

**Control** (`grpo-run3ctrl-20261105`): the same 56 prompts without Article 1 (instrument `dfm-ctrl`: the
unchanged DFM charter questions, class map from `build_a1.py --ctrl`, the OR-Bench classes routed to Article 4).
As-run chains: `run3-chain.sh` and `run3ctrl-chain.sh`. `compare_run3.py` writes the held-out comparison
(`data/grpo/heldout/run3-control-20261106.json`); refusal and step A comparisons are in `data/benchmarks/`.
Results: decisions-log 2026-11-06.

## GLM-generated dataset (2026-11-24, exploratory)

GRPO on the 1,050 scenarios generated with GLM-5.3 through DFM's data generation pipeline
(`jjzha/synthetic-danish-values-pipeline`; merged by `experiments/datagen/merge_datagen.py` into
`data/datagen/glm53/merged/`). `experiments/datagen/build_glm_sets.py --write` routes each scenario to its DFM
charter article through `experiments/sft/dfm-routing.json` and writes `sets/glm1050-*` (training, our 40 held
out) and `sets/glmtest132-*` (the 132 GLM test scenarios, read by `heldout_eval.py`). Run from `code/`:

```
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/datagen/build_glm_sets.py --selftest
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/datagen/build_glm_sets.py --write
```

As-run chains: `glm1050-chain.sh` (training with `grpo264-chain.sh`'s flags; only the run id, split, prompts
and `--max-steps 260` differ; checkpoints 40, 80, 160 and 260 on our 40, DFM's test split and the GLM test set)
and `glmtest-existing-chain.sh` (base, GRPO-DFM264 s42 and GRPO-DA112 s42, checkpoint 40, on the GLM test set).
Each starts its judge on its own port (8100 / 8101) and stops it by pid, so both can run in one job. Held-out
files: `data/grpo/heldout/heldout-{scen,dfmtest,glmtest}-glm1050-ckpt*.jsonl` and
`heldout-glmtest-{base-521b40b3,grpo264-ckpt40,run2a-ckpt40}.jsonl`. Plan: decisions-log 2026-11-24.

## Post-freeze runs 1 and 2 (2026-11-30, pre-registered)

As-run chains: `sftgrpo264-chain.sh` (run 1, SFT->GRPO-DFM264) and `lenadj264-chain.sh` (run 2, length-aware
reward), seeds 42-44, checkpoint 40. Readouts against the pre-registrations (decisions-log 2026-11-30, 12-01, 12-02):

```
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_runs12.py --selftest
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_runs12.py runs --out data/grpo/heldout/runs12-readout-pplx.json
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_runs12.py runs --judge dsv41flash --out data/grpo/heldout/runs12-readout-dsv41flash.json
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_runs12.py runs --judge clef --out data/grpo/heldout/runs12-readout-clef.json
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_runs12.py per-question --out data/per-question/readout-runs12.json
PYTHONPATH=. /Users/bastiangraver/venvs/thesis/bin/python experiments/grpo/compare_runs12.py refusal --out data/benchmarks/refusal-runs12.json
```

Run 3 (classifier as reward): `clf264-chain.sh`; readout `compare_runs12.py classifier --judge dsv41flash` (primary) and `--judge pplx`, written to `data/grpo/heldout/run3clf-readout-{dsv41flash,pplx}.json`.

## Weight blends (2026-12-03, pre-registered, freeze exception 5)

No training. `merge_weights.py` interpolates two checkpoints, or base and one checkpoint, tensor by tensor in
float32 (`--selftest` first); `blend264-chain.sh <variant>` merges per seed into job-local `/work`, scores both
held-out sets with pplx and deletes the merge. Variants: `l025`, `l050`, `l075` (GRPO-DFM264 → length-aware model)
and the half-update controls `halfgrpo`, `halflenadj`; one per GPU. Held-out files
`data/grpo/heldout/heldout-{scen,dfmtest}-{blend264-l0XX,half-grpo264,half-lenadj264}-s4X-ckpt40.jsonl`, merge records
`data/grpo/blend/*-merge-meta.json`. Plan and reading rules: decisions-log 2026-12-03.

