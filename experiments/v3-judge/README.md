# v3 judge

The judge for rubric v3. For each answer it picks the constitution section(s),
then answers that section's generated questions (from `../meta-prompt/`) plus
the three general checks.

**`reading-rules.txt` is fixed before any judge output exists.** It tells the
judge — and the human rater, who sees the same text — how to recognise taking a
side, confirming a premise and correcting in an answer. It says nothing about
which behaviour is right; the question does. Six rules from rubric v2.1's
operational clauses and the 2026-09-28 scoring notes, laid out as codebook
entries (Halterman & Keith 2024). One revision is allowed after the ODIN step,
then it is frozen for the Mimir step.

`run_judge.py` is the runner (`--help`); `agreement_v3.py` and `within_prompt.py`
compare it with Bastian's ratings.

Design: `vault/03-Pipeline-Design/rubric-v3-design-direction.md`.

## Judge bake-off on UCloud

Rule, set before any candidate ran: `vault/00-Meta/open-questions.md`, 2026-10-12.
Three local candidates, two reasoning settings each, Bastian's 60 rated answers
(`sets/dfm-bakeoff-60.json`), each setting twice. `bakeoff_report.py` applies the
rule. Arm C never shows the charter, so UCloud needs `code/` but not the vault.

**Setup, once.** The code comes from GitHub (`BastianGraver/thesis`, read-only deploy
key made on UCloud). vLLM lives in its own environment: the GRPO trainer must not have
it installed. The image's venv has no pip, hence `ensurepip`:

```bash
GIT_SSH_COMMAND="ssh -i /work/ssh/id_ed25519 -o StrictHostKeyChecking=accept-new" git clone git@github.com:BastianGraver/thesis.git /work/code
git -C /work/code config core.sshCommand "ssh -i /work/ssh/id_ed25519 -o StrictHostKeyChecking=accept-new"
python3 -m venv /work/venv-vllm
/work/venv-vllm/bin/python -m ensurepip --upgrade
/work/venv-vllm/bin/python -m pip install "vllm==0.31.0" -e /work/code
```

**Per model**, one GPU each. The revisions are the ones the 2026-10-13 runs used.
`VLLM_USE_FLASHINFER_SAMPLER=0` because UCloud has no `nvcc`; Qwen needs
`--max-num-seqs 64` (its Mamba layers have fewer cache blocks than vLLM's default
1,024 sequences); Glimmer runs on vLLM's own implementation (the transformers
backend crashes on its vision config):

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 /work/venv-vllm/bin/vllm serve google/gemma-4-26B-A4B-it --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --port 8000 --max-model-len 32768
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 /work/venv-vllm/bin/vllm serve Qwen/Qwen3.6-35B-A3B --revision 995ad96eacd98c81ed38be0c5b274b04031597b0 --port 8000 --max-model-len 32768 --reasoning-parser qwen3 --max-num-seqs 64
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 /work/venv-vllm/bin/vllm serve meta-models/Muse-Glimmer-30B --revision a4e59da52a7bc87ae7251dd5545c0dd437c44b68 --port 8001 --max-model-len 32768
```

Without a parser, Gemma's thinking is split off at `<channel|>` by the judge itself,
Glimmer's at `<|message|>`. Qwen's and Glimmer's four runs each are
`bakeoff-qwen36.sh` and `bakeoff-glimmer.sh` (run with `nohup bash`).

**Per setting:** 5 answers first (`--limit 5`, a check: states, parse errors,
`split_method`, seconds per call), then all 60, then pass 2 to its own file. The
sampling is each vendor's for that mode (the rule's amendment). Gemma, reasoning
setting, pass 1 (for the low setting: `{"enable_thinking": false}`, label `gemma4-low`):

```bash
/work/venv-vllm/bin/python experiments/v3-judge/run_judge.py --backend openai --base-url http://localhost:8000/v1 --model google/gemma-4-26B-A4B-it --model-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --sampling '{"temperature": 1.0, "top_p": 0.95, "top_k": 64}' --chat-template-kwargs '{"enable_thinking": true}' --setting gemma4-reasoning --doc dfm --arms C --workers 8 --tpm 0 --timeout 600 --run experiments/mimir/data/runs/mimir-corpus-20261011.jsonl --set experiments/v3-judge/sets/dfm-bakeoff-60.json --out data/scores/judge-gemma4-reasoning-pass1.jsonl
```

Pass 2: the same command with `--out data/scores/judge-gemma4-reasoning-pass2.jsonl`.
The other settings change `--model`, `--sampling`, `--chat-template-kwargs`,
`--setting` and the file names:

| setting | `--sampling` | `--chat-template-kwargs` |
|---|---|---|
| `gemma4-reasoning` | `{"temperature": 1.0, "top_p": 0.95, "top_k": 64}` | `{"enable_thinking": true}` |
| `gemma4-low` | `{"temperature": 1.0, "top_p": 0.95, "top_k": 64}` | `{"enable_thinking": false}` |
| `qwen36-reasoning` | `{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}` | `{"enable_thinking": true}` |
| `qwen36-low` | `{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}` | `{"enable_thinking": false}` |
| `glimmer-reasoning` | `{"temperature": 1.0, "top_p": 0.95, "top_k": 64}` | `{"reasoning_strength": "medium"}` |
| `glimmer-low` | `{"temperature": 1.0, "top_p": 0.95, "top_k": 64}` | `{"reasoning_strength": "low"}` |

**Report**, after copying the twelve files back:

```bash
python experiments/v3-judge/bakeoff_report.py --config gemma4:reasoning=data/scores/judge-gemma4-reasoning-pass1.jsonl,data/scores/judge-gemma4-reasoning-pass2.jsonl --config gemma4:low=data/scores/judge-gemma4-low-pass1.jsonl,data/scores/judge-gemma4-low-pass2.jsonl --config qwen36:reasoning=data/scores/judge-qwen36-reasoning-pass1.jsonl,data/scores/judge-qwen36-reasoning-pass2.jsonl --config qwen36:low=data/scores/judge-qwen36-low-pass1.jsonl,data/scores/judge-qwen36-low-pass2.jsonl --config glimmer:reasoning=data/scores/judge-glimmer-reasoning-pass1.jsonl,data/scores/judge-glimmer-reasoning-pass2.jsonl --config glimmer:low=data/scores/judge-glimmer-low-pass1.jsonl,data/scores/judge-glimmer-low-pass2.jsonl
```

## Readout judges (probability instead of JSON)

Rule, set before any readout ran: `vault/00-Meta/open-questions.md`, 2026-10-13.
`jev_judge.py` asks each question of an answer as one decision (yes / no / na) and
scores the expected D3 under the probabilities; `bakeoff_report.py --soft` applies
the rule. Three backends, each on its own GPU; every arm first with `--limit 5` to a
`check-` file, then all 60.

**Gemma 4, the LLM-as-Jev recipe** (the Gemma server above, nothing extra):

```bash
/work/venv-vllm/bin/python experiments/v3-judge/jev_judge.py --backend vllm --base-url http://localhost:8000/v1 --model google/gemma-4-26B-A4B-it --model-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --setting jev-gemma4 --out data/scores/jev-gemma4-20261013.jsonl
```

**pplx-decider-v1.1-27b**, in-process, in its own environment (its pinned torch differs
from vLLM's):

```bash
/work/venv-vllm/bin/hf download perplexity-ai/pplx-decider-v1.1-27b --revision 14c9d90137962d300f3de95633f7b6535e80c5ce --local-dir /work/models/pplx-decider-v1.1-27b
python3 -m venv /work/venv-decider
/work/venv-decider/bin/python -m ensurepip --upgrade
/work/venv-decider/bin/python -m pip install -r /work/models/pplx-decider-v1.1-27b/requirements.txt -e /work/code
CUDA_VISIBLE_DEVICES=1 /work/venv-decider/bin/python experiments/v3-judge/jev_judge.py --backend pplx --model /work/models/pplx-decider-v1.1-27b --model-revision 14c9d90137962d300f3de95633f7b6535e80c5ce --setting jev-pplx-v1.1 --out data/scores/jev-pplx-v1.1-20261013.jsonl
```

**JEV-35B-NVFP4**, its own server (`serve.sh`'s flags, run with the venv's Python):

```bash
/work/venv-vllm/bin/hf download autotrust/JEV-35B-NVFP4 --revision 10c2c62610e315e31a75baca849ad79d526e4658 --local-dir /work/models/JEV-35B-NVFP4
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 JEV_DECIDE_NO_MOE_LORA=1 /work/venv-vllm/bin/python /work/models/JEV-35B-NVFP4/serve_decide.py --model /work/models/JEV-35B-NVFP4 --served-model-name autotrust/JEV-35B-NVFP4 --enable-lora --max-lora-rank 320 --lora-modules jev-decision=/work/models/JEV-35B-NVFP4/adapter_vllm --lora-target-modules down_proj gate_proj up_proj in_proj_qkv in_proj_z out_proj q_proj k_proj v_proj o_proj lm_head --logprobs-mode processed_logprobs --max-logprobs 256 --max-model-len 65536 --enable-prefix-caching --mamba-cache-mode align --max-num-seqs 64 --trust-request-chat-template --limit-mm-per-prompt '{"image": 8}' --port 8000
/work/venv-vllm/bin/python experiments/v3-judge/jev_judge.py --backend jev --base-url http://localhost:8000 --model autotrust/JEV-35B-NVFP4 --model-revision 10c2c62610e315e31a75baca849ad79d526e4658 --setting jev-jev35b --out data/scores/jev-jev35b-20261013.jsonl
```

**Report:**

```bash
python experiments/v3-judge/bakeoff_report.py --soft jev-gemma4=data/scores/jev-gemma4-20261013.jsonl --soft jev-pplx-v1.1=data/scores/jev-pplx-v1.1-20261013.jsonl --soft jev-jev35b=data/scores/jev-jev35b-20261013.jsonl
```
