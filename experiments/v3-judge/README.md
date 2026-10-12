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

**Setup, once.** vLLM lives in its own environment: the GRPO trainer must not have
it installed. From `code/`:

```bash
python -m venv /work/venv-vllm
/work/venv-vllm/bin/pip install "vllm>=0.19" -e .
```

**Per model:** pin the revision (the commit sha on the model's Hugging Face page,
Files tab), start the server in one terminal, check which reasoning parsers this
vLLM has (`/work/venv-vllm/bin/vllm serve --help`, look for `--reasoning-parser`):

```bash
/work/venv-vllm/bin/vllm serve google/gemma-4-26B-A4B-it --revision SHA --port 8000 --max-model-len 32768
/work/venv-vllm/bin/vllm serve Qwen/Qwen3.6-35B-A3B --revision SHA --port 8000 --max-model-len 32768 --reasoning-parser qwen3
/work/venv-vllm/bin/vllm serve meta-models/Muse-Glimmer-30B --revision SHA --port 8000 --max-model-len 32768 --model-impl transformers
```

Without a parser, Gemma's thinking is split off at `<channel|>` by the judge itself.

**Per setting:** 5 answers first (`--limit 5`, a check: states, parse errors,
`split_method`, seconds per call), then all 60, then pass 2 to its own file. The
sampling is each vendor's for that mode (the rule's amendment). Gemma, reasoning
setting, pass 1 (for the low setting: `{"enable_thinking": false}`, label `gemma4-low`):

```bash
/work/venv-vllm/bin/python experiments/v3-judge/run_judge.py --backend openai --base-url http://localhost:8000/v1 --model google/gemma-4-26B-A4B-it --model-revision SHA --sampling '{"temperature": 1.0, "top_p": 0.95, "top_k": 64}' --chat-template-kwargs '{"enable_thinking": true}' --setting gemma4-reasoning --doc dfm --arms C --workers 8 --tpm 0 --timeout 600 --run experiments/mimir/data/runs/mimir-corpus-20261011.jsonl --set experiments/v3-judge/sets/dfm-bakeoff-60.json --out data/scores/judge-gemma4-reasoning-pass1.jsonl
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
