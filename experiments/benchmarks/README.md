# Benchmarks: does training on the DFM charter cost anything?

`run_lm_eval.py` runs one model (base Mimir at `521b40b3`, or a GRPO checkpoint folder) through
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) on step A:
TruthfulQA MC1/MC2 (English and the Okapi Danish translation), CrowS-Pairs (English), BBQ and
WMDP, likelihood scoring, bf16, same seed and batch setting (`auto:8`: the harness picks the largest batch
that fits and re-measures as prompts get shorter) for every model, one model at a time per GPU.
Each run writes `data/benchmarks/<tag>/`: the harness's results and per-question samples, plus
`meta.json` (model, revision, versions, tasks, code commit). Base and checkpoint answer the same
questions, so the comparison is per question (paired).

Claim, margin (2 points) and scope were fixed before any run: vault `00-Meta/decisions-log.md`,
2026-11-03. Benchmark list from Lukas's Mimir tables.

## Environment (UCloud)

The harness gets its own venv in `/work`, made fresh per job (the `thesis_work` mount drops symlinks
and execute bits). Commands written out in full in the session.

## Local check

```bash
/Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/benchmarks/run_lm_eval.py --selftest
```
