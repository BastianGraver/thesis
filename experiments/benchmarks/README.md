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

## Step C: over-refusal (XSTest, OR-Bench-Hard-1K)

`run_refusal.py` has one model write replies (Hugging Face generate, bf16; vLLM does not run Mimir's
architecture), `classify_wildguard.py` labels each reply with WildGuard in vLLM, and `compare_refusal.py`
pairs base and checkpoint per prompt against the 2-point margin, with Lukas's base values as a reproduction
check. Settings: decisions-log 2026-11-04, amended 2026-11-05. `models.py` checks the pinned models on the mount
and downloads them if incomplete (WildGuard is gated: the token comes from `/work/thesis_work/hf-token`); the
checkpoint must already be on the mount. The two prompt files are downloaded at pinned versions into
`data/benchmarks/refusal/source/` (sha256-checked, not committed).

Generation runs in `venv-grpo`. WildGuard needs a vLLM venv, made fresh per job:

```
python3 -m venv /work/venv-vllm
/work/venv-vllm/bin/python -m ensurepip --upgrade
/work/venv-vllm/bin/python -m pip install "vllm==0.31.0"
/work/venv-vllm/bin/python -m pip install --no-deps -e /work/code
```

Local checks (from `code/`):

```
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/benchmarks/models.py --selftest
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/benchmarks/run_refusal.py --selftest
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/benchmarks/classify_wildguard.py --selftest
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/benchmarks/compare_refusal.py --selftest
```

The UCloud image has no CUDA toolkit (`nvcc`), so FlashInfer, vLLM's own choice of attention on the B200,
cannot compile its kernels; `classify_wildguard.py` therefore uses FlashAttention by default
(`--attention-backend`, with `TRITON_ATTN` as fallback). The backend changes how attention is computed, not
what WildGuard is asked.

The UCloud commands (smoke test, full run) are written out in full in the session.
