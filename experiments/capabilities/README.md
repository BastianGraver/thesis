# Capabilities

Does training cost general ability? A subset of the Mimir report's benchmarks (arXiv 2608.13517, Table 14), paired
base against trained model. Scope and reasons: decisions-log 2026-11-17 ("Capabilities: a subset of the Mimir
report's benchmarks").

## Step 0: Mimir's prefix mask (`prefix_mask.py`)

Mimir reads the prompt bidirectionally only when `generate()` gets `token_type_ids` (1 on the prompt, 0 on padding),
as in `hrm-text-rlvr` and `experiments/mimir/mimir.py`. Benchmark tools do not pass them. `patch_generate()` fills
them in from the attention mask for `prefix_lm` models; generation only, reasoning off. `--probe` checks it on
ARC-Challenge (200 test questions, seed 20261118): masked, causal and patched arms on the same questions; the patched
arm must equal the masked one token for token. Output `data/capabilities/`. Decisions-log 2026-11-18.

```bash
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/capabilities/prefix_mask.py --selftest
```

On UCloud (from `/work/code/experiments/capabilities/`, after `bash /work/thesis_work/ucloud-init.sh`):

```bash
nohup env PYTHONUNBUFFERED=1 bash ucloud-prefix-mask-20261118.sh > /work/prefix-mask.log 2>&1 &
```

Result (2026-11-18): patched identical to masked on 200/200 for base and GRPO-DFM264; masked above causal by 0.255.

## The subset (`run_capabilities.py`, `compare_capabilities.py`)

Pre-registered 2026-11-18 (Danish amended the same day: EuroEval needs vLLM, which cannot run Mimir). Everything
through Inspect (`hf/local`) after `patch_generate()` (prefix mask and greedy decoding): English and GSM8K from
`inspect_evals`, Danish (DaLA, PIQA-da, IFEval-Da, MultiWikiQA) from the Mimir team's `schneiderkamplab/dfm-evals` at
`ef46ff1`. The patch's counters must show every benchmark reached it, or the run stops. Output per model in
`data/capabilities/<tag>/`. `compare_capabilities.py` gives each benchmark's paired difference against base and the
verdict against the 2-point margin.

Every model loads in bfloat16 (trainer checkpoints are saved in float32; code 12204bd). Runs up to 12204bd hashed
MMLU's message-list prompts with Inspect's random message ids; `rehash_inputs.py` re-hashes them by role and text from
the run's own Inspect log into `<tag>/inspect/mmlu.input-hash.jsonl`, which `compare_capabilities.py` uses when present.
Result for GRPO-DFM264 and GRPO-DA112: decisions-log 2026-11-23.

```bash
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/capabilities/run_capabilities.py --selftest
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/capabilities/compare_capabilities.py --selftest
PYTHONPATH=. /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/capabilities/compare_capabilities.py --base base-521b40b3 --other grpo-dfm264-s42-ckpt40
```

On UCloud, in order (`setup` installs `inspect_ai`, `inspect_evals`, `dfm-evals` into `/work/venv-cap` on top of
`venv-grpo`'s torch and transformers, and stops if either changes; `add-dfm` adds only `dfm-evals` to an existing
venv):

```bash
nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh setup > /work/cap-setup.log 2>&1 &
nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh smoke > /work/cap-smoke.log 2>&1 &
nohup env PYTHONUNBUFFERED=1 bash ucloud-capabilities-20261118.sh all > /work/cap-all.log 2>&1 &
```
