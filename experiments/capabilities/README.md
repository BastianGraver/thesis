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
