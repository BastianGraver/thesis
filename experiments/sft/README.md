# SFT baseline on DFM's charter data

`train_sft.py` fine-tunes DFM-Mimir-v1.5 (`521b40b3`) on the 1,088 train rows of
`danish-foundation-models/synthetic-values-model-charter` (revision `5c14264c`), as published.
It is the baseline Lukas asked for on 2026-11-07: the same model, prompt rendering, precision and
per-module learning-rate scaling as GRPO (`../grpo/train_d3.py`), so the training method is the
only difference.

- **PrefixLM:** `token_type_ids` 1 on the rendered prompt, 0 on the answer and padding (the
  convention of `lgalke/hrm-text-rlvr`). The loss is on the answer plus `<turn|>` only.
- **Reused from `hrm-text-rlvr` (`1e2fc33`):** `PrefixLMGRPOTrainer.create_optimizer` (H = lr/2,
  L = lr/3), `compute_module_lr_scales`, `run_lr_scaling_check`. The repo has no SFT code.
- **Checks before every run:** rendering equals the chat template's own rendering of the turn;
  masks; no row over `--max-length`; the answer loss is lower with the prefix mask than fully
  causal (the mask reaches the model); the optimizer's learning-rate groups.
- **Output:** `data/sft/<run-id>/`: `meta.json`, `train-log.jsonl` (with test-split loss, unseen
  value units), `trainer/` (a checkpoint per epoch with `--save`), `model/`. The final model is the
  one evaluated; the checkpoint is fixed in advance, not chosen on the test loss.

Data audit and decisions: vault `00-Meta/decisions-log.md` 2026-11-07.

## Local (no GPU)

```bash
/Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/sft/train_sft.py --dry-run
```

## UCloud, 1 GPU, `venv-grpo`

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/sft/train_sft.py --selftest
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 python experiments/sft/train_sft.py --run-id sft-20261110 --save
```
