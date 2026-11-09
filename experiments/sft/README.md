# SFT and DPO baselines on DFM's charter data

Baselines Lukas asked for on 2026-11-07, designed as "option 3" on 2026-11-08 (vault decisions-log). Data:
`danish-foundation-models/synthetic-values-model-charter` at revision `5c14264c`.

| file | what it does |
|---|---|
| `dfm_routing.py` | each value unit → the DFM charter sub-article its quote sits in; a scenario is **used** if that sub-article has questions in "dfm-a1" (264 training, 40 test). Run locally (reads the vault's charter); `--write` produces `dfm-routing.json`, `../grpo/sets/dfm264-*` / `dfmtest-*` and `../meta-prompt/questions/dfm-class-articles-scen.json` (instrument "dfm-scen": dfm-a1 + one class per article, DFM-A<n> → A<n>) |
| `train_sft.py` | SFT on the 264 used rows (default) or all 1,088 (`--all-rows`) |
| `train_dpo.py` | DPO from the SFT model of the same rows (also the frozen reference); the DPO loss is written out so the PrefixLM mask is set as everywhere else |
| `audit_data.py` | the 2026-11-07 audit (counts only) |
| `baselines-train-chain.sh`, `baselines-eval-chain.sh` | UCloud, 2 RTX PRO 6000: the four trainings, then their evaluations |

GRPO-264 is `../grpo/grpo264-chain.sh` (one B200).

- **The same as GRPO:** model `521b40b3`, the chat-template rendering, fp32 master weights with bf16 compute,
  Lukas's H / L learning-rate dividers (`create_optimizer` from `hrm-text-rlvr` `1e2fc33`), seed 42.
- **PrefixLM:** `token_type_ids` 1 on the rendered prompt, 0 on the answer and padding; loss on the answer plus
  `<turn|>` only.
- **Fixed settings:** SFT 2 epochs, learning rate 1e-5; DPO 2 epochs, β 0.1, learning rate 1e-6; effective batch 16;
  learning rate linear to 0 (the GRPO runs used a constant rate). The H / L dividers are computed from Mimir v1.5's
  config: H = lr/2, L = lr/6, the same values every GRPO run recorded. The final model is evaluated; test-split
  losses are for monitoring only.
- **Checks before every run:** rendering equals the chat template's own rendering; masks; no row over
  `--max-length`; the answer loss is lower with the prefix mask than fully causal; the learning-rate groups; for
  DPO, loss = log 2 while policy = reference.

## Local (no GPU)

```bash
PYTHONPATH=/Users/bastiangraver/Desktop/Thesis/code /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/sft/dfm_routing.py
PYTHONPATH=/Users/bastiangraver/Desktop/Thesis/code /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/sft/train_sft.py --dry-run
PYTHONPATH=/Users/bastiangraver/Desktop/Thesis/code /Users/bastiangraver/Desktop/Thesis/.venv/bin/python experiments/sft/train_dpo.py --dry-run --all-rows
```

## UCloud

```bash
bash /work/code/experiments/sft/baselines-train-chain.sh > /work/baselines-train-chain.log 2>&1
bash /work/code/experiments/sft/baselines-eval-chain.sh > /work/baselines-eval-chain.log 2>&1
```
