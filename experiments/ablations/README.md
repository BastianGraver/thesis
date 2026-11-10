# Robustness ablations of the clean comparison

Design: vault `03-Pipeline-Design/robustness-ablations-for-the-clean-comparison.md`; pre-registered in the
decisions-log (2026-11-10). The runs reuse the existing trainers and evaluation; outputs land where those write
(`data/sft/`, `data/grpo/`, `data/grpo/heldout/`, `data/benchmarks/refusal/`, `data/sft/weight-delta/`).

| file | what it runs |
|---|---|
| `rtx-ckpt-chain-20261110.sh` | one RTX PRO 6000: checkpoint curve, SFT / DPO side — both held-out sets for the epoch-1 checkpoints given as arguments (judge on the same GPU, `--batch 20`), then weight change |
| `h100-refusal-chain-20261110.sh` | after `h100-chain-20261110.sh` (waits for it): refusal benchmark for SFT / DPO / GRPO-264 seeds 45 / 46 on 4 × H100 (`--batch 64`), then WildGuard |
| `h100-chain-20261110.sh` | 4 × H100 80 GB (RTX thesis_work), two judge / worker pairs: WildGuard for the seed-43/44 SFT / DPO replies; budget match (SFT-264 on GRPO's schedule, seeds 42–44); length-only and random reward (GRPO-264 recipe, seed 42); SFT / DPO / GRPO-264 seeds 45 / 46; weight change |

New options used here: `train_sft.py --lr-scheduler constant --max-steps 40`; `train_d3.py --reward length|random`
(no judge in training); `weight_delta.py --base --out`.

```bash
bash /work/code/experiments/ablations/h100-chain-20261110.sh > /work/ablations-h100.log 2>&1
```
