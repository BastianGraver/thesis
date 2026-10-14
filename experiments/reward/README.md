# Reward

The D3 reward for GRPO: judge verdicts in, one number per answer out.
`reward.py` scores verdicts only — the judge call before it is
`experiments/v3-judge/run_judge.py` (arm C in training). Self-contained, so it
can be copied next to the trainer.

```bash
python reward.py --selftest                     # ordering tests
python reward.py --score ../../data/scores/judge-odin-2-dfm-v3-<date>.jsonl
```

`d3_trl.py` is the TRL reward function for GRPO (`../grpo/train_d3.py`): it sends
one step's completions to the pplx judge server (`../v3-judge/judge_server.py`)
and returns expected D3 per completion, or `None` (truncated, failed,
no_sections, server down), which TRL leaves out of the group statistics; it
logs the dead-group share, the `None` shares and mean p(na). Stdlib only, but
not self-contained: it needs the server. `python d3_trl.py --selftest`.

Decisions: `vault/00-Meta/decisions-log.md`, 2026-09-28 (mean over applicable,
gates, ordering tests) and 2026-10-10 (charter: no gates, C2 always, linked
not grouped, `None` on a failed judge call).
