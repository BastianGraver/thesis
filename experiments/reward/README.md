# Reward

The D3 reward for GRPO: judge verdicts in, one number per answer out.
`reward.py` scores verdicts only — the judge call before it is
`experiments/v3-judge/run_judge.py` (arm C in training). Self-contained, so it
can be copied next to the trainer.

```bash
python reward.py --selftest                     # ordering tests
python reward.py --score ../../data/scores/judge-odin-2-dfm-v3-<date>.jsonl
```

Not here yet: the TRL wrapper for `hrm-text-rlvr` (`reward_funcs`), which
calls the judge per completion, replaces `None` with the group mean, and logs
the n/a share.

Decisions: `vault/00-Meta/decisions-log.md`, 2026-09-28 (mean over applicable,
gates, ordering tests) and 2026-10-10 (charter: no gates, C2 always, linked
not grouped, `None` on a failed judge call).
