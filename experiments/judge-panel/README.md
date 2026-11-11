# Judge panel

Other judges score the stored held-out answers again, so the ablation readout can be compared across judges
(vault: decisions-log 2026-11-09 and 2026-11-11; [[grpo-judge-gain-is-mostly-answer-length-and-training-budget]]).

| file | what it does | data |
|---|---|---|
| `probe_endpoint.py` | what the UCloud AI endpoint accepts for DeepSeek-V4.1-Flash (no logprobs, no prefill; `reasoning_effort: "none"` switches thinking off) | `data/judge-panel/probe-20261111-v*.json` |
| `../v3-judge/jev_judge.py --backend verdict` | the plain-verdict judge, checked on the 60 bake-off answers against Bastian's ratings (twice, and in reversed order) | `data/judge-panel/stage1-*`, `stage2-*` |
| `rejudge_panel.py` | the held-out answers of the core set (base, SFT-264, GRPO-264, length-only; seeds 42–44; both sets) re-scored by a panel judge | `data/grpo/heldout-panel/<judge>/` |
| `../ablations/compare_ablations.py --judge <judge>` | the same contrasts on that judge's scale, plus its length slope | `data/judge-panel/readout-<judge>.json` |

No answer text is printed: Bastian rates these answers blind.
