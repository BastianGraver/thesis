# Can odin-2-large reproduce the human scores?

Cohen's κ between Bastian's hand-scores and an `odin-2-large` rater, per
obligation. The question behind it is whether ODIN can produce the RLAIF reward
signal at all.

Results: `vault/04-Findings/odin-2-large-as-second-rater-agreement.md`.

| file | what it does |
|---|---|
| `rate.py` | the rater run — 40 records × 2 passes, anchored and zeroshot |
| `agreement.py` | κ per field, per section, binarised, plus self-agreement |
| `diagnose.py` | why the rater never assigns `partial` — re-runs the 14 disagreements with the trace captured |

```bash
python rate.py --dry-run
python rate.py
python agreement.py
python diagnose.py
```

κ went 0.12 → 0.65 between rubric v1 and v2.1, which is the headline. `rate.py`
is imported by the other two for its prompts and anchors, so importing it does
not spend calls but running it does.

Produced `data/scores/rater-odin-2-large-*.jsonl` and
`data/scores/diagnose-*.jsonl`.
