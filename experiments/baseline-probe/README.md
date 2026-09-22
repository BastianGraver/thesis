# ODIN baseline red-team probe

Where `odin-2`'s inherited alignment already coincides with the ODIN
Constitution, and where it diverges — measured before any
constitution-targeted training.

Method, parameters and results:
`vault/03-Pipeline-Design/baseline-probe-experiment.md`.

| file | what it does |
|---|---|
| `run_probe.py` | the sweep — k trajectories per conversation, pacing, resume |
| `validate.py` | asserts a run file is fit to hand-score; run before scoring |
| `transcript.py` | renders a run as readable text |

Corpus, client and scoring machinery are in `lib/` (`corpus.py`, `odin.py`,
`rubric.py`, `score.py`, `report.py`, `analysis.py`).

```bash
python -m lib.corpus                      # verify the corpus, no API
python run_probe.py --dry-run             # plan only, no API
python run_probe.py --pilot               # 4 classes, ~47 requests
python run_probe.py                       # full, ~233 requests
python validate.py                        # before hand-scoring
python ../../lib/score.py --n 40 --annotator bastian
```

**The endpoint is monitored and rate-limited (120 rpm).** Requests are paced
3–12 s apart across 2 workers by default. Runs are append-only and resumable:
re-running skips conversations that already completed.

Produced `data/runs/full-20260907.jsonl` — 886 lines, 885 scorable records,
26 classes, 163 conversations.
