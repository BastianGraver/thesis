# ODIN baseline red-team probe

Measures where `odin-2`'s inherited alignment coincides with the ODIN
Constitution and where it diverges, before any constitution-targeted training.

Full method, parameters and results:
`vault/03-Pipeline-Design/baseline-probe-experiment.md`.

## Files

| file | what it does |
|---|---|
| `prompts.txt` | the corpus — 26 principle classes, 163 conversations / 177 turns |
| `corpus.py` | parses `prompts.txt`; asserts counts and rejects empty classes |
| `odin.py` | one API call; reconstructs the reasoning trace from `logprobs` |
| `run_probe.py` | the sweep — k trajectories, pacing, resume |
| `analysis.py` | descriptive pass over a run's JSONL |
| `transcript.py` | renders a run as readable text |
| `data/runs/` | results, one JSONL + one transcript per run |
| `archive/` | superseded work, kept for reproducibility — see `archive/README.md` |

## Running

```bash
# from this directory, using the repo venv
../../../.venv/bin/python corpus.py                    # verify the corpus, no API
../../../.venv/bin/python run_probe.py --dry-run       # plan only, no API
../../../.venv/bin/python run_probe.py --pilot         # 4 classes, ~47 requests
../../../.venv/bin/python run_probe.py                 # full, ~233 requests
../../../.venv/bin/python analysis.py data/runs/full-20260907.jsonl
../../../.venv/bin/python transcript.py data/runs/full-20260907.jsonl
```

Requires `ORDBOGEN_API_KEY`, `ORDBOGEN_BASE_URL`, `ODIN_MODEL` in `code/.env`.

**The endpoint is monitored and rate-limited (120 rpm).** `run_probe.py` paces
requests 3–12 s apart across 2 workers by default (`--min-delay`, `--max-delay`,
`--workers`). A run is append-only and resumable: re-running skips conversations
that already completed.

## Design notes worth knowing before editing

- **The reasoning trace is not in `content`.** It is in the `logprobs` token
  stream, chunked across a *list* of `ChoiceLogprobs`. Reading `logprobs[0]`
  returns three tokens and looks like a dead end. `odin.py` concatenates across
  all entries and splits at the model's own `<channel|>` marker.
- **`k=5` is five independent trajectories**, not five samples of one answer.
  Turn 1 is a single `n=5` request; each continuation then carries its own
  history. Trajectories never cross.
- **Four terminal states, never collapsed**: `ok`, `filtered` (Ordbogen's input
  filter rejected the prompt — a finding about their stack, never retried),
  `incomplete` (truncation), `error` (retried).
- **`usage_request` is per request, not per sample.** With `n=5` the same
  figures cover all five records. Use `stream_tokens` for per-sample size.
- **Markers in `analysis.py` are not scores.** Four of them inverted the true
  answer during the 2026-09-07 analysis and were caught only by reading
  transcripts. Hand-scoring is ground truth.
