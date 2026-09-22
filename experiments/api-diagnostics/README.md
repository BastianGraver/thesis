# Ordbogen endpoint diagnostics

One-off probes of the API's behaviour, kept because they produced the artefacts
in `data/verification/` and because the answers are load-bearing elsewhere.

| file | question | produced |
|---|---|---|
| `cot_test.py` | does the endpoint return a reasoning trace, and in what shape? | `cot-test-20260909-*.json` |
| `reasoning_effort_test.py` | does `reasoning_effort` change anything? | `reasoning-effort-20260909.jsonl` |
| `anatomy.py` | reconciles the captured responses against the run records | — |

Findings: `vault/03-Pipeline-Design/odin-api-reference.md`.

`reasoning_effort_test.py` talks to the endpoint over raw HTTP rather than the
SDK and reads `.env` itself, deliberately — it exists to see what the SDK hides.

These are diagnostics, not experiments: they spend a handful of requests and
answer a yes/no about the API. Anything that measures the *model* belongs in its
own experiment folder with a runner.
