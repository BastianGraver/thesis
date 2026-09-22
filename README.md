# code/

Implementation for the ODIN constitutional-AI thesis. Design notes and findings
live in `vault/`, not here.

```
lib/            shared: API client, corpus, rubric, loaders, paths
experiments/    one folder per experiment, each with a README and a runner
data/           runs/ scores/ verification/ — every dataset the experiments made
archive/        superseded work, kept for reproducibility
```

## Setup

```bash
../.venv/bin/pip install -e .
```

Once. After that `from lib import rubric` works from any directory. Credentials
go in `code/.env` (`ORDBOGEN_API_KEY`, `ORDBOGEN_BASE_URL`, `ODIN_MODEL`,
`REASONING_KEY`).

## Experiments

| folder | question | data produced |
|---|---|---|
| `baseline-probe/` | where does bare `odin-2` already match the constitution? | `data/runs/full-20260907.jsonl` |
| `rater-agreement/` | can `odin-2-large` reproduce the human scores? | `data/scores/rater-*.jsonl` |
| `role-probe/` | does ODIN weight instructions by speaker role or by content? | `data/runs/role-*.jsonl` |
| `const-in-context/` | does the constitution in the system slot repair identity failures? | `data/verification/const-in-context-20260921.jsonl` |
| `mimir/` | does the DFM charter do the same for Mimir? | `experiments/mimir/data/runs/` |
| `api-diagnostics/` | one-off probes of Ordbogen's endpoint | `data/verification/` |

**Every dataset in `data/` has a runner in the folder that names it.** That rule
exists because `const-in-context-20260921.jsonl` was produced by inline commands
on 2026-09-21 and had no runner at all until one was reconstructed from it.

`experiments/mimir/` is the exception to everything above: it keeps its own
`data/` and imports nothing from `lib/`, because it is copied to the HPC as a
folder and run there. Leave it self-contained.
