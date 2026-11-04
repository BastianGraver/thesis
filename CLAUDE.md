# CLAUDE.md — code/

Rules for working in this folder. `vault/` has its own.

## Before writing code

Lay it out first and wait for acknowledgment:

- **purpose** — what this is for and why it exists
- **changes** — which files, and why each one
- **test plan** — the concrete checks that show it works
- **risks** — what could break, what is untested

This applies to edits, not just new files.

## Running things

**Ask before running anything.** Scripts, tests, dry-runs, all of it. Running
on this machine is fine once granted; Bastian says when work belongs on the
HPC instead.

**Never call the ODIN API without an explicit go-ahead.** Show the request
count and what it spends first. For anything larger than a smoke test, lay out
the request count, cost and staged rollout first.

Use `/Users/bastiangraver/Desktop/Thesis/.venv/bin/python` (one level above
`code/`). System `python3` lacks `typing_extensions`.

Ask before adding a dependency.

## Docstrings and comments

**Keep module docstrings short — under 20 lines.** What the file does, why it
exists, how to run it. That is all.

Rationale, design history, predictions and results belong in the vault. Link
to the note instead of restating it. A script that changes is a bad place to
keep an argument that should not.

The docstrings in `experiments/` were cut from ~360 lines to ~130 on
2026-09-22; that is the reference for the right density.

Comments explain **why**, not what.

## Layout

```
lib/            shared: odin.py, corpus.py, rubric.py, score.py, report.py,
                analysis.py, paths.py — importable after `pip install -e .`
experiments/    one folder per experiment, each with a README and a runner
data/           runs/ scores/ verification/
archive/        superseded work
```

**Never hardcode a path.** Everything resolves through `lib/paths.py`; relative
strings like `"data/runs/x.jsonl"` only work from one directory and broke
silently when the folders moved on 2026-09-22.

**`experiments/mimir/` is self-contained by design** — it imports nothing from
`lib/` and keeps its own `data/`, because it is copied to the HPC as a folder
and run there. Leave it that way.

## Experiments and data

- **Save the runner before the run.** An experiment that spends API calls gets
  a committed script first. The 09-21 constitution-in-context run was executed
  as inline commands and left 195 records with no code behind them; it had to be
  reconstructed from its own output a day later.
- **Every dataset in `data/` has a runner in the folder that names it**, and
  that folder's README says which vault note it supports.
- One flat record per turn-sample, one JSON object per line.
- **Flush after every record.** A crash at request 200 keeps 199.
- Append-only. Resume by skipping completed cells; never rewrite a run log.
- Share field names across runners so runs join — `odin.py` and
  `run_charter.py` deliberately match.
- **Record what produced the data**: model id, commit sha where one exists,
  sampling parameters, digests of any source document. ODIN's deployment
  changed mid-project with no version field anywhere in the response, and a
  day went into not knowing what had changed.
- `skip_special_tokens=False` on every decode. The default strips exactly the
  markers under investigation.

## UCloud

- `/work` is fresh per job; `/work/thesis_work` persists (models, venvs, ssh key,
  `hf-token`). The repo is cloned per job by `experiments/grpo/ucloud-init.sh`, so
  push before a job.
- The `thesis_work` mount can drop symlinks and execute bits: re-link `bin/python`
  in the venvs, and `chmod` the ssh key and triton's `ptxas`, if a job fails at start.
- Training runs need `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (run 2a's setting).
- Download models into plain folders (`local_dir`), not the Hugging Face cache.

## Data size

Raw outputs too big for GitHub (over ~50 MB, e.g. BBQ samples) stay out of git via
`.gitignore`; commit a compact derived file next to them.

## Constitution and charter text

**Never paraphrase a section into a prompt.** Slice it from the source file at
build time, or embed it verbatim with a digest and a way to re-verify.

**Quote a clause before reasoning from it.** Art. 11.1 was read as covering
provenance on 2026-09-21; it does not, and the finding note needed rewriting.

**Always name the document with a section number** — "§2 of the ODIN
Constitution", not "§2". Section numbers collide across documents.

## Numbers

Every number traces to a record id. When correcting one, grep the vault for
everywhere else it is cited — a number fixed in one note and left standing in
another is worse than not fixing it.
