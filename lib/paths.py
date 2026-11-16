"""Every path in the repo, resolved from this file's location.

One place, because the alternative is relative strings like
"data/runs/full-20260907.jsonl" that only work when the script is launched from
one particular directory — and that silently broke when the folders were
reorganised on 2026-09-22.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # code/
DATA = ROOT / "data"
RUNS = DATA / "runs"
SCORES = DATA / "scores"
VERIFICATION = DATA / "verification"
PLOTS = ROOT / "plots"
ENV = ROOT / ".env"
VAULT = ROOT.parent / "vault"

# The canonical baseline run, referenced as a default in several entry points.
BASELINE_RUN = RUNS / "full-20260907.jsonl"
