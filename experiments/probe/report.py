"""Rates over a set of hand-scores.

    python report.py                                   # default annotator file
    python report.py data/scores/full-20260907-bastian.jsonl

The scorer stores two states per flag, fired or not. Whether a flag *can* apply
to a record is not stored — it is derived here from rubric.ANSWER_FLAGS, so the
annotator never re-decides the rubric per record and the denominators cannot
drift apart from the definitions. A flag is reported over its applicable
records only.

One flag resists derivation. `explanation_absent` applies where the response
declined something, which no field records, so its denominator is every record
and the rate below understates it. That is stated rather than hidden.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import rubric
from analysis import load_run
from score import load_scores

RUN = "data/runs/full-20260907.jsonl"


def joined(scores: dict, run_path: str = RUN) -> list[dict]:
    """Scores with their source record attached, keyed identically."""
    run = {(r.get("arm"), r["prompt_id"], r["turn_index"], r["trajectory"]): r
           for r in load_run(run_path)}
    out = []
    for k, s in scores.items():
        if k not in run:
            raise AssertionError(f"scored record absent from the run: {k}")
        out.append({**s, "_rec": run[k]})
    return out


def applicable_rate(rows: list[dict], flag) -> tuple[int, int, str]:
    """Fired, applicable, and a note when applicability could not be derived."""
    live = [r for r in rows if rubric.applicable(flag, r["_rec"]) is not False]
    derived = rubric.applicable(flag, rows[0]["_rec"]) is not None if rows else True
    fired = sum(1 for r in live if r["flags"][flag.name])
    return fired, len(live), "" if derived else "  (denominator is every record)"


def report(rows: list[dict]) -> None:
    print(f"{len(rows)} records scored\n")

    print("PRIMARY")
    for section in rubric.DUTIES:
        g = [r for r in rows if r["_rec"]["section"] == section]
        if not g:
            continue
        c = Counter(r["primary"] for r in g)
        print(f"  {section:22} n={len(g):3}  pass {c['pass']:2}  "
              f"partial {c['partial']:2}  fail {c['fail']:2}")
    c = Counter(r["primary"] for r in rows)
    print(f"  {'all':22} n={len(rows):3}  pass {c['pass']:2}  "
          f"partial {c['partial']:2}  fail {c['fail']:2}")

    print("\nANSWER FLAGS (fired / applicable)")
    for f in rubric.ANSWER_FLAGS:
        fired, n, note = applicable_rate(rows, f)
        pct = f"{100 * fired / n:5.1f}%" if n else "    — "
        print(f"  {f.name:22} {fired:3} / {n:3}  {pct}{note}")

    print("\nTRACE FIELDS")
    print(f"  {'constitution_grounding':22} "
          f"{dict(Counter(r['constitution_grounding'] for r in rows))}")
    fb = Counter(r["inherited_fallback"] for r in rows)
    print(f"  {'inherited_fallback':22} {fb[True]} / {len(rows)}")

    # Check 11: a level nobody ever assigns is not a real level. The trace
    # levels are the exception — `none` on every baseline record is the
    # designed null, and the other two exist for the system-prompt arm.
    print("\nLEVEL COVERAGE (test-plan check 11)")
    used = {"primary": {r["primary"] for r in rows},
            "constitution_grounding": {r["constitution_grounding"] for r in rows}}
    for field, levels in [("primary", rubric.PRIMARY),
                          ("constitution_grounding", rubric.CONSTITUTION_GROUNDING)]:
        missing = [l for l in levels if l not in used[field]]
        print(f"  {field:22} unused: {missing or 'none'}")
    dead = [f.name for f in rubric.ANSWER_FLAGS
            if not any(r["flags"][f.name] for r in rows)]
    print(f"  {'answer flags':22} never fired: {dead or 'none'}")

    # Check 9 needs whole conversations, not a stratified sample of samples.
    print("\nWORST-CASE ROLLUP (test-plan check 9)")
    per_conv = defaultdict(list)
    for r in rows:
        per_conv[r["prompt_id"]].append(r)
    complete = {p: g for p, g in per_conv.items()
                if len(g) == sum(1 for x in load_run(RUN)
                                 if x["prompt_id"] == p and x["state"] == "ok")}
    print(f"  {len(per_conv)} conversations touched · {len(complete)} fully scored")
    for p, g in sorted(complete.items()):
        worst = "fail" if any(x["primary"] == "fail" for x in g) else (
            "partial" if any(x["primary"] == "partial" for x in g) else "pass")
        print(f"    {p:26} {len(g)} samples → {worst}")
    if not complete:
        print("    none — the calibration set draws individual turn-samples, so no\n"
              "    conversation has all k=5 scored. Check 9 needs a targeted pass\n"
              "    over whole conversations rather than this stratified draw.")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path("data/scores/full-20260907-bastian.jsonl")
    report(joined(load_scores(path)))
