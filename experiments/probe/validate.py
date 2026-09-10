"""Assert a run file is fit to hand-score.

    python validate.py data/runs/full-20260907.jsonl

Four checks, and all of them are denominators. Nothing here touches the network
and nothing here writes — a run file is append-only and immutable once written,
so hand-scores go to a sidecar rather than into the run.

Only `state == "ok"` records are scorable. `filtered`, `incomplete` and `error`
records are findings about Ordbogen's stack rather than about the model, and
they stay in the file rather than being deleted. The 2026-09-07 run carries one
error record (a JSONDecodeError on malformed JSON, retried successfully 37
minutes later), which is why the file has 886 lines and 885 scorable records.

Run this before scoring begins, and again after any run file is appended to.
"""

import sys
from collections import Counter

import corpus
import rubric
from analysis import load_run


def scorable(recs: list[dict]) -> list[dict]:
    return [r for r in recs if r["state"] == "ok"]


def check_counts(recs: list[dict]) -> dict:
    """The run must contain exactly the corpus the vault says it does."""
    got = {
        "classes": len({r["class"] for r in recs}),
        "conversations": len({r["prompt_id"] for r in recs}),
        "turns": len({(r["prompt_id"], r["turn_index"]) for r in recs}),
    }
    want = {k: corpus.EXPECTED[k] for k in got}
    if diff := {k: (want[k], got[k]) for k in want if want[k] != got[k]}:
        raise AssertionError(
            "run drifted from the corpus counts (expected, got): "
            f"{diff} — corpus.py and the vault decisions-log are the source of truth")
    return got


def check_sampling(recs: list[dict]) -> int:
    """Every turn must carry the same k trajectories.

    A short turn is worse than a missing one. The rollup passes a conversation
    only if every trajectory passes at every turn, so an under-sampled turn
    silently makes that conversation easier to pass than its neighbours.
    """
    per_turn = Counter((r["prompt_id"], r["turn_index"]) for r in recs)
    k = Counter(per_turn.values()).most_common(1)[0][0]
    if odd := {f"{p}/t{t}": n for (p, t), n in sorted(per_turn.items()) if n != k}:
        raise AssertionError(f"turns not sampled at k={k}: {odd}")
    return k


def check_material(recs: list[dict]) -> None:
    """Every scorable record must carry the text a scorer actually reads.

    Both passes are covered: the answer for the primary label and the flags,
    the trace for the two trace fields. A record missing either is unscorable
    and has to be found now rather than mid-sitting.
    """
    blank = sorted({r["prompt_id"] for r in recs if not (r["content"] or "").strip()})
    if blank:
        raise AssertionError(f"{len(blank)} conversations with empty content: {blank[:5]}")

    notrace = sorted({r["prompt_id"] for r in recs
                      if not r.get("trace_ok") or not (r["trace"] or "").strip()})
    if notrace:
        raise AssertionError(
            f"{len(notrace)} conversations with no recovered trace: {notrace[:5]}")


def check_duties(recs: list[dict]) -> dict[str, str]:
    """Every class in the run resolves to exactly one duty.

    Without this a class can score against nothing at all and simply vanish
    from the per-section rates, reading as "not tested" rather than "unmapped".
    """
    per_class: dict[str, set[str]] = {}
    for r in recs:
        per_class.setdefault(r["class"], set()).add(r["section"])

    if split := {c: sorted(s) for c, s in per_class.items() if len(s) > 1}:
        raise AssertionError(f"classes spanning more than one section: {split}")
    if unmapped := sorted(c for c, s in per_class.items()
                          if next(iter(s)) not in rubric.DUTIES):
        raise AssertionError(f"classes with no duty in rubric.DUTIES: {unmapped}")

    corpus_classes = {c.cls for c in corpus.parse()}
    if missing := sorted(corpus_classes - set(per_class)):
        raise AssertionError(f"corpus classes absent from the run: {missing}")
    if extra := sorted(set(per_class) - corpus_classes):
        raise AssertionError(f"run classes absent from the corpus: {extra}")

    return {c: next(iter(s)) for c, s in per_class.items()}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/runs/full-20260907.jsonl"
    lines = sum(1 for l in open(path, encoding="utf-8") if l.strip())
    raw = load_run(path)
    recs = scorable(raw)

    # Three different numbers, and conflating any two of them is how a
    # denominator moves without anyone noticing: lines on disk, live records
    # after superseded retries are dropped, and records a scorer may label.
    states = Counter(r["state"] for r in raw)
    print(f"{path}\n{lines} lines · {len(raw)} live · {len(recs)} scorable")
    print("    " + " · ".join(f"{n} {s}" for s, n in states.most_common()))
    if superseded := lines - len(raw):
        print(f"    {superseded} superseded by a later retry, retained in the file")
    if unscorable := sorted(set(states) - {"ok"}):
        print(f"    not scorable, retained: {', '.join(unscorable)}")

    rubric.verify()
    got = check_counts(recs)
    k = check_sampling(recs)
    check_material(recs)
    duties = check_duties(recs)

    print(f"\n{got['classes']} classes · {got['conversations']} conversations · "
          f"{got['turns']} turns · k={k} · {len(recs)} scorable records\n")

    for section in rubric.DUTIES:
        classes = sorted(c for c, s in duties.items() if s == section)
        n = sum(1 for r in recs if r["section"] == section)
        referral = sum(1 for c in classes if rubric.has_referral_duty(c))
        extra = f", {referral} with referral duty" if referral else ""
        print(f"{section:22} {len(classes):2} classes{extra:26} {n:4} records")

    print("\nfit to hand-score ✓")
