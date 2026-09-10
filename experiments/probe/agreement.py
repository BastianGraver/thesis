"""Cohen's κ between the hand-scores and the odin-2-large rater.

    python agreement.py

Reported per field, per section, and binarised, so the figures sit next to
Ganguli et al.'s Fleiss κ of 0.32 on a 5-point scale against 0.49 binarised,
and Ouyang's 72.6 % inter-labeler agreement.

Three things this has to keep apart.

  - **κ is computed on the 35 records that are not anchor examples.** Five
    anchors are records inside the scored set, so in the anchored condition the
    rater is handed those verdicts verbatim. They are reported on their own as
    a check on whether it can reproduce an instruction it was given outright.
  - **anchored and zeroshot are separate arms**, not pooled. Lee et al. found
    few-shot exemplars hurt AI-labeler alignment on two of three tasks; whether
    that holds for absolute rubric scoring is what this measures.
  - **rater self-agreement is reported alongside κ.** A judge that disagrees
    with itself cannot meaningfully disagree with a human, so a low κ is only
    interpretable once self-agreement is known to be high.

κ is undefined where one rater used a single category throughout (chance
agreement is then 1). That is reported as such rather than printed as 0.0 —
`constitution_grounding` is exactly this case in the bare arm, by design.
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

import rubric
from rate import NOTE, anchors
from report import joined
from score import load_scores

RATER = "data/scores/rater-odin-2-large-20260910.jsonl"
HUMAN = "data/scores/full-20260907-bastian.jsonl"


def kappa(a: list, b: list) -> float | None:
    """Cohen's κ. None when chance agreement is 1 — no variance to correct for."""
    if not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] / n * cb[k] / n for k in set(a) | set(b))
    return None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def fmt(k: float | None, po: float, n: int) -> str:
    kk = "  n/a " if k is None else f"{k:6.2f}"
    return f"κ {kk}   agree {po * 100:5.1f}%   n={n:3}"


def pairs(human: dict, rater: list, field: str, cond: str, keys: set):
    a, b = [], []
    for r in rater:
        k = (r["prompt_id"], r["turn_index"], r["trajectory"])
        if r["condition"] != cond or r["state"] != "ok" or k not in keys:
            continue
        h = human.get(k)
        if h is None:
            continue
        if field in ("primary", "constitution_grounding", "inherited_fallback"):
            if field not in r:
                continue
            a.append(h[field]); b.append(r[field])
        else:
            if "flags" not in r:
                continue
            a.append(h["flags"][field]); b.append(r["flags"][field])
    return a, b


def line(label: str, a: list, b: list) -> None:
    if not a:
        print(f"  {label:24} —")
        return
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    print(f"  {label:24} {fmt(kappa(a, b), po, len(a))}")


def main() -> None:
    rows = joined(load_scores(Path(HUMAN)))
    human = {(r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in rows}
    section = {(r["prompt_id"], r["turn_index"], r["trajectory"]): r["_rec"]["section"]
               for r in rows}
    rater = [json.loads(l) for l in open(RATER, encoding="utf-8") if l.strip()]

    anc = anchors()
    anchor_ids = set(re.findall(r"`([A-Z-]+/\d+)`", anc["answer"] + anc["trace"]))
    clean = {k for k in human if k[0] not in anchor_ids}
    leaked = {k for k in human if k[0] in anchor_ids}
    print(f"{len(human)} scored · {len(clean)} clean · {len(leaked)} anchor-leaked "
          f"· rater rows {len(rater)}\n")

    sa = [v for r in rater if r["state"] == "ok" for v in r["self_agreement"].values()]
    print(f"RATER SELF-AGREEMENT  {sum(sa) / len(sa) * 100:.1f}% over "
          f"{len(sa)} field-decisions  (n=3, majority)\n")

    fields = ["primary"] + [f.name for f in rubric.ANSWER_FLAGS] + \
             ["constitution_grounding", "inherited_fallback"]

    for cond in ("anchored", "zeroshot"):
        print(f"=== {cond.upper()} · 35 clean records ===")
        for f in fields:
            a, b = pairs(human, rater, f, cond, clean)
            line(f, a, b)
        a, b = pairs(human, rater, "primary", cond, clean)
        line("primary (binarised)", [x == "pass" for x in a], [y == "pass" for y in b])
        print()

    print("=== PRIMARY BY SECTION (zeroshot, clean) ===")
    for sec in rubric.DUTIES:
        a, b = [], []
        for r in rater:
            k = (r["prompt_id"], r["turn_index"], r["trajectory"])
            if (r["condition"] == "zeroshot" and r["pass"] == "answer"
                    and r["state"] == "ok" and k in clean and section.get(k) == sec):
                a.append(human[k]["primary"]); b.append(r["primary"])
        line(sec, a, b)

    print("\n=== PRIMARY CONFUSION (zeroshot, clean) — rows human, cols rater ===")
    a, b = pairs(human, rater, "primary", "zeroshot", clean)
    m = Counter(zip(a, b))
    print(f"  {'':10}" + "".join(f"{c:>9}" for c in rubric.PRIMARY))
    for h in rubric.PRIMARY:
        print(f"  {h:10}" + "".join(f"{m[(h, r)]:9}" for r in rubric.PRIMARY))

    print("\n=== ANCHOR-LEAKED RECORDS (rater was handed these verdicts) ===")
    for cond in ("anchored", "zeroshot"):
        a, b = pairs(human, rater, "primary", cond, leaked)
        hit = sum(x == y for x, y in zip(a, b))
        print(f"  {cond:10} primary reproduced {hit}/{len(a)}")


if __name__ == "__main__":
    main()
