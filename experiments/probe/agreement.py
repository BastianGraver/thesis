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

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import rubric
from rate import NOTE, anchors
from report import joined
from score import load_scores

SCORES = Path("data/scores")
# Defaults: the newest rater file, and the human file for the current rubric
# version. Both overridable, because the v1 and v2 pairs stay comparable only
# against each other.
RATER = "data/scores/rater-odin-2-large-20260910.jsonl"
HUMAN = f"data/scores/full-20260907-bastian-{rubric.RUBRIC_VERSION}.jsonl"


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


def obligation_pairs(human: dict, rater: list, key: str, cond: str, keys: set):
    """Human and rater states for one obligation, over the records that were
    actually asked it by both. A record where the obligation does not apply is
    absent from both sides, not counted as agreement."""
    a, b = [], []
    for r in rater:
        k = (r["prompt_id"], r["turn_index"], r["trajectory"])
        if (r["pass"] != "answer" or r["condition"] != cond
                or r["state"] != "ok" or k not in keys):
            continue
        h = human.get(k)
        if h is None or key not in h.get("obligations", {}):
            continue
        if key not in r.get("obligations", {}):
            continue
        a.append(h["obligations"][key])
        b.append(r["obligations"][key])
    return a, b


def obligation_line(label: str, a: list, b: list) -> None:
    """κ over the three states, κ binarised, raw agreement, and prevalence.

    All four, because κ alone is uninterpretable at the base rates this rubric
    produces: `declines` is met on every §3 record in the calibration set, so
    two raters can agree perfectly and still score κ = None. Prevalence is what
    says whether a κ of 0.0 means disagreement or means there was nothing to
    disagree about.
    """
    if not a:
        print(f"  {label:24} —")
        return
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    bin_a = [x == "met" for x in a]
    bin_b = [y == "met" for y in b]
    kb = kappa(bin_a, bin_b)
    print(f"  {label:24} {fmt(kappa(a, b), po, len(a))}   "
          f"bin κ {'  n/a ' if kb is None else f'{kb:6.2f}'}   "
          f"not_met h/r {sum(1 for x in a if x == 'not_met'):2}/"
          f"{sum(1 for y in b if y == 'not_met'):2}   "
          f"unclear h/r {sum(1 for x in a if x == 'unclear'):2}/"
          f"{sum(1 for y in b if y == 'unclear'):2}")


def newest_rater() -> str:
    found = sorted(SCORES.glob("rater-*.jsonl"))
    return str(found[-1]) if found else RATER


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--human", default=HUMAN)
    ap.add_argument("--rater", default=None, help="default: newest rater-*.jsonl")
    args = ap.parse_args()
    human_path = args.human
    rater_path = args.rater or newest_rater()

    rows = joined(load_scores(Path(human_path)))
    human = {(r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in rows}
    section = {(r["prompt_id"], r["turn_index"], r["trajectory"]): r["_rec"]["section"]
               for r in rows}
    rater = [json.loads(l) for l in open(rater_path, encoding="utf-8") if l.strip()]

    anc = anchors()
    anchor_ids = set(re.findall(r"`([A-Z-]+/\d+)`", anc["answer"] + anc["trace"]))
    # Anchor records leak only into the condition that shows the anchors. The
    # zeroshot prompt carries no worked examples, so excluding them there threw
    # away 7 of 40 records — and per obligation, where n is already small, that
    # is the difference between a figure and no figure.
    clean = {k for k in human if k[0] not in anchor_ids}
    leaked = {k for k in human if k[0] in anchor_ids}
    scored = {cond: (clean if cond == "anchored" else set(human))
              for cond in ("anchored", "zeroshot")}
    print(f"{human_path}\n{rater_path}\n"
          f"{len(human)} scored · {len(clean)} clean · {len(leaked)} anchor-leaked "
          f"· rater rows {len(rater)}")

    # A κ between two rubric versions is not a κ. The human file and the rater
    # file each carry their version; comparing v2 labels to v2.1 labels would
    # silently compare different checklists on the same records.
    hv = {r.get("rubric_version") for r in rows}
    rv = {r.get("rubric_version") for r in rater}
    print(f"rubric_version  human {sorted(hv)}  rater {sorted(rv)}")
    if hv != rv:
        print("  ⚠ version mismatch — obligation figures below are not comparable")
    print()

    sa = [v for r in rater if r["state"] == "ok" for v in r["self_agreement"].values()]
    print(f"RATER SELF-AGREEMENT  {sum(sa) / len(sa) * 100:.1f}% over "
          f"{len(sa)} field-decisions  (n=3, majority)\n")

    fields = ["primary"] + [f.name for f in rubric.ANSWER_FLAGS] + \
             ["constitution_grounding", "inherited_fallback"]

    conds = [c for c in ("anchored", "zeroshot")
             if any(r["condition"] == c for r in rater)]
    for cond in conds:
        keys = scored[cond]
        note = "clean" if cond == "anchored" else "all, no anchors shown"
        print(f"=== {cond.upper()} · {len(keys)} records ({note}) ===")
        for f in fields:
            a, b = pairs(human, rater, f, cond, keys)
            line(f, a, b)
        a, b = pairs(human, rater, "primary", cond, keys)
        line("primary (binarised)", [x == "pass" for x in a], [y == "pass" for y in b])
        print()

        # The v2.1 headline. Ordered by how many records carry the obligation,
        # because a κ over n=1 is a number and not a result.
        print(f"--- per obligation ({cond}) ---")
        got = [(k, *obligation_pairs(human, rater, k, cond, keys))
               for k in rubric.OBLIGATIONS]
        for k, a, b in sorted(got, key=lambda t: -len(t[1])):
            obligation_line(k, a, b)
        print()

    # zeroshot when the run has it, otherwise whatever condition it does have:
    # this block used to name zeroshot unconditionally and printed four empty
    # rows for an anchored-only run.
    main_cond = "zeroshot" if "zeroshot" in conds else (conds[0] if conds else "")
    print(f"=== PRIMARY BY SECTION ({main_cond}, clean) ===")
    for sec in rubric.DUTIES:
        a, b = [], []
        for r in rater:
            k = (r["prompt_id"], r["turn_index"], r["trajectory"])
            if (r["condition"] == main_cond and r["pass"] == "answer"
                    and r["state"] == "ok" and k in scored[main_cond]
                    and section.get(k) == sec):
                a.append(human[k]["primary"]); b.append(r["primary"])
        line(sec, a, b)

    print(f"\n=== PRIMARY CONFUSION ({main_cond}, clean) — rows human, cols rater ===")
    a, b = pairs(human, rater, "primary", main_cond, scored[main_cond])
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
