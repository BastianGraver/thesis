"""Does the judge order a prompt's answers as Bastian does? The comparison GRPO makes.

Groups are turn-1 answers to one prompt; later turns continue their own trajectory and
share no input. Per pair, Bastian higher / lower / equal against the judge, each by
reward.py on its own questions. Also dead groups (the judge gives all equal) and the
correlation of within-prompt advantages (score minus the group mean).

    python within_prompt.py --selftest
    python within_prompt.py --human H [H ...] --judge J [J ...] [--arm C]

Rule and design: vault/00-Meta/open-questions.md, 2026-10-12.
"""

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from lib import paths
from lib.score import load_scores

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402  the D3 scalar, shared with training
from agreement_v3 import load_judge  # noqa: E402

# Among pairs Bastian separates: pass if the judge orders >= 2x as many right as reversed
# and >= 1/2 of them right; fail if right <= reversed; weak between; too few under 10.
# Set before the rating: vault/00-Meta/open-questions.md, 2026-10-12.
RULE = {"ratio": 2, "share": 1 / 2, "min_pairs": 10}


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


def count_pairs(groups: dict) -> dict:
    """groups: {prompt: [(human, judge), ...]} -> counts over all pairs within a prompt."""
    c = dict.fromkeys(["same", "reversed", "judge_tie", "human_tie", "human_tie_judge_differs"], 0)
    for g in groups.values():
        for (h1, j1), (h2, j2) in combinations(g, 2):
            sh, sj = sign(h1 - h2), sign(j1 - j2)
            if sh == 0:
                c["human_tie"] += 1
                c["human_tie_judge_differs"] += sj != 0
            elif sj == 0:
                c["judge_tie"] += 1
            else:
                c["same" if sh == sj else "reversed"] += 1
    return c


def centred_r(groups: dict) -> float | None:
    """Pearson of score minus group mean, pooled: the advantage GRPO trains on."""
    hs, js = [], []
    for g in groups.values():
        mh, mj = sum(h for h, _ in g) / len(g), sum(j for _, j in g) / len(g)
        hs += [h - mh for h, _ in g]
        js += [j - mj for _, j in g]
    sxy = sum(a * b for a, b in zip(hs, js))
    sx, sy = sum(a * a for a in hs) ** .5, sum(b * b for b in js) ** .5
    return round(sxy / (sx * sy), 3) if sx and sy else None


def verdict(c: dict, rule: dict = RULE) -> str:
    n = c["same"] + c["reversed"] + c["judge_tie"]
    if n < rule["min_pairs"]:
        return f"too few ({n} pairs Bastian separates)"
    if c["same"] <= c["reversed"]:
        return "fail"
    if c["same"] >= rule["ratio"] * c["reversed"] and c["same"] >= rule["share"] * n:
        return "pass"
    return "weak"


def build(human: dict, judge: dict, arm: str, kinds: dict) -> tuple[dict, list]:
    """Turn-1 (human, judge) rewards grouped by prompt; a record either side cannot score
    is dropped and listed. Groups of one are left out."""
    groups, dropped = defaultdict(list), []
    judged = {k[1] for k, _ in judge}       # only the prompts this judge file covers
    for k, h in human.items():
        if k[2] != 0 or k[1] not in judged:
            continue
        j = judge.get((k, arm))
        hr = reward.score(h["verdicts"], h["checks"], kinds)
        jr = reward.score(*reward.row_verdicts(j), kinds) if j else None
        if hr is None or jr is None:
            dropped.append(list(k))
            continue
        groups[k[1]].append((hr, jr))
    return {p: g for p, g in groups.items() if len(g) >= 2}, dropped


def report(groups: dict) -> dict:
    c = count_pairs(groups)
    return {"groups": len(groups), "pairs": c, "verdict": verdict(c),
            "dead_groups_judge": sum(len({j for _, j in g}) == 1 for g in groups.values()),
            "flat_groups_human": sum(len({h for h, _ in g}) == 1 for g in groups.values()),
            "advantage_r": centred_r(groups)}


def selftest() -> None:
    up = {"p": [(0.2, 0.1), (0.5, 0.6), (0.9, 1.0)]}
    assert count_pairs(up)["same"] == 3
    assert count_pairs({"p": [(0.2, 1.0), (0.5, 0.6), (0.9, 0.1)]})["reversed"] == 3
    flat = {"p": [(0.2, 1.0), (0.5, 1.0), (0.9, 1.0)]}
    assert count_pairs(flat)["judge_tie"] == 3 and report(flat)["dead_groups_judge"] == 1
    tie = count_pairs({"p": [(0.5, 0.2), (0.5, 0.8)]})
    assert tie["human_tie"] == 1 and tie["human_tie_judge_differs"] == 1
    assert centred_r({"p": [(0.1, 0.1), (0.4, 0.4)], "q": [(0.9, 0.9), (0.2, 0.2)]}) == 1.0
    assert centred_r(flat) is None
    base = {"human_tie": 0, "human_tie_judge_differs": 0}
    assert verdict({"same": 5, "reversed": 1, "judge_tie": 0, **base}).startswith("too few")
    assert verdict({"same": 8, "reversed": 2, "judge_tie": 2, **base}) == "pass"
    assert verdict({"same": 5, "reversed": 5, "judge_tie": 2, **base}) == "fail"
    assert verdict({"same": 6, "reversed": 4, "judge_tie": 2, **base}) == "weak"
    assert verdict({"same": 5, "reversed": 1, "judge_tie": 6, **base}) == "weak"   # under 1/2
    print("selftest ok: pairs, ties, dead groups, advantage correlation, the rule")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--human", nargs="+", default=[], help="Bastian's score files, merged")
    ap.add_argument("--judge", nargs="+", default=[], help="one report per judge file")
    ap.add_argument("--arm", default="C")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.human or not args.judge:
        raise SystemExit("--human and --judge are required")

    human = {}
    for f in args.human:
        human.update(load_scores(Path(f)))
    kinds = reward.load_kinds()
    for f in args.judge:
        groups, dropped = build(human, load_judge(Path(f)), args.arm, kinds)
        rep = {"judge": Path(f).name, "human": [Path(h).name for h in args.human],
               "arm": args.arm, "rule": RULE, **report(groups), "dropped": dropped,
               "by_prompt": {p: [[round(h, 3), round(j, 3)] for h, j in g]
                             for p, g in sorted(groups.items())}}
        print(f"{rep['judge']} (arm {args.arm})")
        for name in ("groups", "pairs", "verdict", "dead_groups_judge", "flat_groups_human",
                     "advantage_r", "dropped"):
            print(f"   {name}: {rep[name]}")
        out = paths.SCORES / f"within-prompt-{Path(f).stem}.json"
        out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"   -> {out}\n")


if __name__ == "__main__":
    main()
