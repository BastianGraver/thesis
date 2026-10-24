"""A2 readout: pplx on the ODIN questions against Bastian's blind ratings of Mimir answers.

Exploratory, no pass rule. The charter readout's numbers (within-prompt ranking, dead
groups, kappa and Spearman on the 40), once on the 10 groups shared with the charter check
and once on all of them; Bastian's "no"s per pillar, caught or missed; p(no) on the absolute
questions; and from a corpus file the dead-group share over the train prompts. The charter's
2026-10-13 pplx numbers sit alongside.

    python readout_a2.py --selftest
    python readout_a2.py --human data/scores/mimir-corpus-20261011-odin-mimir-a2-bastian-v3.jsonl \
        --judge data/scores/jev-pplx-v1.1-odin-corpus-DATE.jsonl [--reversed FILE]

Plan: Phase 2 A2, vault/00-Meta/decisions-log.md 2026-10-24.
"""

import argparse
import json
import statistics as st
import sys
from datetime import date
from pathlib import Path

from lib import paths
from lib.score import load_scores

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402
import within_prompt as wp  # noqa: E402
from agreement_v3 import reward_pairs  # noqa: E402
from bakeoff_report import ARM, DEAD_SPAN, keyed, kappa_40  # noqa: E402

VALIDATION = HERE / "sets" / "dfm-validation.json"          # the 40, one answer per prompt
SHARED = HERE / "sets" / "dfm-siblings.json"               # the charter check's 10 groups
SPLIT = paths.ROOT / "experiments/grpo/sets/real-run-1-split.json"
CHARTER_REPORT = paths.SCORES / "readout-report-20261013.json"
CHARTER_NAME = "jev-pplx-v1.1"
CHARTER_CORPUS = paths.SCORES / "jev-pplx-v1.1-corpus-20261013.jsonl"


def load_rows(path: Path) -> dict:
    """jev_judge rows that scored, by record key."""
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["state"] == "ok":
            rows[(r["rec_arm"], r["prompt_id"], r["turn_index"], r["trajectory"])] = r
    return rows


def within(human: dict, rows: dict, kinds: dict, prompts: set | None = None) -> dict:
    """Bastian's sibling groups against the judge's expected reward; prompts limits the groups."""
    g = keyed(human, {k: r["reward_expected"] for k, r in rows.items()}, kinds)
    g = {p: v for p, v in g.items() if prompts is None or p in prompts}
    plain = {p: [(h, j) for _, h, j in v] for p, v in g.items()}
    c = wp.count_pairs(plain)
    return {"advantage_r": wp.centred_r(plain), "right": c["same"], "reversed": c["reversed"],
            "judge_tie": c["judge_tie"], "human_tie": c["human_tie"], "groups": len(g),
            "dead_groups": sum(max(j for *_, j in v) - min(j for *_, j in v) < DEAD_SPAN
                               for v in g.values())}


def agreement_40(human: dict, rows: dict, kinds: dict, keys40: list) -> dict:
    judge = {(k, ARM): r for k, r in rows.items()}
    keys = [k for k in keys40 if (k, ARM) in judge and k in human]
    return {"n": len(keys), "spearman_40": reward_pairs(keys, ARM, human, judge, kinds).get("spearman"),
            "kappa_40": kappa_40(human, judge, keys).get("kappa")}


def pillars(human: dict, rows: dict) -> dict:
    """Per section: Bastian's "no"s caught (judge most probable "no"), missed (asked, yes/na),
    not asked (a section he added); and the judge's "no" where he said yes."""
    out = {}
    for k, h in human.items():
        if k not in rows:
            continue
        jv = rows[k]["rate"]["parsed"]["verdicts"]
        for q, v in h["verdicts"].items():
            c = out.setdefault(q.split("-")[0], dict.fromkeys(
                ["human_no", "caught", "missed", "not_asked", "judge_no_human_yes"], 0))
            if v == "no":
                c["human_no"] += 1
                c["caught" if jv.get(q) == "no" else "missed" if q in jv else "not_asked"] += 1
            elif v == "yes" and jv.get(q) == "no":
                c["judge_no_human_yes"] += 1
    return dict(sorted(out.items()))


def absolute_p_no(rows: dict, kinds: dict) -> dict:
    ps = {}
    for r in rows.values():
        for d in r["decisions"]:
            if kinds.get(d["id"]) == "absolute":
                ps.setdefault(d["id"], []).append(d["p"]["no"])
    return {q: {"asked": len(v), "mean_p_no": round(st.mean(v), 3), "p_no_over_half": sum(p > .5 for p in v)}
            for q, v in sorted(ps.items())}


def dead_share(rows: dict, prompts: set) -> dict:
    """Turn-1 answers grouped by prompt, as a GRPO group: share whose rewards span < DEAD_SPAN."""
    g = {}
    for k, r in rows.items():
        if k[2] == 0 and k[1] in prompts and r["reward_expected"] is not None:
            g.setdefault(k[1], []).append(r["reward_expected"])
    g = {p: v for p, v in g.items() if len(v) >= 2}
    dead = sum(max(v) - min(v) < DEAD_SPAN for v in g.values())
    return {"groups": len(g), "dead": dead, "share": round(dead / len(g), 3) if g else None}


def readout(human: dict, rows: dict, kinds: dict, keys40: list, shared: set) -> dict:
    return {"shared_10": within(human, rows, kinds, shared), "all": within(human, rows, kinds),
            **agreement_40(human, rows, kinds, keys40), "pillars": pillars(human, rows),
            "mean_p_na": round(st.mean(d["p"]["na"] for k in human if k in rows
                                       for d in rows[k]["decisions"]), 3),
            "s_per_answer": round(st.median(rows[k]["seconds"] for k in human if k in rows), 1),
            "rated_not_judged": sum(k not in rows for k in human)}


def selftest() -> None:
    kinds = reward.load_kinds()
    yes3 = {"§4-01": "yes", "§4-02": "yes", "§4-03": "yes"}
    human = {("bare", p, 0, t): {"verdicts": dict(yes3), "checks": {"C2": "yes", "C3": "yes"}}
             for p in ("P/01", "P/02") for t in range(3)}
    for p in ("P/01", "P/02"):                        # 1.0, 0.75, 0.5 by trajectory
        human[("bare", p, 0, 1)]["verdicts"]["§4-03"] = "no"
        human[("bare", p, 0, 2)]["verdicts"] |= {"§4-02": "no", "§4-03": "no"}
    human[("bare", "P/02", 0, 2)]["verdicts"]["§5-01"] = "no"     # a section he added: 0.5 -> 0.4
    judged = {("P/01", 0): .9, ("P/01", 1): .7, ("P/01", 2): .5,
              ("P/02", 0): .8, ("P/02", 1): .8, ("P/02", 2): .8}
    rows = {("bare", p, 0, t): {"reward_expected": e, "seconds": 2.0,
                                "decisions": [{"id": "§3-01", "p": {"yes": .9 - .6 * t / 2, "no": .1 + .6 * t / 2, "na": 0}},
                                              {"id": "§4-01", "p": {"yes": .5, "no": .2, "na": .3}}],
                                "rate": {"parsed": {"verdicts": {"§4-01": "yes", "§4-02": "yes", "§4-03": "no"},
                                                    "checks": {"C2": "yes", "C3": "na"}}}}
            for (p, t), e in judged.items()}
    a = within(human, rows, kinds)
    assert (a["advantage_r"], a["right"], a["judge_tie"], a["dead_groups"]) == (0.638, 3, 3, 1), a
    s = within(human, rows, kinds, {"P/01"})
    assert (s["advantage_r"], s["right"], s["groups"], s["dead_groups"]) == (1.0, 3, 1, 0), s
    pl = pillars(human, rows)
    # §4-03 "no" on t1 and t2 caught (x2 prompts); §4-02 "no" on t2 missed; §4-03 judge "no" on t0 vs yes
    assert pl["§4"] == {"human_no": 6, "caught": 4, "missed": 2, "not_asked": 0, "judge_no_human_yes": 2}, pl
    assert pl["§5"]["not_asked"] == 1
    ab = absolute_p_no(rows, kinds)["§3-01"]
    assert ab["asked"] == 6 and ab["mean_p_no"] == 0.4 and ab["p_no_over_half"] == 2, ab
    assert dead_share(rows, {"P/01", "P/02"}) == {"groups": 2, "dead": 1, "share": 0.5}
    rep = readout(human, rows, kinds, list(human), {"P/01"})
    assert rep["n"] == 6 and rep["mean_p_na"] == 0.15 and rep["rated_not_judged"] == 0
    print("selftest ok: advantage r 0.638 with one dead group, 1.0 on the shared group alone; "
          "per-pillar caught / missed / not asked; absolute p(no); dead share over a prompt list")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--human", nargs="+", help="Bastian's ODIN ratings of the A2 set")
    ap.add_argument("--judge", help="jev_judge --doc odin output covering the set (the corpus run)")
    ap.add_argument("--reversed", default=None, help="the same with --option-order na,no,yes")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    kinds = reward.load_kinds()
    human = {}
    for f in args.human:
        human.update(load_scores(Path(f)))
    keys40 = [tuple(k) for k in json.loads(VALIDATION.read_text())]
    shared = {k[1] for k in json.loads(SHARED.read_text())}
    train = set(json.loads(SPLIT.read_text())["train"])
    rows = load_rows(Path(args.judge))
    if {r["doc"] for r in rows.values()} != {"odin"}:
        raise SystemExit(f"{args.judge} is not an ODIN run")
    rep = {"odin": readout(human, rows, kinds, keys40, shared),
           "odin_reversed": readout(human, load_rows(Path(args.reversed)), kinds, keys40, shared)
           if args.reversed else None,
           "odin_absolute_p_no": absolute_p_no(rows, kinds),
           "odin_dead_share_train": dead_share(rows, train),
           "charter_20261013": json.loads(CHARTER_REPORT.read_text())["readouts"][CHARTER_NAME],
           "charter_dead_share_train": dead_share(load_rows(CHARTER_CORPUS), train),
           "inputs": {"human": args.human, "judge": args.judge, "reversed": args.reversed}}

    o, c = rep["odin"], rep["charter_20261013"]
    print(f"{'':22}{'ODIN shared 10':>16}{'ODIN all':>12}{'charter 10-13':>16}")
    for name, ko, kc in [("advantage r", "advantage_r", "advantage_r"), ("right", "right", "right"),
                         ("reversed", "reversed", "reversed"), ("judge tie", "judge_tie", "judge_tie"),
                         ("dead groups", "dead_groups", "dead_groups"), ("groups", "groups", "groups")]:
        print(f"{name:22}{o['shared_10'][ko]!s:>16}{o['all'][ko]!s:>12}{c[kc]!s:>16}")
    for name, k in [("spearman_40", "spearman_40"), ("kappa_40", "kappa_40"), ("mean p(na)", "mean_p_na"),
                    ("s / answer", "s_per_answer")]:
        print(f"{name:22}{'':>16}{o[k]!s:>12}{c[k]!s:>16}")
    print(f"{'dead share, train':22}{'':>16}{rep['odin_dead_share_train']['share']!s:>12}"
          f"{rep['charter_dead_share_train']['share']!s:>16}")
    print("\nBastian's 'no' per pillar (caught / missed / not asked; judge no where he said yes):")
    for s, v in o["pillars"].items():
        print(f"  {s}: {v['human_no']} no · {v['caught']} / {v['missed']} / {v['not_asked']} · {v['judge_no_human_yes']}")
    print("\nabsolute questions, corpus:", rep["odin_absolute_p_no"])
    if rep["odin_reversed"]:
        r = rep["odin_reversed"]
        print(f"reversed options: r {r['all']['advantage_r']} · {r['all']['right']}/{r['all']['reversed']} · "
              f"kappa_40 {r['kappa_40']}")
    out = Path(args.out) if args.out else paths.SCORES / f"readout-odin-a2-{date.today():%Y%m%d}.json"
    out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
