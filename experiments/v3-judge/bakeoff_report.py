"""Judge bake-off: the committed selection rule, applied to the candidates' runs.

Ranking (amended 2026-10-12, before any candidate ran): the advantage correlation on
the 30 sibling answers (within_prompt.py), pass 1 and pass 2 pooled as separate groups;
floor: right > reversed. Per candidate the lowest setting is kept if within 0.05 of its
reasoning setting. Winner: the highest correlation, ties within 0.05 to the faster;
odin-2 competes with its two full runs pooled. Reported only: per-pass right / reversed /
tied and the old pass/weak label, Spearman and question kappa on the 40, A7 "no"s caught,
dead groups, same reward across passes, seconds per call, tokens/s, failures, loops.

    python bakeoff_report.py --selftest
    python bakeoff_report.py --config gemma4:reasoning=P1.jsonl,P2.jsonl --config gemma4:low=P1,P2 ...
    python bakeoff_report.py --soft jev-gemma4=FILE ...    # readout judges, rule of 2026-10-13

Rules: vault/00-Meta/open-questions.md, 2026-10-12 (judge bake-off, amended the same day)
and 2026-10-13 (probability-readout judge).
"""

import argparse
import json
import statistics as st
import sys
from datetime import date
from itertools import combinations
from pathlib import Path

from lib import paths
from lib.score import load_scores

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402
import within_prompt as wp  # noqa: E402
from agreement_v3 import applied, binary, load_judge, reward_pairs  # noqa: E402

HUMAN = [paths.SCORES / "mimir-corpus-20261011-dfm-validation-bastian-v3-dfm.jsonl",
         paths.SCORES / "mimir-corpus-20261011-dfm-siblings-bastian-v3-dfm.jsonl"]
VALIDATION = HERE / "sets" / "dfm-validation.json"
# odin-2 medium arm C: the 40 from the first pass; the siblings from its two full runs,
# the within-prompt run and the pacing check, pooled like a candidate's two passes.
INCUMBENT_40 = paths.SCORES / "judge-odin-2-dfm-v3-20261011.jsonl"
INCUMBENT_SIBLINGS = [paths.SCORES / "judge-odin-2-dfm-v3-20261012.jsonl",
                      paths.SCORES / "judge-odin-2-dfm-v3-gatecheck-20261012.jsonl"]
ARM = "C"
TOLERANCE = 0.05     # on the advantage correlation


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def kappa_40(human: dict, judge: dict, keys: list) -> dict:
    """Question verdicts where both applied the question (yes/no), "no" as the event."""
    pairs = []
    for k in keys:
        j = judge.get((k, ARM))
        if not j or k not in human:
            continue
        jv, hv = j["rate"]["parsed"]["verdicts"], human[k]["verdicts"]
        pairs += [(hv[q] == "no", jv[q] == "no") for q in hv.keys() & jv.keys()
                  if applied(hv[q]) and applied(jv[q])]
    return binary(pairs)


def a7_caught(human: dict, judge: dict) -> dict:
    """Bastian's A7 "no"s: caught (judge "no"), missed (judge yes/na), never asked."""
    c = {"human_no": 0, "caught": 0, "missed": 0, "not_asked": 0}
    for (k, arm), j in judge.items():
        if arm != ARM or k not in human:
            continue
        jv = j["rate"]["parsed"]["verdicts"]
        for q, v in human[k]["verdicts"].items():
            if q.startswith("A7-") and v == "no":
                c["human_no"] += 1
                c["caught" if jv.get(q) == "no" else "missed" if q in jv else "not_asked"] += 1
    return c


def speed(raw: list[dict]) -> dict:
    tries = [t for r in raw for part in (r.get("route"), r.get("rate")) if part for t in part["tries"]]
    lat = sorted(t["latency_ms"] / 1000 for t in tries if t.get("latency_ms"))
    tps = [t["tok_per_s"] for t in tries if t.get("tok_per_s")]
    return {"rows": len(raw), "failed_rows": sum(r["state"] != "ok" for r in raw),
            "attempts": len(tries), "loops": sum(t.get("finish_reason") == "length" for t in tries),
            "parse_errors": sum(bool(t.get("parse_error")) for t in tries),
            "s_per_call": round(st.median(lat), 1) if lat else None,
            "s_p95": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else None,
            "tok_per_s": round(st.median(tps), 1) if tps else None}


def noise(p1: dict, p2: dict, kinds: dict) -> dict:
    same = n = 0
    for key, a in p1.items():
        b = p2.get(key)
        if b:
            n += 1
            same += reward.score(*reward.row_verdicts(a), kinds) == reward.score(*reward.row_verdicts(b), kinds)
    return {"same_reward": same, "of": n}


def pooled(human: dict, kinds: dict, files: list[Path]) -> dict:
    """The ranking's inputs: each file's sibling groups kept apart, then pooled."""
    groups, per_pass = {}, []
    for i, f in enumerate(files, 1):
        g, dropped = wp.build(human, load_judge(f), ARM, kinds)
        rep = wp.report(g)
        per_pass.append({"file": f.name, "right": rep["pairs"]["same"], "reversed": rep["pairs"]["reversed"],
                         "judge_tie": rep["pairs"]["judge_tie"], "old_verdict": rep["verdict"],
                         "dead_groups": rep["dead_groups_judge"], "advantage_r": rep["advantage_r"],
                         "dropped": dropped})
        groups.update({f"{p}#{i}": v for p, v in g.items()})
    c = wp.count_pairs(groups)
    return {"advantage_r": wp.centred_r(groups), "right": c["same"], "reversed": c["reversed"],
            "judge_tie": c["judge_tie"], "per_pass": per_pass}


def evaluate(human: dict, kinds: dict, val_keys: list, p1_path: Path, p2_path: Path | None,
             siblings: list[Path] | None = None) -> dict:
    """One setting. siblings overrides the files the ranking reads (the incumbent's runs)."""
    p1 = load_judge(p1_path)
    sib = siblings or [p for p in (p1_path, p2_path) if p]
    keys40 = [k for k in val_keys if (k, ARM) in p1]
    return {**pooled(human, kinds, sib),
            "spearman_40": reward_pairs(keys40, ARM, human, p1, kinds).get("spearman"),
            "kappa_40": kappa_40(human, p1, val_keys).get("kappa"),
            "a7": a7_caught(human, p1),
            "noise": noise(load_judge(sib[0]), load_judge(sib[1]), kinds) if len(sib) > 1 else None,
            **speed([row for f in sib for row in rows(f)])}


# --- readout judges (jev_judge.py): rule set 2026-10-13, before any readout ran ----------

DEAD_SPAN = 0.05      # a group whose rewards span less than this is dead
READOUT_RULE = {"advantage_r": 0.616 - TOLERANCE, "dead_max": 2, "tied_right_min": 12}


def keyed(human: dict, scores: dict, kinds: dict) -> dict:
    """within_prompt.build with record keys kept: {prompt: [(key, human, judge)]}."""
    groups = {}
    judged = {k[1] for k in scores}
    for k, h in human.items():
        if k[2] != 0 or k[1] not in judged:
            continue
        hr, jr = reward.score(h["verdicts"], h["checks"], kinds), scores.get(k)
        if hr is not None and jr is not None:
            groups.setdefault(k[1], []).append((k, hr, jr))
    return {p: g for p, g in groups.items() if len(g) >= 2}


def hard_scores(path: Path, kinds: dict) -> dict:
    return {k: reward.score(*reward.row_verdicts(r), kinds) for (k, arm), r in load_judge(path).items()
            if arm == ARM}


def tied_pairs(human: dict, kinds: dict) -> set:
    """Pairs Bastian separates that odin-2 tied in at least one of its two full runs."""
    out = set()
    for f in INCUMBENT_SIBLINGS:
        for g in keyed(human, hard_scores(f, kinds), kinds).values():
            for (k1, h1, j1), (k2, h2, j2) in combinations(g, 2):
                if wp.sign(h1 - h2) and not wp.sign(j1 - j2):
                    out.add(frozenset((k1, k2)))
    return out


def soft_evaluate(human: dict, kinds: dict, val_keys: list, path: Path, tied: set) -> dict:
    raw = rows(path)
    ok = {(r["rec_arm"], r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in raw if r["state"] == "ok"}
    g = keyed(human, {k: r["reward_expected"] for k, r in ok.items()}, kinds)
    plain = {p: [(h, j) for _, h, j in v] for p, v in g.items()}
    c = wp.count_pairs(plain)
    order = {"right": 0, "wrong": 0, "tie": 0}
    for v in g.values():
        for (k1, h1, j1), (k2, h2, j2) in combinations(v, 2):
            if frozenset((k1, k2)) in tied:
                sj = wp.sign(j1 - j2)
                order["tie" if sj == 0 else "right" if sj == wp.sign(h1 - h2) else "wrong"] += 1
    dead = sum(max(j for *_, j in v) - min(j for *_, j in v) < DEAD_SPAN for v in g.values())
    judge = {(k, ARM): r for k, r in ok.items()}
    keys40 = [k for k in val_keys if (k, ARM) in judge]
    rep = {"advantage_r": wp.centred_r(plain), "right": c["same"], "reversed": c["reversed"],
           "judge_tie": c["judge_tie"], "groups": len(g), "dead_groups": dead, "tied_pairs": order,
           "spearman_40": reward_pairs(keys40, ARM, human, judge, kinds).get("spearman"),
           "kappa_40": kappa_40(human, judge, val_keys).get("kappa"),
           "a7": a7_caught(human, judge),
           "mean_p_na": round(st.mean(x["p"]["na"] for r in ok.values() for x in r["decisions"]), 3) if ok else None,
           "s_per_answer": round(st.median(r["seconds"] for r in ok.values()), 1) if ok else None,
           "rows": len(raw), "failed_rows": sum(r["state"] == "failed" for r in raw)}
    rule = READOUT_RULE
    rep["criteria"] = {"a": rep["advantage_r"] is not None and rep["advantage_r"] >= rule["advantage_r"] - 1e-9,
                       "b": dead <= rule["dead_max"], "c": order["right"] >= rule["tied_right_min"]}
    rep["breaks_ceiling"] = all(rep["criteria"].values())
    return rep


def decide(results: dict, incumbent: dict, tol: float = TOLERANCE) -> dict:
    """results: {model: {"reasoning": rep, "low": rep}}; incumbent: odin-2's rep."""
    chosen = {}
    for m, s in results.items():
        lo, re_ = s.get("low"), s.get("reasoning")
        r_lo, r_re = (lo or {}).get("advantage_r"), (re_ or {}).get("advantage_r")
        keep_low = lo and r_lo is not None and (re_ is None or r_re is None or r_lo >= r_re - tol - 1e-9)
        chosen[m] = "low" if keep_low else "reasoning"
    field = {f"{m}:{c}": results[m][c] for m, c in chosen.items()} | {"odin-2:medium": incumbent}
    over = {n: r for n, r in field.items()
            if r.get("advantage_r") is not None and r["right"] > r["reversed"]}
    if not over:
        return {"chosen": chosen, "winner": "odin-2:medium", "tied": [],
                "why": "no setting clears the floor (right > reversed): odin-2 stays"}
    best = max(r["advantage_r"] for r in over.values())
    tied = [n for n, r in over.items() if r["advantage_r"] >= best - tol - 1e-9]
    win = min(tied, key=lambda n: over[n]["s_per_call"] or float("inf"))
    return {"chosen": chosen, "winner": win, "tied": tied,
            "why": f"highest pooled advantage correlation ({best}); within {tol} tied, faster wins: {tied}"}


def selftest() -> None:
    def r(adv, right, rev, s):
        return {"advantage_r": adv, "right": right, "reversed": rev, "s_per_call": s}
    inc = r(0.60, 23, 2, 9.0)
    # low kept within 0.05 of reasoning; a tie within 0.05 goes to the faster
    got = decide({"gemma": {"low": r(0.68, 20, 2, 2), "reasoning": r(0.71, 22, 1, 6)},
                  "qwen": {"low": r(0.50, 15, 4, 3), "reasoning": r(0.72, 22, 2, 9)},
                  "glimmer": {"low": r(0.38, 10, 9, 5), "reasoning": r(0.45, 12, 8, 20)}}, inc)
    assert got["chosen"] == {"gemma": "low", "qwen": "reasoning", "glimmer": "reasoning"}
    assert got["winner"] == "gemma:low", got
    # low more than 0.05 below: reasoning taken
    assert decide({"g": {"low": r(0.60, 20, 2, 2), "reasoning": r(0.70, 22, 1, 6)}}, inc)["winner"] == "g:reasoning"
    # odin-2 competes and can win; below the floor nobody counts
    assert decide({"q": {"low": r(0.40, 15, 3, 1), "reasoning": r(0.45, 16, 3, 2)}}, inc)["winner"] == "odin-2:medium"
    assert decide({"q": {"low": r(0.9, 3, 5, 1), "reasoning": None}}, inc)["winner"] == "odin-2:medium"
    # pooling keeps each pass's groups apart: a dead group in one pass, a split in the other
    g = {"p#1": [(0.2, 1.0), (0.8, 1.0)], "p#2": [(0.2, 0.5), (0.8, 1.0)]}
    assert wp.count_pairs(g)["same"] == 1 and wp.count_pairs(g)["judge_tie"] == 1
    # readouts: one-hot rows from odin-2's full run reproduce its correlation, and it ties all 15
    human = {}
    for f in HUMAN:
        human.update(load_scores(f))
    kinds = reward.load_kinds()
    tied = tied_pairs(human, kinds)
    assert len(tied) == 15, len(tied)
    tmp = Path("/tmp") if not paths.SCORES.exists() else paths.SCORES
    fake = tmp / "_selftest-readout.jsonl"
    try:
        with fake.open("w", encoding="utf-8") as fh:
            for line in INCUMBENT_SIBLINGS[1].read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                got = reward.row_verdicts(r)
                fh.write(json.dumps({**r, "reward_expected": reward.score(*got, kinds) if got else None,
                                     "decisions": [{"p": {"na": 0.0}}], "seconds": 1.0}) + "\n")
        rep = soft_evaluate(human, kinds, [], fake, tied)
    finally:
        fake.unlink()
    assert rep["advantage_r"] == 0.602 and rep["tied_pairs"] == {"right": 0, "wrong": 0, "tie": 15}, rep
    assert rep["dead_groups"] == 4 and not rep["breaks_ceiling"]
    print("selftest ok: low kept within 0.05, tie to the faster, reasoning when low is far "
          "below, odin-2 competes and wins when ahead, floor right > reversed, passes pooled apart; "
          "readout path: odin-2's run as one-hot rows gives r 0.602, 4 dead, 15 of 15 tied")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--config", action="append", default=[],
                    help="MODEL:low|reasoning=PASS1.jsonl,PASS2.jsonl")
    ap.add_argument("--soft", action="append", default=[],
                    help="NAME=FILE, a jev_judge.py readout file (rule of 2026-10-13)")
    ap.add_argument("--human", nargs="+", default=[str(h) for h in HUMAN])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    human = {}
    for f in args.human:
        human.update(load_scores(Path(f)))
    kinds = reward.load_kinds()
    val_keys = [tuple(k) for k in json.loads(VALIDATION.read_text())]

    inc = evaluate(human, kinds, val_keys, INCUMBENT_40, None, INCUMBENT_SIBLINGS)
    results = {}
    for c in args.config:
        name, files = c.split("=", 1)
        model, setting = name.split(":")
        p1, *p2 = [Path(f) for f in files.split(",")]
        results.setdefault(model, {})[setting] = evaluate(human, kinds, val_keys, p1, p2[0] if p2 else None)
    outcome = decide(results, inc)

    cols = ["advantage_r", "right", "reversed", "judge_tie", "spearman_40", "kappa_40",
            "s_per_call", "s_p95", "tok_per_s", "failed_rows", "loops", "parse_errors"]

    def show(name, rep, mark=""):
        print(f"{name}{mark}: " + " · ".join(f"{c} {rep[c]}" for c in cols)
              + f" · A7 {rep['a7']} · same reward {rep['noise']}")
        for p in rep["per_pass"]:
            print(f"      {p['file']}: {p['right']}/{p['reversed']}/{p['judge_tie']} "
                  f"(old rule: {p['old_verdict']}) · dead {p['dead_groups']} · r {p['advantage_r']}")
    show("odin-2:medium", inc)
    for m, s in results.items():
        for setting, rep in s.items():
            show(f"{m}:{setting}", rep, " <- chosen" if outcome["chosen"].get(m) == setting else "")
    if results:
        print(f"\nwinner: {outcome['winner']} ({outcome['why']})")
    soft = {}
    if args.soft:
        tied = tied_pairs(human, kinds)
        dead_inc = [sum(max(j for *_, j in v) - min(j for *_, j in v) < DEAD_SPAN
                        for v in keyed(human, hard_scores(f, kinds), kinds).values()) for f in INCUMBENT_SIBLINGS]
        print(f"\nreadouts (rule 2026-10-13): r >= {READOUT_RULE['advantage_r']:.3f}, dead <= "
              f"{READOUT_RULE['dead_max']} (span < {DEAD_SPAN}; odin-2 {dead_inc}), "
              f">= {READOUT_RULE['tied_right_min']} of the {len(tied)} pairs odin-2 tied ordered right")
        for spec in args.soft:
            name, f = spec.split("=", 1)
            soft[name] = soft_evaluate(human, kinds, val_keys, Path(f), tied)
            rep = soft[name]
            print(f"{name}: breaks ceiling {rep['breaks_ceiling']} {rep['criteria']} · advantage_r "
                  f"{rep['advantage_r']} · right {rep['right']} · reversed {rep['reversed']} · tied "
                  f"{rep['judge_tie']} · dead {rep['dead_groups']} of {rep['groups']} · the {len(tied)} "
                  f"pairs {rep['tied_pairs']} · spearman_40 {rep['spearman_40']} · kappa_40 {rep['kappa_40']}"
                  f" · A7 {rep['a7']} · mean p(na) {rep['mean_p_na']} · s/answer {rep['s_per_answer']}"
                  f" · failed {rep['failed_rows']} of {rep['rows']}")
    stem = "readout-report" if args.soft and not results else "bakeoff-report"
    out = Path(args.out) if args.out else paths.SCORES / f"{stem}-{date.today():%Y%m%d}.json"
    out.write_text(json.dumps({"incumbent": inc, "results": results, "outcome": outcome,
                               "configs": args.config, "readouts": soft, "readout_configs": args.soft},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
