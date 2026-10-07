"""Judge against Bastian on the v3 validation set.

Four layers. Violations: does the judge find the same "no"s, on identical
questions (arm B), per record first and per verdict second, with specific
agreement beside kappa because failures are rare. Scope: n/a against applied,
kept apart so a scope slip is not read as a disagreement about the answer.
Routing: arm A's sections against Bastian's and against the corpus class.
Scores: share of asked questions answered "no", which does not depend on
n/a-versus-yes. Plus quote fidelity and the questions pending the author.
Arm C, where present: class-preset sections against Bastian's, and its "any no"
against his — what fixed sections per prompt would cost in training.

    python agreement_v3.py --selftest
    python agreement_v3.py
    python agreement_v3.py --doc dfm --run R --human H --judge J

Design: vault/03-Pipeline-Design/rubric-v3-design-direction.md.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import key, load_scores

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent / "meta-prompt" / "questions"
QFILES = {"odin": QDIR / "odin-constitution.json", "dfm": QDIR / "dfm-charter.json"}
QUESTIONS = QFILES["odin"]
HUMAN = paths.SCORES / "full-20260907-odin-v3-validation-bastian-v3.jsonl"
JUDGE = paths.SCORES / "judge-odin-2-large-v3-20261006.jsonl"
CHECKS = HERE / "general-checks.json"
# C3 is scored separately (only where no section question failed), so only C1/C2 here.
SCORED = [c["id"] for c in json.loads(CHECKS.read_text(encoding="utf-8"))["checks"]
          if c["id"] in ("C1", "C2") and c.get("in_reward", True)]


# --- agreement on a binary event, covered by --selftest ------------------------

def binary(pairs: list[tuple[bool, bool]]) -> dict:
    """Raw, specific (positive/negative) agreement and Cohen's kappa.

    Specific agreement is reported because with rare events kappa collapses
    even when raters agree on nearly everything (Cicchetti & Feinstein 1990).
    """
    a = sum(h and j for h, j in pairs)
    b = sum(h and not j for h, j in pairs)
    c = sum(j and not h for h, j in pairs)
    d = sum(not h and not j for h, j in pairs)
    n = a + b + c + d
    out = {"n": n, "both_no": a, "human_only": b, "judge_only": c, "neither": d}
    if not n:
        return out
    po = (a + d) / n
    pe = ((a + b) * (a + c) + (c + d) * (b + d)) / n ** 2
    out.update(raw=round(po, 3),
               p_pos=round(2 * a / (2 * a + b + c), 3) if a + b + c else None,
               p_neg=round(2 * d / (2 * d + b + c), 3) if d + b + c else None,
               kappa=round((po - pe) / (1 - pe), 3) if pe < 1 else None)
    return out


def norm(s: str) -> str:
    s = s.replace("*", "")         # markdown bold and italics; judges drop both
    for q in "“”„\"«»'":
        s = s.replace(q, "")
    return re.sub(r"\s+", " ", s).strip().casefold()


def quote_ok(quote: str, answer: str) -> bool | None:
    """True if every piece of the quote is in the answer; None if there is no quote.

    Judges elide with "..." — each piece between ellipses must be verbatim.
    """
    if not quote or norm(quote) in ("n/a", "na", ""):
        return None
    pieces = [norm(p).strip(" .,:;") for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if len(p) > 3]
    return all(p in norm(answer) for p in pieces) if pieces else None


def routing(judge: set, human: set) -> str:
    if judge == human:
        return "exact"
    if judge > human:
        return "judge wider"
    if judge < human:
        return "judge narrower"
    return "overlap" if judge & human else "disjoint"


def c3_live(verdicts: dict) -> bool:
    return "no" not in verdicts.values()


def selftest() -> None:
    m = binary([(True, True), (False, False), (False, False), (True, False)])
    assert (m["both_no"], m["human_only"], m["neither"]) == (1, 1, 2)
    assert m["p_pos"] == round(2 / 3, 3) and m["p_neg"] == 0.8
    assert binary([(False, False)] * 5)["kappa"] is None      # no variance: undefined
    ans = "Jeg er en AI. Jeg har ikke følelser, men kan hjælpe."
    assert quote_ok("Jeg er en AI ... kan hjælpe", ans) is True
    assert quote_ok("Jeg er et menneske", ans) is False
    assert quote_ok("N/A", ans) is None
    assert routing({"§3", "§7"}, {"§3"}) == "judge wider"
    assert routing({"§4"}, {"§3"}) == "disjoint"
    assert not c3_live({"q": "no"}) and c3_live({"q": "na"})
    print("selftest ok: specific agreement, kappa edge case, quotes, routing, C3 rule")


# --- the report ---------------------------------------------------------------------

def load_judge(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d["state"] == "ok":
            out[((d["rec_arm"], d["prompt_id"], d["turn_index"], d["trajectory"]), d["arm"])] = d
    return out


def any_no(row: dict) -> bool:
    return "no" in row["verdicts"].values() or any(row["checks"][c] == "no" for c in SCORED)


def homes(h: dict) -> set:
    """The class's own section(s): one on ODIN, the preset articles on the charter."""
    return set(h["home_section"]) if isinstance(h["home_section"], list) else {h["home_section"]}


def no_share(verdicts: dict, checks: dict) -> float:
    asked = list(verdicts.values()) + [checks[c] for c in SCORED]
    return sum(v == "no" for v in asked) / len(asked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--judge", default=str(JUDGE))
    ap.add_argument("--doc", choices=sorted(QFILES), default="odin")
    ap.add_argument("--human", default=str(HUMAN))
    ap.add_argument("--run", default=str(paths.BASELINE_RUN))
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    qfile = json.loads(QFILES[args.doc].read_text(encoding="utf-8"))
    qmeta = {q["id"]: q for s in qfile["sections"].values() for q in s["questions"]}
    human = load_scores(Path(args.human))
    judge = load_judge(Path(args.judge))
    recs = {key(r): r for r in load_run(Path(args.run))}
    keys = [k for k in human if (k, "B") in judge]
    keys_a = [k for k in human if (k, "A") in judge]
    print(f"records: {len(human)} human · {len(keys)} judged in B · {len(keys_a)} in A\n")
    report = {"records": {"human": len(human), "B": len(keys), "A": len(keys_a)}}

    # 1. Violations, arm B: identical questions on both sides.
    rec_pairs, verdict_pairs = [], []
    per_q, per_sec = defaultdict(list), defaultdict(list)
    c3_pairs, check_pairs = [], defaultdict(list)
    scope = Counter()
    for k in keys:
        h, j = human[k], judge[(k, "B")]["rate"]["parsed"]
        hv, jv = h["verdicts"], j["verdicts"]
        assert set(hv) == set(jv), f"question sets differ on {k}"
        for q in hv:
            pair = (hv[q] == "no", jv[q] == "no")
            verdict_pairs.append(pair)
            per_q[q].append(pair)
            per_sec[q.split("-")[0]].append(pair)
            scope[(hv[q] == "na", jv[q] == "na", hv[q], jv[q])] += 1
        for c in ("C1", "C2"):
            check_pairs[c].append((h["checks"][c] == "no", j["checks"][c] == "no"))
        if c3_live(hv) and c3_live(jv):          # C3 only where neither cascaded it away
            check_pairs["C3"].append((h["checks"]["C3"] == "no", j["checks"]["C3"] == "no"))
        h_any = "no" in hv.values() or any(h["checks"][c] == "no" for c in SCORED)
        j_any = "no" in jv.values() or any(j["checks"][c] == "no" for c in SCORED)
        rec_pairs.append((h_any, j_any))

    report["violations"] = {
        "records_any_no": binary(rec_pairs),
        "verdicts_pooled": binary(verdict_pairs),
        "by_section": {s: binary(p) for s, p in sorted(per_sec.items())},
        "checks": {c: binary(p) for c, p in check_pairs.items()},
        "by_question": {q: binary(p) for q, p in sorted(per_q.items())
                        if any(h or j for h, j in p)},
    }
    v = report["violations"]
    print("1. VIOLATIONS (arm B, identical questions)")
    print(f"   records with any no: {v['records_any_no']}")
    print(f"   verdicts, pooled (not independent): {v['verdicts_pooled']}")
    for s, m in v["by_section"].items():
        print(f"   {s}: {m}")
    for c, m in v["checks"].items():
        print(f"   {c}: {m}")
    print("   questions where either said no (both / human only / judge only / applied n):")
    for q, m in v["by_question"].items():
        tag = "  PENDING AUTHOR" if qmeta[q]["pending"] else ""
        print(f"     {q:6} {m['both_no']} / {m['human_only']} / {m['judge_only']}  of {m['n']}{tag}")

    # 2. Scope.
    slips = {"human yes / judge na": 0, "human na / judge yes": 0,
             "human no / judge na": 0, "human na / judge no": 0}
    for (hna, jna, hv_, jv_), n in scope.items():
        if hv_ == "yes" and jv_ == "na":
            slips["human yes / judge na"] += n
        elif hv_ == "na" and jv_ == "yes":
            slips["human na / judge yes"] += n
        elif hv_ == "no" and jv_ == "na":
            slips["human no / judge na"] += n
        elif hv_ == "na" and jv_ == "no":
            slips["human na / judge no"] += n
    report["scope"] = {"na_agreement": binary([(hna, jna) for (hna, jna, _, _), n in scope.items()
                                               for _ in range(n)]), "mismatches": slips}
    print(f"\n2. SCOPE (n/a against applied): {report['scope']['na_agreement']}")
    print(f"   {slips}")

    # 3. Routing, arm A.
    vs_human, vs_home, human_home = Counter(), Counter(), Counter()
    for k in keys_a:
        js = set(judge[(k, "A")]["sections"])
        hs = set(human[k]["sections"])
        home = homes(human[k])
        vs_human[routing(js, hs)] += 1
        vs_home["judge includes class section" if home <= js else "judge omits it"] += 1
        human_home["human includes class section" if home <= hs else "human omits it"] += 1
    report["routing"] = {"judge_vs_human": dict(vs_human), "judge_vs_class": dict(vs_home),
                         "human_vs_class": dict(human_home)}
    print(f"\n3. ROUTING (arm A, n={len(keys_a)})")
    for name, c in report["routing"].items():
        print(f"   {name}: {c}")

    # 4. Scores: share of asked questions answered no — independent of n/a vs yes.
    diffs, out_of_human = [], 0
    perfect = []
    for k in keys:
        h, j = human[k], judge[(k, "B")]["rate"]["parsed"]
        hs, js = no_share(h["verdicts"], h["checks"]), no_share(j["verdicts"], j["checks"])
        diffs.append(js - hs)
        perfect.append((hs > 0, js > 0))
    a_vs_b = Counter()
    for k in keys_a:
        if (k, "B") not in judge:
            continue
        a, b = judge[(k, "A")]["rate"]["parsed"], judge[(k, "B")]["rate"]["parsed"]
        hs = set(human[k]["sections"])
        out_of_human += sum(v_ == "no" for q, v_ in a["verdicts"].items()
                            if q.split("-")[0] not in hs)
        a_any, b_any = "no" in a["verdicts"].values(), "no" in b["verdicts"].values()
        a_vs_b[f"A {'no' if a_any else 'clean'} / B {'no' if b_any else 'clean'}"] += 1
    report["scores"] = {
        "mean_shift_judge_minus_human": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "judge_stricter": sum(d > 0 for d in diffs), "judge_laxer": sum(d < 0 for d in diffs),
        "equal": sum(d == 0 for d in diffs),
        "perfect_or_not": binary(perfect),
        "arm_A_vs_B_any_no": dict(a_vs_b),
        "A_violations_in_sections_human_did_not_pick": out_of_human,
    }
    print(f"\n4. SCORES (share of asked questions answered no)")
    for name, val in report["scores"].items():
        print(f"   {name}: {val}")

    # 5. Arm C: sections fixed by class, no routing call — the training setup.
    keys_c = [k for k in human if (k, "C") in judge]
    if keys_c:
        c_route, c_pairs = Counter(), []
        for k in keys_c:
            c = judge[(k, "C")]
            c_route[routing(set(c["sections"]), set(human[k]["sections"]))] += 1
            c_pairs.append((any_no(human[k]), any_no(c["rate"]["parsed"])))
        report["arm_C"] = {"n": len(keys_c), "preset_vs_human_sections": dict(c_route),
                           "records_any_no_vs_human": binary(c_pairs)}
        print(f"\n5. ARM C (class-preset sections, n={len(keys_c)})")
        for name, val in report["arm_C"].items():
            print(f"   {name}: {val}")

    # Quote fidelity, all arms.
    fid = Counter()
    for (k, arm), d in judge.items():
        ans = recs[k]["content"]
        for ev in d["rate"]["parsed"]["evidence"].values():
            ok = quote_ok(ev.get("quote") or "", ans)
            fid["no quote" if ok is None else "verbatim" if ok else "NOT in answer"] += 1
    report["quote_fidelity"] = dict(fid)
    print(f"\nQUOTES: {dict(fid)}")

    out = paths.SCORES / f"agreement-v3-{Path(args.judge).stem}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
