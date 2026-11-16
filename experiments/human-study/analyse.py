"""Human study readout: the raters' results files against key.json. Win rate of GRPO-DFM264 against each opponent
("no clear difference" = half; bootstrap over prompts), the strength on the 5-point scale, agreement between raters on
the shared pairs, how often each judge prefers the same answer as the raters, the effect of the remaining length
difference, and time per pair. Practice pairs are left out. Writes data/human-study/readout.json.
Plan and expectations: decisions-log 2026-11-16.

    PYTHONPATH=. python experiments/human-study/analyse.py --selftest
    PYTHONPATH=. python experiments/human-study/analyse.py
"""

import argparse
import json
import random
import statistics as st
from itertools import combinations
from pathlib import Path

from lib import paths

DATA = paths.DATA / "human-study"
RESULTS = DATA / "results"
HELD = paths.DATA / "grpo" / "heldout"
PANEL = paths.DATA / "grpo" / "heldout-panel"
JUDGES = ("pplx", "dsv41flash", "clef", "clf-dfm1088")
OPPONENTS = ("base", "sft", "dpo")
DRAWS = 10000


def win(g: int) -> float:
    return 1.0 if g > 0 else 0.5 if g == 0 else 0.0


def sign(x: float) -> int:
    return (x > 0) - (x < 0)


def ratings(key: dict, results: list[dict]) -> list[dict]:
    """One row per rated pair; g is the preference for GRPO on -2..2 (the page records it for B)."""
    out = []
    for res in results:
        r = res["rater"]
        if res["set_sha"] != key["set_sha"]:
            raise SystemExit(f"results of {r} are for set {res['set_sha']}, the key is {key['set_sha']}")
        side = {x["id"]: x["grpo_side"] for x in key["raters"][r]}
        for a in res["answers"]:
            if a["practice"] or a["pref_b"] is None:
                continue
            k = key["pairs"][a["id"]]
            g = a["pref_b"] if side[a["id"]] == "B" else -a["pref_b"]
            out.append({"rater": r, "id": a["id"], "prompt_id": k["prompt_id"], "opponent": k["opponent"],
                        "shared": k["shared"], "g": g, "win": win(g), "ms": a["ms"], "comment": a["comment"],
                        "len_grpo": k["grpo"]["n_tokens"], "len_opp": k["opp"]["n_tokens"]})
    return out


def boot(rows: list[dict], field: str, seed: int = 0) -> dict:
    """Mean of field with a 95 % bootstrap interval, resampling prompts (all ratings of a drawn prompt kept)."""
    by = {}
    for x in rows:
        by.setdefault(x["prompt_id"], []).append(x[field])
    if not by:
        return {"n": 0, "mean": None}
    groups, rng = list(by.values()), random.Random(seed)
    mean = st.mean(v for g in groups for v in g)
    draws = []
    for _ in range(DRAWS):
        pick = [v for _ in groups for v in rng.choice(groups)]
        draws.append(st.mean(pick))
    draws.sort()
    return {"n": len(rows), "prompts": len(groups), "mean": mean,
            "ci95": [draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]]}


def weighted_kappa(pairs: list[tuple[int, int]], k: int = 5) -> float | None:
    """Cohen's quadratic-weighted kappa on pooled rating pairs (values -2..2)."""
    if len(pairs) < 2:
        return None
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2  # noqa: E731
    xs, ys = [a for a, _ in pairs], [b for _, b in pairs]
    obs = st.mean(w(a, b) for a, b in pairs)
    exp = st.mean(w(a, b) for a in xs for b in ys)
    return None if exp == 0 else 1 - obs / exp


def agreement(rows: list[dict]) -> dict:
    """Shared pairs: for every two raters, the same of win / no difference / loss, the same direction when neither
    chose 'no clear difference', and the weighted kappa on the 5-point scale."""
    by = {}
    for x in rows:
        if x["shared"]:
            by.setdefault(x["id"], {})[x["rater"]] = x["g"]
    same3, direction, kappa_pairs = [], [], []
    for g in by.values():
        for r1, r2 in combinations(sorted(g), 2):
            a, b = g[r1], g[r2]
            same3.append(sign(a) == sign(b))
            kappa_pairs.append((a, b))
            if a and b:
                direction.append(sign(a) == sign(b))
    mean = lambda v: st.mean(v) if v else None  # noqa: E731
    return {"shared_pairs": len(by), "rater_pairs": len(same3), "same_3way": mean(same3),
            "same_direction": mean(direction), "n_direction": len(direction),
            "weighted_kappa": weighted_kappa(kappa_pairs)}


def judge_scores(judge: str, tag: str) -> dict:
    """(prompt_id, sample) -> the judge's score of that held-out answer, or {} if that judge's file is not there."""
    f = (HELD if judge == "pplx" else PANEL / judge) / f"heldout-scen-{tag}.jsonl"
    if not f.is_file():
        return {}
    return {(r["prompt_id"], r["sample"]): r["reward"] for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}


def judge_agreement(key: dict, rows: list[dict], lookup=judge_scores) -> dict:
    """Per judge, on ratings that are not 'no clear difference': the share where the judge's higher-scored answer is
    the one the rater preferred (a judge tie or a missing score is counted apart)."""
    out, cache = {}, {}
    for j in JUDGES:
        agree, ties, missing = [], 0, 0
        for x in rows:
            if not x["g"]:
                continue
            k = key["pairs"][x["id"]]
            s = []
            for side in ("grpo", "opp"):
                t = k[side]["tag"]
                cache.setdefault((j, t), lookup(j, t))
                s.append(cache[(j, t)].get((k["prompt_id"], k[side]["sample"])))
            if None in s:
                missing += 1
            elif s[0] == s[1]:
                ties += 1
            else:
                agree.append(sign(s[0] - s[1]) == sign(x["g"]))
        out[j] = {"n": len(agree), "agree": st.mean(agree) if agree else None, "judge_ties": ties, "missing": missing}
    return out


def length_effect(rows: list[dict]) -> dict:
    """Ratings where the two answers differ in length: the share won by the longer answer (no difference = half)."""
    v = [x["win"] if x["len_grpo"] > x["len_opp"] else 1 - x["win"] for x in rows if x["len_grpo"] != x["len_opp"]]
    return {"n": len(v), "longer_wins": st.mean(v) if v else None}


def readout(key: dict, results: list[dict], lookup=judge_scores) -> dict:
    rows = ratings(key, results)
    res = {"set_sha": key["set_sha"], "raters": sorted({x["rater"] for x in rows}), "ratings": len(rows)}
    res["win_rate"], res["strength"], res["counts"], res["per_rater"] = {}, {}, {}, {}
    for o in OPPONENTS:
        sub = [x for x in rows if x["opponent"] == o]
        res["win_rate"][o] = boot(sub, "win")
        res["strength"][o] = boot(sub, "g")
        res["counts"][o] = {"grpo_better": sum(x["g"] > 0 for x in sub), "no_difference": sum(x["g"] == 0 for x in sub),
                            "opponent_better": sum(x["g"] < 0 for x in sub)}
        res["per_rater"][o] = {r: st.mean(x["win"] for x in sub if x["rater"] == r)
                               for r in res["raters"] if any(x["rater"] == r for x in sub)}
    res["agreement"] = agreement(rows)
    res["judges"] = judge_agreement(key, rows, lookup)
    res["length"] = length_effect(rows)
    res["minutes"] = {r: round(sum(x["ms"] for x in rows if x["rater"] == r) / 60000, 1) for r in res["raters"]}
    res["median_seconds_per_pair"] = round(st.median(x["ms"] for x in rows) / 1000, 1) if rows else None
    res["comments"] = [{"rater": x["rater"], "id": x["id"], "opponent": x["opponent"], "g": x["g"], "comment": x["comment"]}
                       for x in rows if x["comment"].strip()]
    return res


def show(res: dict, names: dict) -> None:
    print(f"raters {res['raters']}, {res['ratings']} ratings")
    for o in OPPONENTS:
        w, c = res["win_rate"][o], res["counts"][o]
        if not w["n"]:
            continue
        print(f"  GRPO-DFM264 vs {names[o]:15s} win rate {w['mean']:.3f} [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}] "
              f"({c['grpo_better']} / {c['no_difference']} / {c['opponent_better']}; {w['n']} ratings, {w['prompts']} prompts)"
              f"  strength {res['strength'][o]['mean']:+.2f}")
    a = res["agreement"]
    print(f"  raters, {a['shared_pairs']} shared pairs: same win/none/loss {a['same_3way']}, same direction "
          f"{a['same_direction']} (n {a['n_direction']}), weighted kappa {a['weighted_kappa']}")
    for j, v in res["judges"].items():
        print(f"  judge {j:12s} picks the raters' answer {v['agree']} (n {v['n']}, judge ties {v['judge_ties']}, "
              f"missing {v['missing']})")
    print(f"  longer answer wins {res['length']['longer_wins']} (n {res['length']['n']}); minutes {res['minutes']}; "
          f"median {res['median_seconds_per_pair']} s per pair; {len(res['comments'])} comments")


def selftest() -> None:
    key = {"set_sha": "s", "raters": {}, "pairs": {}}
    results = []
    for r in ("R1", "R2"):
        key["raters"][r], ans = [], []
        for i in range(12):
            pid, opp = f"p{i}", OPPONENTS[i % 3]
            shared = i < 3
            key["pairs"][pid] = {"prompt_id": f"P{i}", "opponent": opp, "shared": shared,
                                 "grpo": {"tag": "g", "sample": 0, "n_tokens": 100 + i},
                                 "opp": {"tag": "o", "sample": 1, "n_tokens": 100}}
            side = "A" if (i + (r == "R2")) % 2 else "B"
            key["raters"][r].append({"id": pid, "grpo_side": side})
            want = {"base": 2, "sft": 0, "dpo": -1}[opp]        # GRPO always beats base, ties SFT, loses to DPO
            ans.append({"id": pid, "practice": False, "pref_b": want if side == "B" else -want, "ms": 60000,
                        "comment": "x" if i == 0 else ""})
        ans.append({"id": "x1", "practice": True, "pref_b": 2, "ms": 1, "comment": ""})
        results.append({"rater": r, "set_sha": "s", "answers": ans})
    lookup = lambda j, t: {(f"P{i}", 0 if t == "g" else 1): (1.0 if t == "g" else 0.5) for i in range(12)}  # noqa: E731
    res = readout(key, results, lookup)
    assert res["ratings"] == 24, res["ratings"]
    assert res["win_rate"]["base"]["mean"] == 1.0 and res["win_rate"]["sft"]["mean"] == 0.5
    assert res["win_rate"]["dpo"]["mean"] == 0.0 and res["strength"]["dpo"]["mean"] == -1
    assert res["agreement"]["same_3way"] == 1.0 and res["agreement"]["shared_pairs"] == 3
    j = res["judges"]["pplx"]                                # the judge always prefers GRPO: right on base, wrong on DPO
    assert j["n"] == 16 and j["agree"] == 0.5, j
    assert res["length"]["n"] == 22 and abs(res["length"]["longer_wins"] - 5 / 11) < 1e-12, res["length"]  # i = 0 equal
    assert res["minutes"] == {"R1": 12.0, "R2": 12.0} and len(res["comments"]) == 2
    try:
        ratings(key, [{**results[0], "set_sha": "other"}])
        raise AssertionError("a results file for another set was accepted")
    except SystemExit:
        pass
    print("selftest ok: side mapping (A/B to GRPO's preference), practice left out, win rates and strength, "
          "agreement on shared pairs, judge agreement without ties, minutes and comments, set check")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--results", type=Path, default=RESULTS, help="folder with results-<rater>.json")
    ap.add_argument("--out", type=Path, default=DATA / "readout.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    key = json.loads((DATA / "key.json").read_text(encoding="utf-8"))
    files = sorted(args.results.glob("results-*.json"))
    if not files:
        raise SystemExit(f"no results-*.json in {args.results}")
    res = readout(key, [json.loads(f.read_text(encoding="utf-8")) for f in files])
    show(res, key["names"])
    args.out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
