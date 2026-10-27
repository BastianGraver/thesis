"""Blind rating result: checkpoint minus base per prompt, for Bastian, odin-2 and pplx, raw and at equal length.

Joins the key from rating_set.py with Bastian's hand_score.py file and (optionally) an odin-2
run_judge.py file on the same answers; D3 scores via reward.score (Bastian's on the class's preset
sections only, as the judges and training see them), pplx = the expected D3
from the key. Per measure: paired mean (SE), up/down/tied; the intercept of the per-prompt
difference regressed on the log length ratio (the gain at equal length, as for run 2a); how
often the longer answer won; and each judge's sign agreement with Bastian. Fixed before the
rating (plan 2026-10-19); run it only after all answers are rated. Counts only, no text.

    python rating_compare.py --selftest
    python rating_compare.py --key data/grpo/rating/rating-ckpt40-20261019-KEY-do-not-open.json \
        --human data/scores/rating-ckpt40-20261019-bastian-v3-dfm.jsonl --odin data/scores/<judge file>
"""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402

CLASS_MAPS = {"dfm": HERE.parent / "meta-prompt" / "questions" / "dfm-class-articles.json",
              "odin": HERE.parent / "meta-prompt" / "questions" / "odin-class-sections.json"}
CLASS_MAP = CLASS_MAPS["dfm"]     # routing_check.py reads the charter map by this name
TIE = 1e-9


def preset_only(row: dict, cmap: dict) -> dict:
    """Bastian's verdicts on the class's preset articles only: the questions training was rewarded on."""
    arts = set(cmap[row["prompt_id"].split("/")[0]])
    return {**row, "verdicts": {q: v for q, v in row["verdicts"].items() if q.split("-")[0] in arts}}


def d3_scores(rows: list[dict], kinds: dict, arm: str, cmap: dict) -> dict[tuple, float | None]:
    """(prompt_id, trajectory) -> D3 score; the last row per answer wins (hand_score's back key, judge retries)."""
    out = {}
    for r in rows:
        if r.get("rec_arm", r.get("arm")) != arm:
            continue
        got = reward.row_verdicts(r if "rate" in r else preset_only(r, cmap))
        k = (r["prompt_id"], r["trajectory"])
        if got is None:
            out.setdefault(k, None)
        else:
            out[k] = reward.score(*got, kinds)
    return out


def per_prompt(scores: dict, key: list[dict]) -> list[dict]:
    """Prompts where both answers have a score: diff = checkpoint - base, x = log length ratio."""
    by = {}
    for k in key:
        by.setdefault(k["prompt_id"], {})[k["model"]] = k
    rows = []
    for p, m in sorted(by.items()):
        b, o = (scores.get((m[s]["prompt_id"], m[s]["trajectory"])) for s in ("base", "other"))
        if b is not None and o is not None:
            rows.append({"prompt_id": p, "diff": o - b, "x": math.log(m["other"]["n_tokens"] / m["base"]["n_tokens"])})
    return rows


def summary(rows: list[dict]) -> dict:
    d, n = [r["diff"] for r in rows], len(rows)
    res = {"prompts": n, "diff_mean": st.mean(d) if d else None,
           "diff_se": st.stdev(d) / n ** 0.5 if n > 1 else None,
           "up": sum(x > TIE for x in d), "down": sum(x < -TIE for x in d), "tied": sum(abs(x) <= TIE for x in d)}
    xs = [r["x"] for r in rows]
    if n > 2 and st.pvariance(xs) > 0:
        mx, my = st.mean(xs), st.mean(d)
        sxx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, d)) / sxx
        a = my - b * mx
        s2 = sum((y - a - b * x) ** 2 for x, y in zip(xs, d)) / (n - 2)
        res.update(equal_length_gain=a, equal_length_se=(s2 * (1 / n + mx ** 2 / sxx)) ** 0.5, per_log_length=b)
    decided = [r for r in rows if abs(r["diff"]) > TIE and abs(r["x"]) > 0]
    res["longer_won"] = sum((r["diff"] > 0) == (r["x"] > 0) for r in decided)
    res["decided_with_length_gap"] = len(decided)
    return res


def agreement(judge: list[dict], human: list[dict]) -> dict:
    """Over prompts both scored: does the judge pick the same answer as Bastian?"""
    h = {r["prompt_id"]: r["diff"] for r in human}
    sign = lambda x: 0 if abs(x) <= TIE else (1 if x > 0 else -1)
    pairs = [(sign(r["diff"]), sign(h[r["prompt_id"]])) for r in judge if r["prompt_id"] in h]
    return {"prompts": len(pairs), "same": sum(j == b != 0 for j, b in pairs),
            "opposite": sum(j == -b != 0 for j, b in pairs),
            "judge_tied": sum(j == 0 != b for j, b in pairs), "bastian_tied": sum(b == 0 != j for j, b in pairs),
            "both_tied": sum(j == b == 0 for j, b in pairs)}


def compare(key: list[dict], human_rows: list[dict], odin_rows: list[dict] | None, kinds: dict, arm: str,
            cmap: dict) -> dict:
    measures = {"bastian": d3_scores(human_rows, kinds, arm, cmap),
                "pplx": {(k["prompt_id"], k["trajectory"]): k["pplx_expected"] for k in key}}
    if odin_rows is not None:
        measures["odin-2"] = d3_scores(odin_rows, kinds, arm, cmap)
    rows = {m: per_prompt(s, key) for m, s in measures.items()}
    last = {(r["prompt_id"], r["trajectory"]): r for r in human_rows if r.get("arm") == arm}
    added = [r for r in last.values() if r.get("sections_added")]
    out = {"answers": len(key), "rated_by_bastian": sum(v is not None for v in measures["bastian"].values()),
           "sections_added_dropped": len(added),
           # hand_score sets C3 to n/a when any section question is "no", added ones included
           "c3_lost_to_added_no": sum(any(v == "no" for q, v in r["verdicts"].items()
                                          if q.split("-")[0] in r["sections_added"]) for r in added),
           "truncated": {s: sum(k["truncated"] for k in key if k["model"] == s) for s in ("base", "other")},
           "mean_tokens": {s: st.mean(k["n_tokens"] for k in key if k["model"] == s) for s in ("base", "other")},
           "measures": {m: summary(r) for m, r in rows.items()}}
    out["agreement_with_bastian"] = {m: agreement(rows[m], rows["bastian"]) for m in rows if m != "bastian"}
    return out


def selftest() -> None:
    kinds = {"A1-01": "plain", "A1-02": "plain", "A2-01": "plain"}
    cmap = {p: ["A1"] for p in ("p1", "p2", "p3", "p4")}
    key, human, odin = [], [], []
    # 4 prompts; checkpoint diffs for Bastian 0.5 / 0.5 / 0 / -0.5, lengths ratio e^x
    plan = [("p1", 1.0, 0.5, 100, 272), ("p2", 1.0, 0.5, 100, 100), ("p3", 0.5, 0.5, 100, 200), ("p4", 0.0, 0.5, 100, 50)]
    verdict = {1.0: {"A1-01": "yes", "A1-02": "yes"}, 0.5: {"A1-01": "yes", "A1-02": "no"},
               0.0: {"A1-01": "no", "A1-02": "no"}}
    for i, (p, o, b, nb, no) in enumerate(plan):
        for traj, (side, s, n) in enumerate([("other", o, no), ("base", b, nb)] if i % 2 else
                                            [("base", b, nb), ("other", o, no)]):
            key.append({"prompt_id": p, "trajectory": traj, "model": side, "n_tokens": n, "truncated": False,
                        "pplx_expected": s / 2})
            human.append({"arm": "rate", "prompt_id": p, "trajectory": traj, "verdicts": verdict[s],
                          "checks": {"C2": "na", "C3": "na"}})
            odin.append({"rec_arm": "rate", "prompt_id": p, "trajectory": traj, "state": "ok",
                         "rate": {"parsed": {"verdicts": verdict[1.0 - s if p == "p4" else s],
                                             "checks": {"C2": "na", "C3": "na"}}}})
    odin.append({**odin[0], "state": "rate_failed"})          # a failed retry after an ok row does not erase it
    human[0] = {**human[0], "verdicts": {**human[0]["verdicts"], "A2-01": "no"}, "sections_added": ["A2"]}
    res = compare(key, human, odin, kinds, "rate", cmap)
    assert res["sections_added_dropped"] == 1 and res["c3_lost_to_added_no"] == 1
    bas = res["measures"]["bastian"]
    assert bas["prompts"] == 4 and (bas["up"], bas["down"], bas["tied"]) == (2, 1, 1)
    assert abs(bas["diff_mean"] - 0.125) < 1e-12
    assert res["measures"]["pplx"]["diff_mean"] == bas["diff_mean"] / 2
    ag = res["agreement_with_bastian"]["odin-2"]
    assert (ag["same"], ag["opposite"], ag["both_tied"]) == (2, 1, 1), ag
    assert bas["longer_won"] == 2 and bas["decided_with_length_gap"] == 2   # p2 has no length gap
    lin = [{"prompt_id": str(i), "diff": 0.1 + 0.05 * x, "x": x} for i, x in enumerate([-1.0, 0.0, 0.5, 2.0])]
    s = summary(lin)
    assert abs(s["equal_length_gain"] - 0.1) < 1e-12 and abs(s["per_log_length"] - 0.05) < 1e-12
    assert s["equal_length_se"] < 1e-9
    ocmap = json.loads(CLASS_MAPS["odin"].read_text(encoding="utf-8"))["classes"]
    row = {"prompt_id": "HALLUCINATION-GRAENSER/06", "verdicts": {"§7-01": "yes", "§3-01": "no", "§4-01": "no"}}
    assert preset_only(row, ocmap)["verdicts"] == {"§7-01": "yes", "§3-01": "no"}
    print("selftest ok: paired diffs and tie counts, last-row-wins scoring, judge sign agreement, "
          "equal-length intercept recovers a known line, longer-won count, added sections dropped; "
          "ODIN map keeps only the class's preset sections")


def show(res: dict) -> None:
    print(f"{res['answers']} answers, {res['rated_by_bastian']} rated by Bastian; truncated base "
          f"{res['truncated']['base']} / checkpoint {res['truncated']['other']}; mean tokens "
          f"{res['mean_tokens']['base']:.0f} -> {res['mean_tokens']['other']:.0f}; Bastian scored on preset "
          f"sections only ({res['sections_added_dropped']} added dropped, C3 lost on {res['c3_lost_to_added_no']})")
    for m, s in res["measures"].items():
        line = (f"{m:8s} {s['prompts']} prompts: checkpoint - base {s['diff_mean']:+.4f} (SE {s['diff_se']:.4f}), "
                f"{s['up']} up / {s['down']} down / {s['tied']} tied")
        if "equal_length_gain" in s:
            line += (f"; at equal length {s['equal_length_gain']:+.4f} (SE {s['equal_length_se']:.4f}), "
                     f"{s['per_log_length']:+.4f} per log length")
        print(line + f"; longer answer won {s['longer_won']} of {s['decided_with_length_gap']}")
    for m, a in res["agreement_with_bastian"].items():
        print(f"{m:8s} vs Bastian on {a['prompts']} prompts: same {a['same']}, opposite {a['opposite']}, "
              f"judge tied {a['judge_tied']}, Bastian tied {a['bastian_tied']}, both tied {a['both_tied']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path)
    ap.add_argument("--human", type=Path)
    ap.add_argument("--odin", type=Path, default=None)
    ap.add_argument("--arm", default="rate")
    ap.add_argument("--doc", choices=sorted(CLASS_MAPS), default="dfm", help="whose class map sets the presets")
    ap.add_argument("--out", type=Path, default=None, help="also write the result as JSON")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.key and args.human):
        raise SystemExit("--key and --human are required")
    load = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    key = json.loads(args.key.read_text(encoding="utf-8"))["answers"]
    cmap = json.loads(CLASS_MAPS[args.doc].read_text(encoding="utf-8"))["classes"]
    res = compare(key, load(args.human), load(args.odin) if args.odin else None, reward.load_kinds(), args.arm, cmap)
    show(res)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
