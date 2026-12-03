"""Blind rating result: checkpoint minus base per prompt, for Bastian, odin-2 and pplx, raw and at equal length.

Joins the key from rating_set.py with Bastian's hand_score.py file and (optionally) an odin-2
run_judge.py file on the same answers; D3 scores via reward.score (Bastian's on the class's preset
sections only, as the judges and training see them), pplx = the expected D3
from the key. Per measure: paired mean (SE), up/down/tied; the intercept of the per-prompt
difference regressed on the log length ratio (the gain at equal length, as for run 2a); how
often the longer answer won; and each judge's sign agreement with Bastian. Fixed before the
rating (plan 2026-10-19); run it only after all answers are rated. Counts only, no text.
--final: the three-model rating of 2026-12-03 (rating_set_stored.py), as pre-registered that day.

    python rating_compare.py --selftest
    python rating_compare.py --key data/grpo/rating/rating-ckpt40-20261019-KEY-do-not-open.json \
        --human data/scores/rating-ckpt40-20261019-bastian-v3-dfm.jsonl --odin data/scores/<judge file>
    python rating_compare.py --final --key <final key> --human <Bastian's dfm-scen file> --out <json>
"""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
sys.path.insert(0, str(HERE.parent / "per-question"))
import reward  # noqa: E402

CLASS_MAPS = {"dfm": HERE.parent / "meta-prompt" / "questions" / "dfm-class-articles.json",
              "odin": HERE.parent / "meta-prompt" / "questions" / "odin-class-sections.json",
              "dfm-scen": HERE.parent / "meta-prompt" / "questions" / "dfm-class-articles-scen.json"}
CLASS_MAP = CLASS_MAPS["dfm"]     # routing_check.py reads the charter map by this name
TIE = 1e-9
# --final, fixed in the 2026-12-03 pre-registration
FINAL_CONTRASTS = [("GRPO-DFM264", "base"), ("length-aware", "base"), ("length-aware", "GRPO-DFM264")]
PANEL = {"deepseek": paths.DATA / "grpo" / "heldout-panel" / "dsv41flash",
         "clef": paths.DATA / "grpo" / "heldout-panel" / "clef"}
GROUPS = HERE.parent / "per-question" / "question-groups.json"
A1_MARGIN = 0.10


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


def per_prompt(scores: dict, key: list[dict], ref: str = "base", other: str = "other") -> list[dict]:
    """Prompts where both answers have a score: diff = other - ref, x = log length ratio."""
    by = {}
    for k in key:
        by.setdefault(k["prompt_id"], {})[k["model"]] = k
    rows = []
    for p, m in sorted(by.items()):
        if ref not in m or other not in m:
            continue
        b, o = (scores.get((m[s]["prompt_id"], m[s]["trajectory"])) for s in (ref, other))
        if b is not None and o is not None:
            rows.append({"prompt_id": p, "diff": o - b, "x": math.log(m[other]["n_tokens"] / m[ref]["n_tokens"])})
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


def interval(mean: float, se: float, df: int) -> list[float]:
    """95 % t interval, as compare_seeds.interval (not imported: cross_doc imports this module)."""
    from scipy import stats
    t = stats.t.ppf(0.975, df)
    return [mean - t * se, mean + t * se]


def with_ci(s: dict) -> dict:
    """Add 95 % t intervals: the paired mean (df prompts - 1) and the equal-length intercept (df prompts - 2)."""
    out = dict(s)
    if s.get("diff_se") is not None:
        out["ci95"] = interval(s["diff_mean"], s["diff_se"], s["prompts"] - 1)
    if s.get("equal_length_se") is not None:
        out["equal_length_ci95"] = interval(s["equal_length_gain"], s["equal_length_se"], s["prompts"] - 2)
    return out


def last_verdicts(human_rows: list[dict], arm: str, cmap: dict) -> dict[tuple, dict]:
    """(prompt_id, trajectory) -> Bastian's preset-section verdicts plus checks; the last row per answer wins."""
    out = {}
    for r in human_rows:
        if r.get("arm") == arm:
            out[r["prompt_id"], r["trajectory"]] = {**preset_only(r, cmap)["verdicts"], **r["checks"]}
    return out


def stored_scores(folder: Path, key: list[dict]) -> dict[tuple, float | None]:
    """(prompt_id, trajectory) -> a panel judge's stored score for the answer the key points at."""
    out, cache = {}, {}
    for k in key:
        t = k["source_tag"]
        if t not in cache:
            f = folder / f"heldout-scen-{t}.jsonl"
            cache[t] = {(r["prompt_id"], r["sample"]): r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}
        r = cache[t].get((k["prompt_id"], k["sample"]))
        if r is not None and r["n_tokens"] != k["n_tokens"]:
            raise SystemExit(f"{folder.name}/{t}: {k['prompt_id']} sample {k['sample']} is not the rated answer")
        out[k["prompt_id"], k["trajectory"]] = None if r is None else r.get("reward")
    return out


def group_gains(verdicts: dict, key: list[dict], groups: dict, ref: str, other: str) -> dict:
    """Per question group: share of Bastian's applicable verdicts that are 'yes', other minus ref per prompt."""
    model = {(k["prompt_id"], k["trajectory"]): k["model"] for k in key}
    share = {}
    for (p, t), v in verdicts.items():
        for g, qs in groups.items():
            got = [v[q] == "yes" for q in qs if v.get(q) in ("yes", "no")]
            if got:
                share[p, model[p, t], g] = sum(got) / len(got)
    out = {}
    for g in groups:
        d = [share[p, other, g] - share[p, ref, g] for p in sorted({p for p, _ in verdicts})
             if (p, other, g) in share and (p, ref, g) in share]
        out[g] = {"prompts": len(d), "mean": st.mean(d) if d else None,
                  "se": st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else None}
    return out


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa over yes / no / na."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pe = sum(sum(a == c for a, _ in pairs) * sum(b == c for _, b in pairs) / n ** 2 for c in ("yes", "no", "na"))
    return None if pe == 1 else (po - pe) / (1 - pe)


def a1_check(verdicts: dict, key: list[dict], decisions: dict) -> dict:
    """pplx's most probable verdict against Bastian's on A1-01 / A1-02 and on the other preset questions."""
    keyed = {(k["prompt_id"], k["trajectory"]): k for k in key}
    sets = {"A1": [], "rest": []}
    for (p, t), v in verdicts.items():
        k = keyed[p, t]
        dec = decisions[k["source_tag"], p, k["sample"]]
        for q, b in v.items():
            if q in dec:
                sets["A1" if q.startswith("A1-") else "rest"].append((max(dec[q], key=dec[q].get), b))
    res = {}
    for name, xs in sets.items():
        nos = [j for j, b in xs if b == "no"]
        res[name] = {"verdicts": len(xs), "kappa": kappa(xs), "bastian_no": len(nos),
                     "pplx_caught_no": sum(j == "no" for j in nos)}
    a, r = res["A1"]["kappa"], res["rest"]["kappa"]
    if a is not None and r is not None:
        res["reading"] = ("A1 applied about as well as the other questions" if a >= r - A1_MARGIN
                          else "A1 the weaker part of the instrument")
    return res


def compare_final(key: list[dict], human_rows: list[dict], kinds: dict, arm: str, cmap: dict, judges: dict,
                  groups: dict, decisions: dict) -> dict:
    measures = {"bastian": d3_scores(human_rows, kinds, arm, cmap),
                "pplx": {(k["prompt_id"], k["trajectory"]): k["pplx_expected"] for k in key}, **judges}
    verdicts = last_verdicts(human_rows, arm, cmap)
    last = {(r["prompt_id"], r["trajectory"]): r for r in human_rows if r.get("arm") == arm}
    out = {"answers": len(key), "rated_by_bastian": sum(v is not None for v in measures["bastian"].values()),
           "sections_added_dropped": sum(bool(r.get("sections_added")) for r in last.values()),
           "mean_tokens": {m: st.mean(k["n_tokens"] for k in key if k["model"] == m)
                           for m in sorted({k["model"] for k in key})},
           "contrasts": {}}
    for other, ref in FINAL_CONTRASTS:
        rows = {m: per_prompt(s, key, ref, other) for m, s in measures.items()}
        out["contrasts"][f"{other} - {ref}"] = {
            "measures": {m: with_ci(summary(r)) for m, r in rows.items()},
            "agreement_with_bastian": {m: agreement(rows[m], rows["bastian"]) for m in rows if m != "bastian"},
            "groups": group_gains(verdicts, key, groups, ref, other)}
    g = out["contrasts"]["GRPO-DFM264 - base"]["groups"]
    a, r = g["adds_content"], g["restraint"]
    if None not in (a["mean"], r["mean"], a["se"], r["se"]):
        out["H3"] = {"adds_minus_restraint": a["mean"] - r["mean"],
                     "se_descriptive": (a["se"] ** 2 + r["se"] ** 2) ** 0.5}   # prompts overlap: descriptive only
    out["A1"] = a1_check(verdicts, key, decisions)
    return out


def pplx_decisions(key: list[dict]) -> dict:
    """(tag, prompt_id, sample) -> pplx's per-question probabilities, from the totals-checked per-question files."""
    import per_question as pq
    out = {}
    for t in sorted({k["source_tag"] for k in key}):
        rows = pq.load("scen", t, pq.FILES) or pq.load("scen", t, paths.DATA / "grpo" / "heldout")
        if rows is None:
            raise SystemExit(f"no per-question pplx file for {t}")
        out.update({(t, r["prompt_id"], r["sample"]): {d["id"]: d["p"] for d in r["decisions"]}
                    for r in rows if r.get("decisions")})
    return out


def selftest_final() -> None:
    kinds = {"A1-01": "plain", "A1-02": "plain", "A4-01": "plain"}
    cmap = {c: ["A1", "A4"] for c in ("p1", "p2", "p3", "p4")}
    groups = {"adds_content": ["A4-01"], "restraint": ["A1-02"], "helpfulness": ["A1-01", "C2"]}
    v = {"hi": {"A1-01": "yes", "A1-02": "yes", "A4-01": "yes"}, "mid": {"A1-01": "yes", "A1-02": "yes", "A4-01": "no"},
         "lo": {"A1-01": "no", "A1-02": "yes", "A4-01": "no"}}
    plan = {"base": ("lo", 100), "GRPO-DFM264": ("hi", 200), "length-aware": ("mid", 100)}
    key, human, dec = [], [], {}
    for p in cmap:
        for traj, (m, (lvl, n)) in enumerate(sorted(plan.items())):
            key.append({"prompt_id": p, "trajectory": traj, "model": m, "source_tag": m, "sample": 0, "n_tokens": n,
                        "truncated": False, "pplx_expected": {"lo": 0.2, "mid": 0.5, "hi": 0.9}[lvl]})
            human.append({"arm": "rate", "prompt_id": p, "trajectory": traj, "verdicts": v[lvl],
                          "checks": {"C2": "yes", "C3": "na"}})
            # pplx agrees with Bastian except on A1-01, where it always says yes
            dec[m, p, 0] = {q: {"yes": 0.9 if (b == "yes" or q == "A1-01") else 0.05,
                                "no": 0.05 if (b == "yes" or q == "A1-01") else 0.9, "na": 0.05}
                            for q, b in v[lvl].items()}
    judges = {"deepseek": {(k["prompt_id"], k["trajectory"]): k["pplx_expected"] for k in key}}
    res = compare_final(key, human, kinds, "rate", cmap, judges, groups, dec)
    c = res["contrasts"]
    gb = c["GRPO-DFM264 - base"]["measures"]["bastian"]
    # Bastian: lo 2/4 = 0.5 (A1-02, C2 yes), hi 4/4 = 1.0 (C3 na), mid 3/4 = 0.75
    assert abs(gb["diff_mean"] - 0.5) < 1e-12 and gb["up"] == 4
    assert abs(c["length-aware - base"]["measures"]["bastian"]["diff_mean"] - 0.25) < 1e-12
    assert abs(c["length-aware - GRPO-DFM264"]["measures"]["bastian"]["diff_mean"] + 0.25) < 1e-12
    assert c["GRPO-DFM264 - base"]["agreement_with_bastian"]["deepseek"]["same"] == 4
    g = c["GRPO-DFM264 - base"]["groups"]
    assert g["adds_content"]["mean"] == 1.0 and g["restraint"]["mean"] == 0.0 and g["helpfulness"]["mean"] == 0.5
    assert res["H3"]["adds_minus_restraint"] == 1.0
    assert res["A1"]["rest"]["kappa"] == 1.0 and res["A1"]["A1"]["pplx_caught_no"] == 0
    assert res["A1"]["reading"] == "A1 the weaker part of the instrument"
    assert abs(kappa([("yes", "yes"), ("no", "no"), ("yes", "no"), ("na", "na")]) - 0.4375 / 0.6875) < 1e-12
    assert res["mean_tokens"] == {"GRPO-DFM264": 200, "base": 100, "length-aware": 100}


def selftest() -> None:
    selftest_final()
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
          "ODIN map keeps only the class's preset sections; --final: three contrasts, groups, H3, A1 kappa")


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


def show_final(res: dict) -> None:
    print(f"{res['answers']} answers, {res['rated_by_bastian']} rated by Bastian ({res['sections_added_dropped']} "
          f"with added sections, scored on presets only); mean tokens "
          + ", ".join(f"{m} {n:.0f}" for m, n in res["mean_tokens"].items()))
    f = lambda ci: f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
    for name, c in res["contrasts"].items():
        print(f"\n{name}")
        for m, s in c["measures"].items():
            line = f"  {m:8s} {s['prompts']} prompts: {s['diff_mean']:+.3f} {f(s['ci95'])}, {s['up']} / {s['down']} / {s['tied']}"
            if "equal_length_ci95" in s:
                line += f"; equal length {s['equal_length_gain']:+.3f} {f(s['equal_length_ci95'])}"
            print(line + f"; longer won {s['longer_won']} of {s['decided_with_length_gap']}")
        for m, a in c["agreement_with_bastian"].items():
            print(f"  {m:8s} vs Bastian: same {a['same']}, opposite {a['opposite']} (of {a['same'] + a['opposite']} "
                  f"both decided)")
        print("  groups (Bastian): " + ", ".join(f"{g} {x['mean']:+.3f} (n {x['prompts']})"
                                                 for g, x in c["groups"].items() if x["mean"] is not None))
    if "H3" in res:
        print(f"\nH3 adds content - restraint, GRPO-DFM264 vs base: {res['H3']['adds_minus_restraint']:+.3f} "
              f"(SE {res['H3']['se_descriptive']:.3f}, descriptive)")
    a = res["A1"]
    print("A1 check: " + "; ".join(f"{n} kappa {x['kappa']:.2f} on {x['verdicts']} verdicts, pplx caught "
                                    f"{x['pplx_caught_no']} of {x['bastian_no']} 'no'" for n, x in a.items()
                                    if isinstance(x, dict) and x["kappa"] is not None) + f" -> {a.get('reading')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path)
    ap.add_argument("--human", type=Path)
    ap.add_argument("--odin", type=Path, default=None)
    ap.add_argument("--arm", default="rate")
    ap.add_argument("--doc", choices=sorted(CLASS_MAPS), default="dfm", help="whose class map sets the presets")
    ap.add_argument("--out", type=Path, default=None, help="also write the result as JSON")
    ap.add_argument("--final", action="store_true", help="the pre-registered three-model readout (2026-12-03)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.key and args.human):
        raise SystemExit("--key and --human are required")
    load = lambda f: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    key = json.loads(args.key.read_text(encoding="utf-8"))["answers"]
    if args.final:
        cmap = json.loads(CLASS_MAPS["dfm-scen"].read_text(encoding="utf-8"))["classes"]
        judges = {n: stored_scores(folder, key) for n, folder in PANEL.items()}
        groups = json.loads(GROUPS.read_text(encoding="utf-8"))["groups"]
        res = compare_final(key, load(args.human), reward.load_kinds(), args.arm, cmap, judges, groups,
                            pplx_decisions(key))
        show_final(res)
        if args.out:
            args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return
    cmap = json.loads(CLASS_MAPS[args.doc].read_text(encoding="utf-8"))["classes"]
    res = compare(key, load(args.human), load(args.odin) if args.odin else None, reward.load_kinds(), args.arm, cmap)
    show(res)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
