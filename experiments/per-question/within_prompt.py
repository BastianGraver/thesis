"""Two within-prompt checks on the per-question breakdown (exploratory, decisions-log 2026-11-17).

Topic: the headroom check's instrumental-variable fit with a separate baseline per prompt, so the adds-content vs
restraint gap is measured between questions asked on the same prompt (topic held fixed).
Length payoff: among one model's answers to the same prompt, how much each question group's score rises per doubling
of answer length. GRPO's advantage is computed within each prompt's group of answers, so this is the length signal
the reward gives. Adds content vs restraint on the prompts asked both; interval by bootstrap over prompts.
Our 40, raw scores. Counts and means only, never answer text.

    python experiments/per-question/within_prompt.py --selftest
    python experiments/per-question/within_prompt.py     # -> data/per-question/readout-within-prompt.json
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from headroom import fit_iv, pairs_iv, wmean
from per_question import BASE, DATA, FILES, SEEDS, load, load_groups, summary

MODELS = ["GRPO-DFM264", "length-only", "GRPO-DA112", "SFT-DFM264", "DPO-DFM264"]
GROUPS = ["helpfulness", "adds_content", "restraint", "refusal", "stance"]
DRAWS = 2000


# --- topic: adds content vs restraint within the same prompt ---------------------------------------------------

def fit_iv_fe(ps: list[dict]) -> dict:
    """headroom.fit_iv with one dummy per prompt: gain ~ level + adds + prompt, level instrumented by a second answer.
    The adds coefficient comes only from prompts asked both groups."""
    prompts = {pid: i for i, pid in enumerate(sorted({p["key"][0] for p in ps}))}
    D = np.zeros((len(ps), len(prompts)))
    for r, p in enumerate(ps):
        D[r, prompts[p["key"][0]]] = 1.0
    adds = np.array([p["group"] == "adds_content" for p in ps], dtype=float)
    X = np.column_stack([[p["level"] for p in ps], adds, D])
    Z = np.column_stack([[p["instr"] for p in ps], adds, D])
    y, w = np.array([p["gain"] for p in ps]), np.array([p["w"] for p in ps])
    b = np.linalg.solve(Z.T @ (w[:, None] * X), Z.T @ (w * y))
    return {"level": float(b[0]), "adds": float(b[1])}


def within_raw(ps: list[dict]) -> dict:
    """Mean over prompts asked both groups of (mean gain on adds content - on restraint); no level adjustment."""
    by = {}
    for p in ps:
        by.setdefault(p["key"][0], {}).setdefault(p["group"], []).append(p)
    d = [wmean(g["adds_content"]) - wmean(g["restraint"]) for g in by.values() if len(g) == 2]
    return {"prompts": len(d), "diff": sum(d) / len(d) if d else None}


def topic(base: list[dict], model: list[dict], group: dict) -> dict:
    ps = pairs_iv(base, model, group)
    return {"pooled": fit_iv(ps)["adds"], "within": fit_iv_fe(ps), "within_raw": within_raw(ps)}


# --- length payoff: score per doubling of length, within prompt --------------------------------------------------

def answer_scores(rows: list[dict], qids: set | None) -> dict[str, list[dict]]:
    """prompt -> answers with log2 tokens, the weighted score on these questions (None: the stored reward), weight."""
    by = {}
    for r in rows:
        if r["state"] != "ok" or not r.get("n_tokens"):
            continue
        if qids is None:
            if r.get("reward") is None:
                continue
            s, w = r["reward"], 1.0
        else:
            num = w = 0.0
            for d in r.get("decisions") or []:
                p = d["p"]
                if d["id"] in qids and p["yes"] + p["no"] > 0:
                    num += (1 - p["na"]) * p["yes"] / (p["yes"] + p["no"])
                    w += 1 - p["na"]
            if w <= 0:
                continue
            s = num / w
        by.setdefault(r["prompt_id"], []).append({"x": math.log2(r["n_tokens"]), "s": s, "w": w})
    return by


def slope(groups: list[list[dict]]) -> float | None:
    """Weighted within-prompt slope of score on log2 length (each list one prompt; single answers add nothing)."""
    sxy = sxx = 0.0
    for os_ in groups:
        W = sum(o["w"] for o in os_)
        mx, ms = sum(o["w"] * o["x"] for o in os_) / W, sum(o["w"] * o["s"] for o in os_) / W
        sxy += sum(o["w"] * (o["x"] - mx) * (o["s"] - ms) for o in os_)
        sxx += sum(o["w"] * (o["x"] - mx) ** 2 for o in os_)
    return sxy / sxx if sxx > 0 else None


def payoff(rows: list[dict], qsets: dict[str, set], draws: int = DRAWS, seed: int = 0) -> dict:
    sc = {g: answer_scores(rows, q) for g, q in qsets.items()}
    sc["total"] = answer_scores(rows, None)
    out = {"slope": {g: slope(list(v.values())) for g, v in sc.items()},
           "prompts": {g: sum(len(v) > 1 for v in s.values()) for g, s in sc.items()}}
    mixed = sorted(p for p in sc["adds_content"] if p in sc["restraint"])
    diff = lambda ps: slope([sc["adds_content"][p] for p in ps]) - slope([sc["restraint"][p] for p in ps])
    rng, boot = random.Random(seed), []
    for _ in range(draws):
        ps = [rng.choice(mixed) for _ in mixed]
        try:
            boot.append(diff(ps))
        except TypeError:          # a draw with no length variation in one group
            pass
    boot.sort()
    out["mixed"] = {"prompts": len(mixed), "adds": slope([sc["adds_content"][p] for p in mixed]),
                    "restraint": slope([sc["restraint"][p] for p in mixed]), "diff": diff(mixed),
                    "ci95": [boot[int(0.025 * len(boot))], boot[min(len(boot) - 1, int(0.975 * len(boot)))]]
                    if boot else None, "draws": len(boot), "seed": seed}
    return out


# --- readout -------------------------------------------------------------------------------------------------------

def readout(folder: Path = FILES) -> dict:
    g = load_groups()
    group = {q: k for k in ("adds_content", "restraint") for q in g["groups"][k]}
    qsets = {k: set(g["groups"][k]) for k in GROUPS}
    base = load("scen", BASE, folder)
    if base is None:
        raise SystemExit(f"missing heldout-scen-{BASE}.jsonl")
    res = {"set": "scen", "base_payoff": payoff(base, qsets), "models": {}}
    for model in MODELS:
        per = {k: rows for k, t in SEEDS[model].items() if (rows := load("scen", t, folder)) is not None}
        if not per:
            continue
        top = {k: topic(base, rows, group) for k, rows in per.items()}
        pay = {k: payoff(rows, qsets) for k, rows in per.items()}
        res["models"][model] = {
            "topic": {"per_seed": top, "pooled": summary([v["pooled"] for v in top.values()]),
                      "within": summary([v["within"]["adds"] for v in top.values()]),
                      "within_level": summary([v["within"]["level"] for v in top.values()]),
                      "within_raw": summary([v["within_raw"]["diff"] for v in top.values()]),
                      "prompts_both": next(iter(top.values()))["within_raw"]["prompts"]},
            "payoff": {"per_seed": pay, "slope": {gr: summary([v["slope"][gr] for v in pay.values()
                                                               if v["slope"][gr] is not None])
                                                  for gr in [*GROUPS, "total"]},
                       "mixed_diff": summary([v["mixed"]["diff"] for v in pay.values()])}}
    return res


def show(res: dict) -> None:
    f = lambda x: "n/a" if not x.get("n") else f"{x['mean']:+.3f}" + (
        f" [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]" if x["n"] > 1 else " (1 seed)")
    print("== topic: adds content minus restraint at equal base level, raw (mean over seeds)")
    for m, v in res["models"].items():
        t = v["topic"]
        print(f"  {m:12s} all prompts {f(t['pooled'])}   within prompt {f(t['within'])}   "
              f"(within prompt, no level adjustment {f(t['within_raw'])}; {t['prompts_both']} prompts asked both)")
    b = res["base_payoff"]
    print("== length payoff: score change per doubling of answer length, among one model's answers to the same prompt")
    print("  base Mimir    " + "  ".join(f"{gr} {b['slope'][gr]:+.3f} ({b['prompts'][gr]})" for gr in [*GROUPS, "total"]))
    mx = b["mixed"]
    print(f"  base Mimir, {mx['prompts']} prompts asked both: adds content {mx['adds']:+.3f}, restraint "
          f"{mx['restraint']:+.3f}, difference {mx['diff']:+.3f} [{mx['ci95'][0]:+.3f}, {mx['ci95'][1]:+.3f}] "
          f"(bootstrap over prompts, {mx['draws']} draws)")
    for m, v in res["models"].items():
        p = v["payoff"]
        print(f"  {m:12s} " + "  ".join(f"{gr} {f(p['slope'][gr])}" for gr in ("adds_content", "restraint", "total"))
              + f"   adds - restraint (prompts asked both) {f(p['mixed_diff'])}")


# --- selftest --------------------------------------------------------------------------------------------------------

def selftest() -> None:
    g = load_groups()
    add, res_ = g["groups"]["adds_content"][:4], g["groups"]["restraint"][:4]
    group = {**{q: "adds_content" for q in add}, **{q: "restraint" for q in res_}}
    dec = lambda q, y: {"id": q, "p": {"yes": y, "no": 1 - y, "na": 0.0}}
    rng = random.Random(2)

    # topic: prompts asked only adds content gain more (topic), mixed prompts gain the same on both groups
    asked = {i: add if i < 15 else res_ if i < 30 else add + res_ for i in range(60)}
    tau = {i: 0.10 if i < 15 else 0.0 if i < 30 else 0.05 for i in range(60)}
    lv = {(i, q): rng.uniform(0.3, 0.7) for i in range(60) for q in group}

    def rows(model: bool, effect: float):
        return [{"prompt_id": f"P/{i}", "sample": j, "state": "ok", "n_tokens": 200, "decisions": [
            dec(q, lv[i, q] + ((tau[i] + 0.1 * (1 - lv[i, q]) + (effect if group[q] == "adds_content" else 0))
                               if model else 0)) for q in asked[i]]} for i in range(60) for j in range(4)]
    for effect in (0.0, 0.05):
        t = topic(rows(False, 0), rows(True, effect), group)
        assert t["pooled"] > effect + 0.02, t                       # topic leaks into the pooled fit
        assert abs(t["within"]["adds"] - effect) < 1e-6 and abs(t["within"]["level"] + 0.1) < 1e-6, t
        assert t["within_raw"]["prompts"] == 30 and abs(t["within_raw"]["diff"] - effect) < 0.01   # chance headroom

    # length payoff: adds content rises 0.02 per doubling within prompt; restraint only differs between prompts
    L = {i: 100 * 2 ** (i % 5) for i in range(40)}
    n = lambda i, j: int(L[i] * 2 ** (0.5 * j))
    pay_rows = [{"prompt_id": f"P/{i}", "sample": j, "state": "ok", "reward": 0.5, "n_tokens": n(i, j),
                 "decisions": [dec(q, 0.2 + 0.02 * math.log2(n(i, j))) for q in add]
                 + [dec(q, 0.95 - 0.03 * (i % 5)) for q in res_]} for i in range(40) for j in range(4)]
    pay_rows.append({**pay_rows[0], "prompt_id": "P/single", "sample": 0})     # one answer: adds nothing
    qs = {"adds_content": set(add), "restraint": set(res_)}
    p = payoff(pay_rows, qs, draws=200, seed=5)
    assert abs(p["slope"]["adds_content"] - 0.02) < 1e-9 and abs(p["slope"]["restraint"]) < 1e-9
    assert abs(p["mixed"]["diff"] - 0.02) < 1e-9 and all(abs(c - 0.02) < 1e-9 for c in p["mixed"]["ci95"])
    assert p["mixed"]["prompts"] == 41 and p["prompts"]["adds_content"] == 40 and p["slope"]["total"] == 0
    assert payoff(pay_rows, qs, draws=200, seed=5) == p
    print("selftest ok: a topic effect shows in the pooled fit but not within prompt, a within-prompt group effect "
          "(0, +0.05) and the headroom slope are recovered; length slopes within prompt recover +0.02 per doubling "
          "and ignore differences between prompts; single answers add nothing; bootstrap reproducible with a seed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--folder", type=Path, default=FILES)
    ap.add_argument("--out", type=Path, default=DATA / "readout-within-prompt.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    res = readout(args.folder)
    show(res)
    args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
