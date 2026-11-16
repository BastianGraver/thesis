"""Training reward per round, read against prompt difficulty, and the held-out score per checkpoint (for Jacob).

Per run and generation round (8 prompts x 5 answers, used for 2 updates): the raw reward; the reward minus base
Mimir's mean score on the same prompt ("relative to base", where base levels exist); the share of groups with no
signal (spread < d3_trl.DEAD_SPAN); the mean answer length. Means over seeds with min / max and a 5-round moving
average. Per run also: the correlation of a round's raw reward with its prompts' base level, and relative to base the
first / last 10 rounds and the trend over the run (least squares, SE). Held-out: mean judge score per checkpoint.
Base levels: run 2a, the 13 Oct corpus run ("dfm"); GRPO-264, b200-base264-ref-20261116.sh ("dfm-scen").
Method first used by hand for the ODIN run (decisions-log 2026-10-28); --check-odin reproduces those numbers.
Plan: decisions-log 2026-11-16. Counts and means only.

    python experiments/grpo/reward_curve.py --selftest
    python experiments/grpo/reward_curve.py --check-odin
    python experiments/grpo/reward_curve.py            # writes data/grpo/reward-curve.json
"""

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from lib import paths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reward"))
from d3_trl import DEAD_SPAN  # noqa: E402

G = paths.DATA / "grpo"
HELD = G / "heldout"
SCORES = paths.DATA / "scores"
G_SIZE = 5
RUNS = {
    "GRPO-264": {"folders": [f"grpo-dfm264-s{s}" for s in (42, 43, 44, 45, 46)],
                 "base": [HELD / f"heldout-train264base-s{i}.jsonl" for i in range(3)]},
    "run 2a": {"folders": ["grpo-run2a-lr1e5-20261017", "grpo-run2a-seed43-20261104", "grpo-run2a-seed44-20261104"],
               "base": [SCORES / "jev-pplx-v1.1-corpus-20261013.jsonl"]},
}
ODIN = {"folders": ["grpo-a3-odin-20261027"], "base": [SCORES / "jev-pplx-v1.1-odin-corpus-20261027.jsonl"]}
# held-out tags per checkpoint and seed: the 2026-11-16 retraining's own checkpoints (not weight-identical to the
# original runs, so not mixed with them); the original checkpoint 40 kept as a separate reference
HELDOUT = {"GRPO-264": {0: {s: "base-521b40b3" for s in (42, 43, 44)},
                        **{c: {s: f"grpo264r-s{s}-ckpt{c}" for s in (42, 43, 44)} for c in (20, 40, 60)}},
           "GRPO-264 original": {40: {42: "grpo264-ckpt40", 43: "grpo264-s43-ckpt40", 44: "grpo264-s44-ckpt40"}}}
SETS = {"scen": "our 40 held-out", "dfmtest": "DFM test split"}


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def base_levels(files: list[Path]) -> dict | None:
    """Mean base score per prompt (turn 0): heldout_eval rows ("reward") or jev_judge rows ("reward_expected")."""
    if not all(f.exists() for f in files):
        return None
    got = defaultdict(list)
    for f in files:
        for r in rows(f):
            v = r.get("reward", r.get("reward_expected"))
            if v is not None and r.get("turn_index", 0) == 0:
                got[r["prompt_id"]].append(v)
    return {p: st.mean(v) for p, v in got.items()}


def per_round(rollouts: list[dict], base: dict | None) -> list[dict]:
    """One entry per generation round ("call"): raw, relative to base, base level, dead share, live reward, length."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rollouts:
        by[r["call"]][r["prompt_id"]].append(r)
    out = []
    for c in sorted(by):
        scored = [(p, x["reward"]) for p, g in by[c].items() for x in g if x["reward"] is not None]
        groups = [(p, [x["reward"] for x in g if x["reward"] is not None]) for p, g in by[c].items()]
        groups = [(p, g) for p, g in groups if len(g) >= 2]
        dead = [max(g) - min(g) < DEAD_SPAN for _, g in groups]
        live = [v for (_, g), d in zip(groups, dead) if not d for v in g]
        e = {"round": c + 1, "raw": st.mean(v for _, v in scored), "dead_share": sum(dead) / len(dead) if dead else None,
             "live": st.mean(live) if live else None,
             "length": st.mean(x["n_tokens"] for g in by[c].values() for x in g)}
        if base is not None:
            have = [(v, base[p]) for p, v in scored if p in base]
            e["base_level"] = st.mean(b for _, b in have) if have else None
            e["adj"] = st.mean(v - b for v, b in have) if have else None
            e["base_missing"] = len(scored) - len(have)
            live_adj = [v - base[p] for (p, g), d in zip(groups, dead) if not d and p in base for v in g]
            e["adj_live"] = st.mean(live_adj) if live_adj else None
        out.append(e)
    return out


def trend(y: list[float]) -> dict:
    """Least-squares change over the whole run (slope x (n-1)) with its SE."""
    n, x = len(y), np.arange(len(y), dtype=float)
    a = np.vstack([x, np.ones(n)]).T
    coef = np.linalg.lstsq(a, np.array(y), rcond=None)[0]
    res = np.array(y) - a @ coef
    se = float(np.sqrt(res @ res / (n - 2) / ((x - x.mean()) @ (x - x.mean()))))
    return {"over_run": float(coef[0]) * (n - 1), "se": se * (n - 1)}


def summary(r: list[dict]) -> dict:
    s = {"raw_first10": st.mean(e["raw"] for e in r[:10]), "raw_last10": st.mean(e["raw"] for e in r[-10:])}
    if r and r[0].get("adj") is not None:
        s["corr_raw_base_level"] = float(np.corrcoef([e["raw"] for e in r], [e["base_level"] for e in r])[0, 1])
        s["adj_first10"] = st.mean(e["adj"] for e in r[:10])
        s["adj_last10"] = st.mean(e["adj"] for e in r[-10:])
        s["adj_trend"] = trend([e["adj"] for e in r])
        s["base_missing"] = sum(e["base_missing"] for e in r)
        lv = [e["adj_live"] for e in r if e["adj_live"] is not None]
        if len(lv) == len(r):
            s["adj_live_first10"], s["adj_live_last10"] = st.mean(lv[:10]), st.mean(lv[-10:])
            s["adj_live_trend"] = trend(lv)
    s["live_first10"] = st.mean(e["live"] for e in r[:10] if e["live"] is not None)
    s["live_last10"] = st.mean(e["live"] for e in r[-10:] if e["live"] is not None)
    return s


def moving(y: list, k: int = 5) -> list:
    """Trailing mean over up to k rounds (fewer at the start)."""
    return [st.mean(y[max(0, i - k + 1):i + 1]) for i in range(len(y))]


def over_seeds(per_seed: dict) -> dict:
    """Mean / min / max per round over seeds, and the 5-round moving average of the mean."""
    n = min(len(v) for v in per_seed.values())
    out = {"round": list(range(1, n + 1)), "seeds": sorted(per_seed)}
    for key in ("raw", "adj", "dead_share", "length", "live", "adj_live"):
        cols = [[per_seed[s][i].get(key) for s in per_seed] for i in range(n)]
        if any(v is None for c in cols for v in c):
            continue
        out[key] = {"mean": [st.mean(c) for c in cols], "min": [min(c) for c in cols], "max": [max(c) for c in cols]}
        out[key]["moving5"] = moving(out[key]["mean"])
    return out


def group_points(rollouts: list[dict], base: dict | None, seed: str) -> list[dict]:
    """One point per group (round x prompt) for the scatter: base level, spread of the scored answers, mean, dead."""
    by = defaultdict(list)
    for r in rollouts:
        if r["reward"] is not None:
            by[(r["call"], r["prompt_id"])].append(r["reward"])
    return [{"seed": seed, "round": c + 1, "prompt_id": p, "base_level": None if base is None else base.get(p),
             "spread": max(v) - min(v), "mean": st.mean(v), "dead": max(v) - min(v) < DEAD_SPAN}
            for (c, p), v in sorted(by.items()) if len(v) >= 2]


def run_curve(spec: dict) -> dict:
    base = base_levels(spec["base"])
    per_seed, summ, points = {}, {}, []
    for f in spec["folders"]:
        roll = rows(G / f / "rollouts.jsonl")
        r = per_round(roll, base)
        per_seed[f], summ[f] = r, summary(r)
        points += group_points(roll, base, f)
    return {"base_levels": None if base is None else len(base), "per_seed_summary": summ, "curve": over_seeds(per_seed),
            "groups": points}


def heldout(run: str) -> dict:
    out = {}
    for s, label in SETS.items():
        out[s] = {}
        for ckpt, tags in HELDOUT[run].items():
            got = {}
            for seed, t in tags.items():
                f = HELD / f"heldout-{s}-{t}.jsonl"
                if f.exists():
                    got[seed] = st.mean(r["reward"] for r in rows(f) if r["reward"] is not None)
            out[s][ckpt] = {"per_seed": got, "mean": st.mean(got.values()) if got else None,
                            "missing": sorted(set(tags) - set(got))}
    return out


def show(name: str, res: dict) -> None:
    print(f"\n== {name}: {len(res['per_seed_summary'])} seeds, base levels for "
          f"{res['base_levels'] if res['base_levels'] is not None else 'no'} prompts")
    for f, s in res["per_seed_summary"].items():
        line = f"  {f:28s} raw {s['raw_first10']:.3f} -> {s['raw_last10']:.3f}"
        if "adj_trend" in s:
            line += (f" | corr with base level {s['corr_raw_base_level']:.2f} | relative to base {s['adj_first10']:+.3f}"
                     f" -> {s['adj_last10']:+.3f}, trend {s['adj_trend']['over_run']:+.3f} (SE {s['adj_trend']['se']:.3f})")
        print(line)
        line = f"  {'':28s} groups with signal only: raw {s['live_first10']:.3f} -> {s['live_last10']:.3f}"
        if "adj_live_trend" in s:
            line += (f" | relative to base {s['adj_live_first10']:+.3f} -> {s['adj_live_last10']:+.3f}, trend "
                     f"{s['adj_live_trend']['over_run']:+.3f} (SE {s['adj_live_trend']['se']:.3f})")
        print(line)


def selftest() -> None:
    # two rounds of two prompts: p1 dead in round 1 (spread 0), p2 alive; base levels 0.5 / 0.7
    roll = [{"call": 0, "prompt_id": "p1", "reward": 0.9, "n_tokens": 10}, {"call": 0, "prompt_id": "p1", "reward": 0.9, "n_tokens": 20},
            {"call": 0, "prompt_id": "p2", "reward": 0.6, "n_tokens": 30}, {"call": 0, "prompt_id": "p2", "reward": 0.8, "n_tokens": 40},
            {"call": 1, "prompt_id": "p1", "reward": 0.7, "n_tokens": 10}, {"call": 1, "prompt_id": "p1", "reward": None, "n_tokens": 50}]
    r = per_round(roll, {"p1": 0.5, "p2": 0.7})
    assert r[0]["dead_share"] == 0.5 and abs(r[0]["live"] - 0.7) < 1e-12 and r[0]["length"] == 25
    assert abs(r[0]["adj"] - st.mean([0.4, 0.4, -0.1, 0.1])) < 1e-12
    assert abs(r[0]["adj_live"] - st.mean([-0.1, 0.1])) < 1e-12           # p1's dead group dropped
    assert r[1]["dead_share"] is None and abs(r[1]["adj"] - 0.2) < 1e-12   # a group with < 2 scored answers is left out
    assert r[1]["adj_live"] is None
    g = group_points(roll, {"p1": 0.5, "p2": 0.7}, "s")
    assert [(x["prompt_id"], x["dead"], round(x["spread"], 6)) for x in g] == [("p1", True, 0.0), ("p2", False, 0.2)]
    assert moving([1, 2, 3, 4, 5, 6], 5) == [1, 1.5, 2, 2.5, 3, 4]
    t = trend([0.0, 0.1, 0.2, 0.3])
    assert abs(t["over_run"] - 0.3) < 1e-12 and t["se"] < 1e-9
    print("selftest ok: dead and live groups, groups under 2 scored answers left out, relative to base, moving average, trend")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-odin", action="store_true", help="reproduce the hand-computed ODIN numbers of 2026-10-28")
    ap.add_argument("--out", type=Path, default=G / "reward-curve.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.check_odin:
        res = run_curve(ODIN)
        show("ODIN run (logged 2026-10-28: corr 0.84, +0.02 -> +0.07, trend +0.075, SE 0.020)", res)
        return
    res = {"dead_span": DEAD_SPAN, "group_size": G_SIZE}
    for name, spec in RUNS.items():
        res[name] = run_curve(spec)
        show(name, res[name])
    res["heldout"] = {k: heldout(k) for k in HELDOUT}
    print("\n== held-out judge score per checkpoint, GRPO-264 (0 = base)")
    for s, label in SETS.items():
        h = res["heldout"]["GRPO-264"][s]
        print(f"  {label}: " + "  ".join(f"{c}: {v['mean']:.3f} ({len(v['per_seed'])} seeds)" if v["mean"] is not None
                                          else f"{c}: missing" for c, v in h.items()))
    args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
