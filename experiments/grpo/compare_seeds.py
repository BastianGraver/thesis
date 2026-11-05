"""Run 2a over three seeds (42 = run 2a, 43, 44): held-out judge gain at checkpoint 40 against base.

Per seed: the paired gain over the 40 held-out prompts and the gain at equal length (run 2a's answer-level
method, from cross_doc.py), each with a 95% t interval; then the mean and spread over seeds with a t interval
on 3 seeds, how far the seeds agree per prompt, and the training reward / length / dead share over rounds.
Pre-registration: decisions-log 2026-11-04 ("Seeds for run 2a"). Counts and means only, never answer text.

    python compare_seeds.py --selftest
    python compare_seeds.py --out data/grpo/heldout/seeds-20261105.json
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cross_doc import equal_length, load, prompt_means  # noqa: E402
from heldout_eval import paired  # noqa: E402

GRPO = paths.DATA / "grpo"
HELD = GRPO / "heldout"
BASE = "heldout-base-521b40b3.jsonl"
SEEDS = {42: ("heldout-run2a-ckpt40.jsonl", "grpo-run2a-lr1e5-20261017"),
         43: ("heldout-run2a-seed43-ckpt40.jsonl", "grpo-run2a-seed43-20261104"),
         44: ("heldout-run2a-seed44-ckpt40.jsonl", "grpo-run2a-seed44-20261104")}


def interval(mean: float, se: float, df: int) -> list[float]:
    t = stats.t.ppf(0.975, df)
    return [mean - t * se, mean + t * se]


def seed_row(base: list[dict], rows: list[dict]) -> dict:
    if {r["prompt_id"] for r in rows} != {r["prompt_id"] for r in base}:
        raise SystemExit("a seed's held-out file does not cover the base's prompts")
    p, e = paired(base, rows), equal_length(base, rows)
    p["ci95"] = interval(p["diff_mean"], p["diff_se"], p["prompts"] - 1)
    e["ci95"] = interval(e["gain"], e["se"], sum(r["reward"] is not None for r in base + rows) - p["prompts"] - 2)
    return {**p, "scored": sum(r["reward"] is not None for r in rows), "equal_length": e}


def across(values: list[float]) -> dict:
    m, sd = st.mean(values), st.stdev(values)
    return {"mean": m, "sd": sd, "ci95": interval(m, sd / len(values) ** 0.5, len(values) - 1),
            "min": min(values), "max": max(values)}


def agreement(base: list[dict], seeds: dict[int, list[dict]]) -> dict:
    b = prompt_means(base)
    ks = sorted(b)
    m = np.array([[prompt_means(rows)[k] - b[k] for k in ks] for rows in seeds.values()])
    c = np.corrcoef(m)
    names = list(seeds)
    return {"correlation": {f"{names[i]}-{names[j]}": float(c[i, j])
                            for i in range(len(names)) for j in range(i + 1, len(names))},
            "up_in_all": int((m > 0).all(0).sum()), "down_in_all": int((m < 0).all(0).sum()), "prompts": len(ks)}


def training(run: str) -> dict:
    rows = [r for r in load(GRPO / run / "train-log.jsonl") if "reward" in r]  # one of each 2 iterations
    third = len(rows) // 3
    part = lambda k, rs: st.mean(float(r.get(k, 0)) for r in rs)
    return {"rounds": len(rows), **{k.split("/")[-1]: [part(k, rows[:third]), part(k, rows[-third:])]
                                    for k in ("reward", "completions/mean_length", "d3/dead_share")}}


def selftest() -> None:
    row = lambda p, r, n=100: {"prompt_id": p, "sample": 0, "reward": r, "n_tokens": n, "state": "ok"}
    base = [row(p, 0.5 + 0.1 * i) for i, p in enumerate("abcd")]
    seeds = {1: [row(p, r["reward"] + d) for p, r, d in zip("abcd", base, (0.1, 0.2, 0.1, -0.1))],
             2: [row(p, r["reward"] + d) for p, r, d in zip("abcd", base, (0.2, 0.4, 0.2, -0.2))]}
    s = seed_row(base, seeds[1])
    assert abs(s["diff_mean"] - 0.075) < 1e-12 and (s["up"], s["down"]) == (3, 1)
    assert s["ci95"][0] < 0.075 < s["ci95"][1]
    a = agreement(base, seeds)
    assert abs(a["correlation"]["1-2"] - 1.0) < 1e-12 and a["up_in_all"] == 3 and a["down_in_all"] == 1
    x = across([0.04, 0.05, 0.06])
    assert abs(x["mean"] - 0.05) < 1e-12 and abs(x["ci95"][1] - (0.05 + stats.t.ppf(0.975, 2) * 0.01 / 3 ** 0.5)) < 1e-12
    try:
        seed_row(base, seeds[1][:3])
        raise AssertionError("missing prompt not caught")
    except SystemExit:
        pass
    print("selftest ok: paired gain and interval, per-prompt agreement, t interval over seeds, prompt-set check")


def show(res: dict) -> None:
    f = lambda v: f"[{v[0]:+.3f}, {v[1]:+.3f}]"
    print(f"base mean {res['base_mean']:.3f}, {res['base_len']:.0f} tokens")
    for seed, s in res["seeds"].items():
        e = s["equal_length"]
        print(f"seed {seed}: {s['scored']}/160 scored, mean {s['other_mean']:.3f}, gain {s['diff_mean']:+.3f} "
              f"{f(s['ci95'])}, {s['up']} up / {s['down']} down, {s['other_len']:.0f} tokens; "
              f"equal length {e['gain']:+.3f} {f(e['ci95'])}")
    for k in ("raw", "equal_length"):
        a = res["across_seeds"][k]
        print(f"across seeds, {k}: {a['mean']:+.3f} (SD {a['sd']:.3f}), 95% {f(a['ci95'])}")
    g = res["agreement"]
    print(f"per-prompt correlation {g['correlation']}; up in all {g['up_in_all']}, down in all {g['down_in_all']}")
    for seed, t in res["training"].items():
        print(f"training seed {seed}: first third -> last third of {t['rounds']} rounds: reward "
              f"{t['reward'][0]:.3f} -> {t['reward'][1]:.3f}, length {t['mean_length'][0]:.0f} -> "
              f"{t['mean_length'][1]:.0f}, dead share {t['dead_share'][0]:.2f} -> {t['dead_share'][1]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    base = load(HELD / BASE)
    rows = {seed: load(HELD / f) for seed, (f, _) in SEEDS.items()}
    per = {seed: seed_row(base, r) for seed, r in rows.items()}
    res = {"checkpoint": 40, "files": {"base": BASE, **{str(k): v[0] for k, v in SEEDS.items()}},
           "base_mean": per[42]["base_mean"], "base_len": per[42]["base_len"], "seeds": per,
           "across_seeds": {"raw": across([s["diff_mean"] for s in per.values()]),
                            "equal_length": across([s["equal_length"]["gain"] for s in per.values()])},
           "agreement": agreement(base, rows),
           "training": {seed: training(run) for seed, (_, run) in SEEDS.items()}}
    show(res)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
