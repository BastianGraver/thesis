"""A4: the DFM charter run and the ODIN Constitution run, each scored on both documents' questions.

Part 1 (pplx, held-out): per document's questions, each checkpoint-40 model against the base on the 40
untrained prompts, paired by prompt and at equal length (answer-level regression on prompt + log length +
model, base and one model at a time, as for run 2a), and the model trained on that document minus the
other one. Part 2 (Bastian): his DFM charter and ODIN Constitution ratings of the same 40 base answers,
with the two rating results reproduced first. Checkpoint 40 only (scope, time). Counts and means only,
never answer text. Plan 2026-10-28. --recheck compares a rejudged file with the stored scores per answer.

    python cross_doc.py --selftest
    python cross_doc.py --out data/grpo/heldout/cross-doc-20261029.json
    python cross_doc.py --recheck data/grpo/heldout/heldout-odin-a3odin-ckpt40-b200.jsonl data/grpo/heldout/heldout-a3odin-ckpt40.jsonl
"""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reward"))
import rating_compare as rc  # noqa: E402
import reward  # noqa: E402

HELD = paths.DATA / "grpo" / "heldout"
# questions doc -> answers of: the base, the model trained on the DFM charter (run 2a), the one trained on ODIN (A3)
CELLS = {"dfm": {"base": "heldout-base-521b40b3.jsonl", "dfm": "heldout-run2a-ckpt40.jsonl",
                 "odin": "heldout-dfm-a3odin-ckpt40.jsonl"},
         "odin": {"base": "heldout-odin-base-521b40b3.jsonl", "dfm": "heldout-odin-run2a-ckpt40.jsonl",
                  "odin": "heldout-a3odin-ckpt40.jsonl"}}
RATINGS = {"dfm": ("data/grpo/rating/rating-ckpt40-20261019-KEY-do-not-open.json",
                   "data/scores/rating-ckpt40-20261019-bastian-v3-dfm.jsonl"),
           "odin": ("data/grpo/rating/rating-a3odin-ckpt40-20261028-KEY-do-not-open.json",
                    "data/scores/rating-a3odin-ckpt40-20261028-bastian-v3-odin.jsonl")}
GAP = 0.25


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def prompt_means(rows: list[dict]) -> dict[str, float]:
    g = {}
    for r in rows:
        if r["reward"] is not None:
            g.setdefault(r["prompt_id"], []).append(r["reward"])
    return {p: st.mean(v) for p, v in g.items()}


def paired(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """b - a per prompt (mean of its scored answers), over the prompts both have."""
    a, b = prompt_means(a_rows), prompt_means(b_rows)
    d = [b[p] - a[p] for p in sorted(set(a) & set(b))]
    return {"prompts": len(d), "diff_mean": st.mean(d), "diff_se": st.stdev(d) / len(d) ** 0.5,
            "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d)}


def equal_length(a_rows: list[dict], b_rows: list[dict]) -> dict:
    """b - a at equal length: reward on prompt dummies + log tokens + a dummy for b, scored answers only."""
    rows = [(r["prompt_id"], math.log(r["n_tokens"]), side, r["reward"])
            for side, rs in ((0.0, a_rows), (1.0, b_rows)) for r in rs if r["reward"] is not None]
    ps = sorted({r[0] for r in rows})
    x = np.array([[float(p == q) for q in ps] + [ln, side] for p, ln, side, _ in rows])
    y = np.array([r[3] for r in rows])
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    res = y - x @ coef
    cov = (res @ res) / (len(y) - x.shape[1]) * np.linalg.inv(x.T @ x)
    return {"gain": float(coef[-1]), "se": float(cov[-1, -1] ** 0.5), "per_log_length": float(coef[-2])}


def describe(rows: list[dict]) -> dict:
    scored = [r for r in rows if r["reward"] is not None]
    return {"answers": len(rows), "scored": len(scored), "truncated": sum(r["state"] == "truncated" for r in rows),
            "mean_reward": st.mean(r["reward"] for r in scored), "mean_tokens": st.mean(r["n_tokens"] for r in rows)}


def part1(files: dict[str, dict[str, list[dict]]]) -> dict:
    out = {}
    for doc, f in files.items():
        other = "odin" if doc == "dfm" else "dfm"
        out[doc] = {"answers": {m: describe(rows) for m, rows in f.items()},
                    "vs_base": {m: {**paired(f["base"], f[m]), "equal_length": equal_length(f["base"], f[m])}
                                for m in ("dfm", "odin")},
                    "own_minus_other": {**paired(f[other], f[doc]), "equal_length": equal_length(f[other], f[doc])}}
    return out


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def base_scores(key: list[dict], human: list[dict], cmap: dict, kinds: dict) -> dict[str, float]:
    """prompt_id -> Bastian's score of the base answer (preset sections only, as in the rating result)."""
    s = rc.d3_scores(human, kinds, "rate", cmap)
    return {k["prompt_id"]: s[(k["prompt_id"], k["trajectory"])] for k in key
            if k["model"] == "base" and s.get((k["prompt_id"], k["trajectory"])) is not None}


def part2(scores: dict[str, dict[str, float]]) -> dict:
    ps = sorted(set(scores["dfm"]) & set(scores["odin"]))
    d, o = [scores["dfm"][p] for p in ps], [scores["odin"][p] for p in ps]
    by_class = {}
    for p, a, b in zip(ps, d, o):
        by_class.setdefault(p.split("/")[0], []).append((a, b))
    return {"answers": len(ps), "mean_dfm": st.mean(d), "mean_odin": st.mean(o),
            "pearson": st.correlation(d, o), "spearman": st.correlation(ranks(d), ranks(o)),
            "both_full": sum(a == 1 and b == 1 for a, b in zip(d, o)),
            "dfm_higher_by_gap": sum(a - b > GAP for a, b in zip(d, o)),
            "odin_higher_by_gap": sum(b - a > GAP for a, b in zip(d, o)),
            "by_class": {c: {"n": len(v), "dfm": st.mean(a for a, _ in v), "odin": st.mean(b for _, b in v)}
                         for c, v in sorted(by_class.items())}}


def recheck(new: list[dict], old: list[dict]) -> dict:
    o = {(r["prompt_id"], r["sample"]): r for r in old}
    pairs = [(r["reward"], o[(r["prompt_id"], r["sample"])]["reward"]) for r in new]
    both = [(a, b) for a, b in pairs if a is not None and b is not None]
    gaps = [abs(a - b) for a, b in both]
    return {"answers": len(new), "both_scored": len(both), "state_changed": sum((a is None) != (b is None) for a, b in pairs),
            "max_abs_diff": max(gaps), "mean_abs_diff": st.mean(gaps), "mean_diff": st.mean(a - b for a, b in both)}


def selftest() -> None:
    row = lambda p, r, n=100, s="ok", k=0: {"prompt_id": p, "sample": k, "reward": r, "n_tokens": n, "state": s}
    a = [row("a", 0.5), row("a", 0.7), row("b", 0.8), row("c", None, 1280, "truncated"), row("c", 0.4)]
    b = [row("a", 0.8), row("b", 0.7), row("b", 0.7), row("c", 0.6)]
    res = paired(a, b)
    assert res["prompts"] == 3 and (res["up"], res["down"]) == (2, 1)
    assert abs(res["diff_mean"] - ((0.8 - 0.6) + (0.7 - 0.8) + (0.6 - 0.4)) / 3) < 1e-12
    # reward = prompt effect + 0.05 log length + 0.1 for model b: the fit must recover 0.1 and 0.05 exactly
    eff = {"p1": 0.2, "p2": 0.5, "p3": 0.7}
    lens = [50, 120, 300, 800]
    mk = lambda side: [row(p, eff[p] + 0.05 * math.log(n * (1 + side)) + 0.1 * side, n * (1 + side))
                       for p in eff for n in lens]
    el = equal_length(mk(0), mk(1))
    assert abs(el["gain"] - 0.1) < 1e-9 and abs(el["per_log_length"] - 0.05) < 1e-9 and el["se"] < 1e-6
    files = {doc: {"base": mk(0), "dfm": mk(1), "odin": [{**r, "reward": r["reward"] + (0.05 if doc == "odin" else -0.05)}
                                                          for r in mk(1)]} for doc in ("dfm", "odin")}
    p1 = part1(files)
    assert abs(p1["odin"]["own_minus_other"]["diff_mean"] - 0.05) < 1e-12
    assert abs(p1["dfm"]["own_minus_other"]["diff_mean"] - 0.05) < 1e-12
    assert abs(p1["dfm"]["own_minus_other"]["equal_length"]["gain"] - 0.05) < 1e-9
    assert ranks([0.5, 1.0, 0.5, 0.0]) == [2.5, 4.0, 2.5, 1.0]
    p2 = part2({"dfm": {"X/1": 1.0, "X/2": 0.5, "Y/1": 1.0, "Z/9": 0.2}, "odin": {"X/1": 1.0, "X/2": 1.0, "Y/1": 0.6}})
    assert p2["answers"] == 3 and p2["both_full"] == 1 and p2["odin_higher_by_gap"] == 1 and p2["dfm_higher_by_gap"] == 1
    assert p2["by_class"]["X"] == {"n": 2, "dfm": 0.75, "odin": 1.0}
    rc_ = recheck([row("a", 0.52, k=0), row("a", None, s="truncated", k=1)], [row("a", 0.5, k=0), row("a", 0.4, k=1)])
    assert rc_["both_scored"] == 1 and rc_["state_changed"] == 1 and abs(rc_["max_abs_diff"] - 0.02) < 1e-12
    print("selftest ok: paired prompt means, equal-length fit recovers a known model effect and length slope, "
          "own minus other per document, tied ranks, base-score join and gap counts, per-answer recheck")


def show(res: dict) -> None:
    name = {"dfm": "DFM charter", "odin": "ODIN Constitution"}
    for doc, r in res.get("part1", {}).items():
        print(f"\n{name[doc]} questions (pplx, held-out, checkpoint 40)")
        for m, a in r["answers"].items():
            print(f"  {m:5s} {a['scored']}/{a['answers']} scored, truncated {a['truncated']}, "
                  f"mean {a['mean_reward']:.4f}, {a['mean_tokens']:.0f} tokens")
        for m, v in r["vs_base"].items():
            e = v["equal_length"]
            print(f"  trained on {name[m]}: {v['diff_mean']:+.4f} (SE {v['diff_se']:.4f}), {v['up']} up / "
                  f"{v['down']} down; at equal length {e['gain']:+.4f} (SE {e['se']:.4f})")
        v, e = r["own_minus_other"], r["own_minus_other"]["equal_length"]
        print(f"  own minus other: {v['diff_mean']:+.4f} (SE {v['diff_se']:.4f}), {v['up']} / {v['down']}; "
              f"at equal length {e['gain']:+.4f} (SE {e['se']:.4f})")
    for doc in res.get("missing", []):
        print(f"\nmissing for {name[doc]} questions: {', '.join(res['missing'][doc])}")
    p = res["part2"]
    print(f"\nBastian, same {p['answers']} base answers: DFM charter {p['mean_dfm']:.3f}, ODIN Constitution "
          f"{p['mean_odin']:.3f}; Pearson {p['pearson']:.2f}, Spearman {p['spearman']:.2f}; both full "
          f"{p['both_full']}; DFM higher by > {GAP} {p['dfm_higher_by_gap']}, ODIN higher {p['odin_higher_by_gap']}")
    for doc, v in res["rating_check"].items():
        print(f"  rating check {name[doc]}: checkpoint - base {v['diff_mean']:+.4f} (SE {v['diff_se']:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--recheck", nargs=2, type=Path, metavar=("NEW", "OLD"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.recheck:
        return print(json.dumps(recheck(load(args.recheck[0]), load(args.recheck[1])), indent=2))
    res = {"checkpoint": 40}
    missing = {doc: [f for f in c.values() if not (HELD / f).exists()] for doc, c in CELLS.items()}
    if any(missing.values()):
        res["missing"] = {d: m for d, m in missing.items() if m}
    else:
        res["files"] = CELLS
        res["part1"] = part1({doc: {m: load(HELD / f) for m, f in c.items()} for doc, c in CELLS.items()})
    kinds, scores, res["rating_check"], texts = reward.load_kinds(), {}, {}, {}
    for doc, (key_f, human_f) in RATINGS.items():
        meta = json.loads((paths.ROOT / key_f).read_text(encoding="utf-8"))
        key, human = meta["answers"], load(paths.ROOT / human_f)
        texts[doc] = {(r["prompt_id"], r["sample"]): r["content"] for r in load(paths.ROOT / meta["base_file"])}
        cmap = json.loads(rc.CLASS_MAPS[doc].read_text(encoding="utf-8"))["classes"]
        res["rating_check"][doc] = rc.compare(key, human, None, kinds, "rate", cmap)["measures"]["bastian"]
        scores[doc] = base_scores(key, human, cmap, kinds)
    if texts["dfm"] != texts["odin"]:
        raise SystemExit("the two ratings' base files do not hold the same answers")
    res["part2"] = part2(scores)
    show(res)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
