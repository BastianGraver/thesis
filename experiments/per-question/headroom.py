"""Headroom check for the per-question breakdown (exploratory, decisions-log 2026-11-17): is GRPO's larger gain on
the adds-content questions than on restraint still there when both start from the same base score?

Per (prompt, question) pair on our 40: base level from two of base Mimir's four answers, the gain measured against
the other two (then swapped and averaged), so chance-low base answers do not create both room and gain. Weighted
regression gain ~ 1 + base level + [adds content] over the adds-content and restraint pairs, per seed, mean over seeds
with a t interval; plus gains by base-level band. The naive fit (level and reference from the same answers) is shown
next to it. Raw scores only, as prediction (a). Counts and means only, never answer text.

    python experiments/per-question/headroom.py --selftest
    python experiments/per-question/headroom.py        # -> data/per-question/readout-headroom.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from per_question import BASE, DATA, FILES, SEEDS, load, load_groups, summary

MODELS = ["GRPO-DFM264", "length-only", "GRPO-DA112", "SFT-DFM264", "DPO-DFM264"]
BANDS = [(0.0, 0.6), (0.6, 0.85), (0.85, 1.01)]
HALVES = ({0, 1}, {2, 3})


def scores(rows: list[dict], qids: set, samples: set | None = None) -> dict:
    """(prompt, question) -> (weighted mean s, summed weight) over the ok answers in `samples` (all if None)."""
    acc = {}
    for r in rows:
        if r["state"] != "ok" or (samples is not None and r["sample"] not in samples):
            continue
        for d in r.get("decisions") or []:
            p = d["p"]
            if d["id"] in qids and p["yes"] + p["no"] > 0:
                w = 1 - p["na"]
                a = acc.setdefault((r["prompt_id"], d["id"]), [0.0, 0.0])
                a[0] += w * p["yes"] / (p["yes"] + p["no"])
                a[1] += w
    return {k: (n / w, w) for k, (n, w) in acc.items() if w > 0}


def pairs(base: list[dict], model: list[dict], group: dict, split: bool = True) -> list[dict]:
    """Records per (prompt, question): base level, gain, weight (base's summed weight), group. Split: two records per
    pair, each with its level from one half of the base answers and its gain against the other half (half weight)."""
    qids = set(group)
    m = scores(model, qids)
    full = scores(base, qids)
    if not split:
        return [{"key": k, "level": full[k][0], "gain": m[k][0] - full[k][0], "w": full[k][1], "group": group[k[1]]}
                for k in full.keys() & m.keys()]
    h = [scores(base, qids, s) for s in HALVES]
    keys = h[0].keys() & h[1].keys() & m.keys()
    return [{"key": k, "level": lv[k][0], "gain": m[k][0] - ref[k][0], "w": full[k][1] / 2, "group": group[k[1]]}
            for k in keys for lv, ref in ((h[0], h[1]), (h[1], h[0]))]


def pairs_iv(base: list[dict], model: list[dict], group: dict) -> list[dict]:
    """Records for the instrumental-variable fit: per (prompt, question) and each of the 12 role assignments of base's
    four answers, level from one answer, instrument from a second, gain against the other two (1/12 weight)."""
    qids = set(group)
    m, full = scores(model, qids), scores(base, qids)
    one = [scores(base, qids, {j}) for j in range(4)]
    keys = set(m).intersection(*one)
    out = []
    for a in range(4):
        for b in range(4):
            if a == b:
                continue
            ref = scores(base, qids, set(range(4)) - {a, b})
            out += [{"key": k, "level": one[a][k][0], "instr": one[b][k][0], "gain": m[k][0] - ref[k][0],
                     "w": full[k][1] / 12, "group": group[k[1]]} for k in keys]
    return out


def fit_iv(ps: list[dict]) -> dict:
    """Two-stage least squares: level instrumented by a second base answer; just identified, so beta = (Z'WX)^-1 Z'Wy.
    First stage reported: the instrument's slope and its partial correlation with the level (weak if below 0.3)."""
    adds = np.array([p["group"] == "adds_content" for p in ps], dtype=float)
    lv, zi = np.array([p["level"] for p in ps]), np.array([p["instr"] for p in ps])
    y, w = np.array([p["gain"] for p in ps]), np.array([p["w"] for p in ps])
    X = np.column_stack([np.ones_like(lv), lv, adds])
    Z = np.column_stack([np.ones_like(lv), zi, adds])
    b = np.linalg.solve(Z.T @ (w[:, None] * X), Z.T @ (w * y))
    first = np.linalg.lstsq(Z * np.sqrt(w)[:, None], lv * np.sqrt(w), rcond=None)[0]
    res = lambda v: v - np.column_stack([np.ones_like(v), adds]) @ np.linalg.lstsq(
        np.column_stack([np.ones_like(v), adds]) * np.sqrt(w)[:, None], v * np.sqrt(w), rcond=None)[0]
    rl, rz = res(lv), res(zi)
    pc = float(np.sum(w * rl * rz) / np.sqrt(np.sum(w * rl ** 2) * np.sum(w * rz ** 2)))
    return {"intercept": float(b[0]), "level": float(b[1]), "adds": float(b[2]),
            "first_stage_slope": float(first[1]), "first_stage_partial_r": pc}


def fit(ps: list[dict]) -> dict:
    """Weighted least squares gain ~ 1 + level + adds; the adds coefficient is the group gap at equal base level."""
    X = np.array([[1.0, p["level"], p["group"] == "adds_content"] for p in ps], dtype=float)
    y = np.array([p["gain"] for p in ps])
    sw = np.sqrt(np.array([p["w"] for p in ps]))
    b = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return {"intercept": float(b[0]), "level": float(b[1]), "adds": float(b[2])}


def wmean(ps: list[dict]) -> float | None:
    w = sum(p["w"] for p in ps)
    return sum(p["w"] * p["gain"] for p in ps) / w if w else None


def one_seed(base: list[dict], model: list[dict], group: dict) -> dict:
    out = {}
    for name, split in (("split", True), ("naive", False)):
        ps = pairs(base, model, group, split)
        by = lambda g: [p for p in ps if p["group"] == g]
        out[name] = {"fit": fit(ps), "pairs": {g: len({p["key"] for p in by(g)}) for g in ("adds_content", "restraint")},
                     "mean_gain": {g: wmean(by(g)) for g in ("adds_content", "restraint")},
                     "base_level": {g: (sum(p["w"] * p["level"] for p in by(g)) / sum(p["w"] for p in by(g)))
                                    if by(g) else None for g in ("adds_content", "restraint")},
                     "bands": {f"{lo:.2f}-{min(hi, 1):.2f}": {g: {"pairs": len(b) / (2 if split else 1),
                                                                     "gain": wmean(b)} for g in
                                                             ("adds_content", "restraint")
                                                             for b in [[p for p in by(g) if lo <= p["level"] < hi]]}
                               for lo, hi in BANDS}}
    iv = pairs_iv(base, model, group)
    out["iv"] = {"fit": fit_iv(iv), "pairs": {g: len({p["key"] for p in iv if p["group"] == g})
                                              for g in ("adds_content", "restraint")}}
    return out


def readout(folder: Path = FILES) -> dict:
    g = load_groups()
    group = {q: k for k in ("adds_content", "restraint") for q in g["groups"][k]}
    base = load("scen", BASE, folder)
    if base is None:
        raise SystemExit(f"missing heldout-scen-{BASE}.jsonl")
    res = {"set": "scen", "models": {}}
    for model in MODELS:
        per = {k: one_seed(base, rows, group) for k, t in SEEDS[model].items()
               if (rows := load("scen", t, folder)) is not None}
        if not per:
            continue
        agg = {}
        for v in ("split", "naive"):
            agg[v] = {"adds": summary([s[v]["fit"]["adds"] for s in per.values()]),
                      "level": summary([s[v]["fit"]["level"] for s in per.values()]),
                      "raw_gap": summary([s[v]["mean_gain"]["adds_content"] - s[v]["mean_gain"]["restraint"]
                                          for s in per.values()])}
            agg[v]["bands"] = {b: {gr: summary([s[v]["bands"][b][gr]["gain"] for s in per.values()
                                                if s[v]["bands"][b][gr]["gain"] is not None])
                                   | {"pairs": next(iter(per.values()))[v]["bands"][b][gr]["pairs"]}
                                   for gr in ("adds_content", "restraint")} for b in next(iter(per.values()))[v]["bands"]}
        agg["iv"] = {k: summary([s["iv"]["fit"][k] for s in per.values()])
                     for k in ("adds", "level", "first_stage_slope", "first_stage_partial_r")}
        res["models"][model] = {"per_seed": per, **agg}
    return res


def show(res: dict) -> None:
    f = lambda x: "n/a" if not x.get("n") else f"{x['mean']:+.3f}" + (
        f" [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]" if x["n"] > 1 else " (1 seed)")
    first = next(iter(res["models"].values()))["per_seed"]
    s0 = next(iter(first.values()))["split"]
    print(f"== our 40: pairs adds content {s0['pairs']['adds_content']}, restraint {s0['pairs']['restraint']}; "
          f"weighted base level {s0['base_level']['adds_content']:.3f} / {s0['base_level']['restraint']:.3f}")
    print("== adds-content minus restraint, raw: group means / at equal base level (split; naive)")
    for m, v in res["models"].items():
        print(f"  {m:12s} means {f(v['split']['raw_gap'])}   equal base {f(v['split']['adds'])}   "
              f"(naive {f(v['naive']['adds'])}; slope on base level {f(v['split']['level'])})")
    iv0 = next(iter(first.values()))["iv"]["pairs"]
    print(f"== instrumental-variable fit (pairs with all four base answers: adds content {iv0['adds_content']}, "
          f"restraint {iv0['restraint']}): adds-content minus restraint at equal base level")
    for m, v in res["models"].items():
        print(f"  {m:12s} {f(v['iv']['adds'])}   slope on base level {f(v['iv']['level'])}   first stage: slope "
              f"{v['iv']['first_stage_slope']['mean']:.3f}, partial r {v['iv']['first_stage_partial_r']['mean']:.3f}")
    print("== gain by base-level band (split), adds content / restraint, pairs in brackets")
    for m, v in res["models"].items():
        print(f"  {m:12s} " + "   ".join(
            f"{b}: {f(x['adds_content'])} ({x['adds_content']['pairs']}) / {f(x['restraint'])} ({x['restraint']['pairs']})"
            for b, x in v["split"]["bands"].items()))


def selftest() -> None:
    g = load_groups()
    add, res_ = g["groups"]["adds_content"][:4], g["groups"]["restraint"][:4]
    group = {**{q: "adds_content" for q in add}, **{q: "restraint" for q in res_}}
    dec = lambda q, y: {"id": q, "p": {"yes": y, "no": 1 - y, "na": 0.0}}
    # base levels: adds content low (0.3-0.6), restraint high (0.7-0.95); model closes a share of the room
    off = {q: 0.01 * (n % 3) for n, q in enumerate(group)}
    lv = lambda q, i: (0.3 + 0.04 * i if group[q] == "adds_content" else 0.7 + 0.03 * i) + off[q]

    def rows(model: bool, k: float, extra: float):
        return [{"prompt_id": f"P/{i}", "sample": j, "state": "ok", "decisions": [
            dec(q, lv(q, i) + (k * (1 - lv(q, i)) + (extra if group[q] == "adds_content" else 0) if model else 0))
            for q in group]} for i in range(8) for j in range(4)]
    base = rows(False, 0, 0)
    b = rows(False, 0, 0)
    b[0] = {**b[0], "state": "truncated", "decisions": []}
    assert len(pairs(b, base, group, split=False)) == len(pairs(base, base, group, split=False)) == 64
    assert len(pairs(b, base, group)) == 128
    only_room = one_seed(base, rows(True, 0.2, 0.0), group)["split"]
    assert only_room["mean_gain"]["adds_content"] > only_room["mean_gain"]["restraint"] + 0.04   # raw gap from room
    assert abs(only_room["fit"]["adds"]) < 1e-9 and abs(only_room["fit"]["level"] + 0.2) < 1e-9
    real = one_seed(base, rows(True, 0.2, 0.05), group)
    assert abs(real["split"]["fit"]["adds"] - 0.05) < 1e-9 and abs(real["naive"]["fit"]["adds"] - 0.05) < 1e-9
    assert real["split"]["pairs"] == {"adds_content": 32, "restraint": 32}
    # chance-low base answers (P/0, samples 2 and 3), model unchanged: naive pairs the low level with a gain; the split
    # records never take level and reference from the same answers (low level -> no gain, low reference -> high level)
    noisy = [{**r, "decisions": [dec(d["id"], d["p"]["yes"] - (0.1 if r["sample"] in (2, 3) and r["prompt_id"] == "P/0"
                                                             else 0)) for d in r["decisions"]]} for r in base]
    q = add[0]
    n = [p for p in pairs(noisy, base, group, split=False) if p["key"] == ("P/0", q)]
    s = sorted((p for p in pairs(noisy, base, group) if p["key"] == ("P/0", q)), key=lambda p: p["level"])
    assert abs(n[0]["gain"] - 0.05) < 1e-9 and abs(n[0]["level"] - (lv(q, 0) - 0.05)) < 1e-9
    assert abs(s[0]["level"] - (lv(q, 0) - 0.1)) < 1e-9 and abs(s[0]["gain"]) < 1e-9
    assert abs(s[1]["level"] - lv(q, 0)) < 1e-9 and abs(s[1]["gain"] - 0.1) < 1e-9
    assert abs(real["iv"]["fit"]["adds"] - 0.05) < 1e-6
    assert abs(one_seed(base, rows(True, 0.2, 0.0), group)["iv"]["fit"]["adds"]) < 1e-6
    # noisy answers, true group effect known: naive too low, split too high, instrumental variable close to the truth
    import random
    rng = random.Random(1)
    for effect in (0.0, 0.05):
        t = {(i, q): rng.uniform(0.2, 0.6) if group[q] == "adds_content" else rng.uniform(0.4, 0.75)
             for i in range(300) for q in group}
        noisy_rows = lambda f: [{"prompt_id": f"P/{i}", "sample": j, "state": "ok", "decisions": [
            dec(q, min(0.999, max(0.001, f(t[i, q], q) + rng.gauss(0, 0.12)))) for q in group]}
            for i in range(300) for j in range(4)]
        b_ = noisy_rows(lambda v, q: v)
        m_ = noisy_rows(lambda v, q: v + 0.2 * (1 - v) + (effect if group[q] == "adds_content" else 0))
        r = one_seed(b_, m_, group)
        nv, sp, iv = r["naive"]["fit"]["adds"], r["split"]["fit"]["adds"], r["iv"]["fit"]
        assert nv < effect - 0.01 < effect + 0.01 < sp, (effect, nv, sp)
        assert abs(iv["adds"] - effect) < 0.01 and abs(iv["level"] + 0.2) < 0.03 and iv["first_stage_partial_r"] > 0.3, iv
    print("selftest ok: room-only gains give a raw group gap but 0 at equal base level (slope recovers the share); a "
          "built-in +0.05 group effect is recovered by all three fits; truncated answers are skipped; a chance-low base "
          "answer gives room and gain together only in the naive fit, never in the split records; with noisy answers "
          "and a known effect (0 and +0.05) naive is too low, split too high, the instrumental-variable fit recovers it")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--folder", type=Path, default=FILES)
    ap.add_argument("--out", type=Path, default=DATA / "readout-headroom.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    res = readout(args.folder)
    show(res)
    args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
