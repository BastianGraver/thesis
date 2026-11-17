"""Spearman on the 40 between Bastian's score and each judge's soft score (reward_expected), the same way for every
judge, so the DFM charter classifier (one probability, no question verdicts) is compared like for like.

bakeoff_report.py's spearman_40 scores each judge's most probable verdicts with reward.py, which a single-score
classifier cannot have; this computes the soft-score version for all judges instead. Ratings, the 40 keys and
reward.py's scoring of Bastian's verdicts are bakeoff_report.py's own. Plan: decisions-log 2026-11-16.

    python experiments/classifier/clf_bakeoff_soft.py --soft pplx=data/scores/jev-pplx-v1.1-20261013.jsonl ...
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3-judge"))
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402
from agreement_v3 import spearman  # noqa: E402
from bakeoff_report import ARM, HUMAN, VALIDATION  # noqa: E402
from lib.score import load_scores  # noqa: E402


def soft_pairs(path: Path, human: dict, kinds: dict, keys: list) -> dict:
    """key -> (Bastian's score, judge's soft score) on the 40."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    soft = {(r["rec_arm"], r["prompt_id"], r["turn_index"], r["trajectory"]): r["reward_expected"]
            for r in rows if r["state"] == "ok" and r.get("reward_expected") is not None}
    pairs = {k: (reward.score(human[k]["verdicts"], human[k]["checks"], kinds), soft[k]) for k in keys
             if k in soft and k in human}
    return {k: v for k, v in pairs.items() if v[0] is not None}


def soft_spearman(path: Path, human: dict, kinds: dict, keys: list) -> dict:
    pairs = list(soft_pairs(path, human, kinds, keys).values())
    return {"n": len(pairs), "spearman_40_soft": spearman([h for h, _ in pairs], [j for _, j in pairs])}


def bootstrap(pairs: dict[str, dict], against: str, n: int, seed: int = 0) -> dict:
    """Paired bootstrap over the answers all judges scored: each draw resamples the same answers for every judge;
    per judge the difference from `against`, with a 95% percentile interval (exploratory, decisions-log 2026-11-17)."""
    import random
    keys = sorted(set.intersection(*(set(p) for p in pairs.values())))
    rho = lambda name, ks: spearman([pairs[name][k][0] for k in ks], [pairs[name][k][1] for k in ks])
    rng, diffs = random.Random(seed), {m: [] for m in pairs if m != against}
    for _ in range(n):
        ks = [rng.choice(keys) for _ in keys]
        ref = rho(against, ks)
        for m in diffs:
            r = rho(m, ks)
            if r is not None and ref is not None:
                diffs[m].append(r - ref)
    pct = lambda v, q: sorted(v)[min(len(v) - 1, int(q * len(v)))]
    return {"n_answers": len(keys), "draws": n, "seed": seed, "against": against, "observed": {
        m: round(rho(m, keys) - rho(against, keys), 3) for m in diffs}, "ci95": {
        m: [round(pct(v, 0.025), 3), round(pct(v, 0.975), 3)] for m, v in diffs.items()}, "share_below_0": {
        m: round(sum(x < 0 for x in v) / len(v), 3) for m, v in diffs.items()}}


def selftest() -> None:
    keys = [("A", f"P{i}", 0, 0) for i in range(40)]
    h = {k: (i / 40, i / 40 + 0.001 * (i % 3)) for i, k in enumerate(keys)}
    swapped = dict(h)
    swapped[keys[0]], swapped[keys[39]] = (h[keys[0]][0], h[keys[39]][1]), (h[keys[39]][0], h[keys[0]][1])
    same = bootstrap({"ref": h, "copy": dict(h)}, "ref", 200)
    assert same["observed"]["copy"] == 0 and same["ci95"]["copy"] == [0, 0]
    sw = bootstrap({"ref": h, "sw": swapped}, "ref", 200)
    d = 6 * (39 ** 2 * 2) / (40 * (40 ** 2 - 1))      # Spearman from the rank distances: ranks 1 and 40 exchanged
    assert abs(sw["observed"]["sw"] - round(-d, 3)) <= 0.001 and sw["ci95"]["sw"][1] <= 0 + 1e-9
    assert bootstrap({"ref": h, "sw": swapped}, "ref", 200, seed=3) == bootstrap({"ref": h, "sw": swapped}, "ref", 200,
                                                                                    seed=3)
    print("selftest ok: identical judges give 0 [0, 0]; exchanging the top and bottom answer gives the expected "
          "Spearman drop and an interval at or below 0; a fixed seed reproduces the interval")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soft", action="append", help="NAME=FILE (jev_judge rows)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--bootstrap", type=int, default=0, help="paired bootstrap draws (0: none)")
    ap.add_argument("--against", default=None, help="NAME the bootstrap differences are taken from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.soft:
        ap.error("--soft is required")
    human = {}
    for f in HUMAN:
        human.update(load_scores(f))
    kinds = reward.load_kinds()
    keys = [tuple(k) for k in json.loads(VALIDATION.read_text())]
    res = {}
    for s in args.soft:
        name, f = s.split("=", 1)
        res[name] = soft_spearman(Path(f), human, kinds, keys)
        print(f"{name:14s} n {res[name]['n']}  Spearman on the 40, soft score: {res[name]['spearman_40_soft']}")
    out = {"arm": ARM, "results": res}
    if args.bootstrap:
        names = dict(s.split("=", 1) for s in args.soft)
        if args.against not in names:
            ap.error("--against must name one of the --soft judges")
        bs = out["bootstrap"] = bootstrap({m: soft_pairs(Path(f), human, kinds, keys) for m, f in names.items()},
                                          args.against, args.bootstrap, args.seed)
        print(f"paired bootstrap, {bs['draws']} draws over {bs['n_answers']} answers, minus {bs['against']}:")
        for m in bs["observed"]:
            print(f"  {m:16s} {bs['observed'][m]:+.3f} [{bs['ci95'][m][0]:+.3f}, {bs['ci95'][m][1]:+.3f}]  "
                  f"share of draws below 0: {bs['share_below_0'][m]:.3f}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
