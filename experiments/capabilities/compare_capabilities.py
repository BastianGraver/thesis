"""Capabilities subset: a trained model against base, per benchmark, against the 2-point margin.

English and GSM8K: paired per question (`compare_benchmarks.paired`, Miller 2024), refusing runs that did not see
the same prompts. Danish: EuroEval has no per-question records, so its score and standard error per metric, the
difference with both standard errors combined (unpaired). EuroEval reports on a 0-100 scale; it is divided by 100 so
the margin (0.02) is the same 2 points everywhere. Pre-registration: decisions-log 2026-11-18.

  python experiments/capabilities/compare_capabilities.py --selftest
  python experiments/capabilities/compare_capabilities.py --base base-521b40b3 --other grpo-dfm264-s42-ckpt40
"""

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from compare_benchmarks import MARGIN, Z, paired, verdict  # noqa: E402
from lib import paths  # noqa: E402

OUT = paths.DATA / "capabilities"


def inspect_rows(tag: str, task: str) -> dict[str, dict]:
    f = OUT / tag / "inspect" / f"{task}.jsonl"
    return {r["id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}


def euroeval_scores(tag: str) -> dict[str, dict[str, tuple[float, float]]]:
    """dataset -> metric -> (score, standard error), 0-1 scale, from EuroEval's results file."""
    out = {}
    for line in (OUT / tag / "euroeval" / "euroeval_benchmark_results.jsonl").read_text().splitlines():
        r = json.loads(line)
        total = r["results"]["total"]
        out[r["dataset"]] = {k: (total[k] / 100, total[k + "_se"] / 100) for k in total
                             if not k.endswith("_se") and k + "_se" in total}
    return out


def unpaired(base: tuple[float, float], other: tuple[float, float]) -> dict:
    d, se = other[0] - base[0], math.hypot(base[1], other[1])
    ci = [d - Z * se, d + Z * se]
    return {"base": base[0], "other": other[0], "diff": d, "se": se, "ci": ci, "verdict": verdict(ci, True)}


def compare(base: str, other: str) -> dict:
    res = {"base": base, "other": other, "margin": MARGIN, "english": {}, "danish": {}}
    for f in sorted((OUT / base / "inspect").glob("*.jsonl")):
        res["english"][f.stem] = paired(inspect_rows(base, f.stem), inspect_rows(other, f.stem), True)
    b, o = euroeval_scores(base), euroeval_scores(other)
    for ds in sorted(b):
        res["danish"][ds] = {m: unpaired(b[ds][m], o[ds][m]) for m in sorted(b[ds])}
    return res


def show(res: dict) -> None:
    print(f"{res['other']} minus {res['base']} (margin {res['margin']:.2f})")
    for task, r in res["english"].items():
        print(f"  {task:14s} n {r['n']:5d}  {r['base']:.3f} -> {r['other']:.3f}  {r['diff']:+.3f} "
              f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  {r['verdict']}")
    for ds, metrics in res["danish"].items():
        for m, r in metrics.items():
            print(f"  {ds:14s} {m:22s} {r['base']:.3f} -> {r['other']:.3f}  {r['diff']:+.3f} "
                  f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  {r['verdict']}")


def selftest() -> None:
    r = unpaired((0.60, 0.01), (0.59, 0.01))
    assert abs(r["diff"] + 0.01) < 1e-12 and abs(r["se"] - math.sqrt(2) * 0.01) < 1e-12
    assert r["verdict"] == "cannot rule out a 2-point drop"
    assert unpaired((0.60, 0.002), (0.60, 0.002))["verdict"].startswith("no drop over 2 points")
    assert unpaired((0.60, 0.002), (0.50, 0.002))["verdict"] == "drop over 2 points"
    a = {str(i): {"hash": f"h{i}", "score": float(i % 2)} for i in range(200)}
    b = {k: dict(v) for k, v in a.items()}
    assert paired(a, b, True)["diff"] == 0 and paired(a, b, True)["verdict"].startswith("no drop")
    b["3"]["hash"] = "other"
    try:
        paired(a, b, True)
        raise AssertionError("different prompts must be refused")
    except SystemExit:
        pass
    line = {"dataset": "angry-tweets", "results": {"total": {"test_mcc": 40.0, "test_mcc_se": 1.5,
                                                             "test_macro_f1": 60.0, "test_macro_f1_se": 2.0}}}
    tmp = OUT / "_selftest" / "euroeval"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "euroeval_benchmark_results.jsonl").write_text(json.dumps(line) + "\n")
    try:
        s = euroeval_scores("_selftest")
        assert s == {"angry-tweets": {"test_mcc": (0.40, 0.015), "test_macro_f1": (0.60, 0.02)}}, s
    finally:
        (tmp / "euroeval_benchmark_results.jsonl").unlink()
        tmp.rmdir()
        tmp.parent.rmdir()
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--base")
    ap.add_argument("--other")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not (args.base and args.other):
        ap.error("--base and --other")
    res = compare(args.base, args.other)
    show(res)
    out = OUT / f"compare-{args.base}-vs-{args.other}.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
