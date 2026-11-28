"""Capabilities subset: a trained model against base, per benchmark, against the 2-point margin.

Every benchmark is paired per question (`compare_benchmarks.paired`, Miller 2024), refusing runs that did not see the
same prompts, with the verdict rule of step A (margin 0.02). Pre-registration and Danish amendment: decisions-log
2026-11-18.

  python experiments/capabilities/compare_capabilities.py --selftest
  python experiments/capabilities/compare_capabilities.py --base base-521b40b3 --other grpo-dfm264-s42-ckpt40
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from compare_benchmarks import MARGIN, paired  # noqa: E402
from lib import paths  # noqa: E402

OUT = paths.DATA / "capabilities"


def rows(tag: str, task: str) -> dict[str, dict]:
    """Per-question rows; the input hash from <task>.input-hash.jsonl where rehash_inputs.py wrote one."""
    f = OUT / tag / "inspect" / f"{task}.jsonl"
    out = {r["id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())}
    side = f.with_name(f"{task}.input-hash.jsonl")
    if side.exists():
        hashes = {r["id"]: r["hash"] for r in map(json.loads, side.read_text(encoding="utf-8").splitlines())}
        if sorted(hashes) != sorted(out):
            raise SystemExit(f"{side}: ids differ from {f.name}")
        out = {i: {**r, "hash": hashes[i]} for i, r in out.items()}
    return out


def compare(base: str, other: str) -> dict:
    tasks = sorted(f.stem for f in (OUT / base / "inspect").glob("*.jsonl") if "." not in f.stem)  # not side files
    # a benchmark the other model did not finish (SFT/DPO-DFM264: IFEval-Da, MultiWikiQA, 2026-11-27) is listed, not paired
    have = [t for t in tasks if (OUT / other / "inspect" / f"{t}.jsonl").exists()]
    return {"base": base, "other": other, "margin": MARGIN, "missing": [t for t in tasks if t not in have],
            "tasks": {t: paired(rows(base, t), rows(other, t), True) for t in have}}


def show(res: dict) -> None:
    print(f"{res['other']} minus {res['base']} (margin {res['margin']:.2f})")
    for task, r in res["tasks"].items():
        print(f"  {task:14s} n {r['n']:5d}  {r['base']:.3f} -> {r['other']:.3f}  {r['diff']:+.3f} "
              f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  {r['verdict']}")
    for task in res.get("missing", []):
        print(f"  {task:14s} missing for {res['other']}")


def selftest() -> None:
    a = {str(i): {"hash": f"h{i}", "score": float(i % 2)} for i in range(200)}
    b = {k: dict(v) for k, v in a.items()}
    assert paired(a, b, True)["diff"] == 0 and paired(a, b, True)["verdict"].startswith("no drop")
    for i in range(0, 200, 2):                                  # 100 of the 200 flip from right to wrong
        a[str(i)]["score"], b[str(i)]["score"] = 1.0, 0.0
    assert paired(a, b, True)["verdict"] == "drop over 2 points"
    b["3"]["hash"] = "other"
    try:
        paired(a, b, True)
        raise AssertionError("different prompts must be refused")
    except SystemExit:
        pass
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
