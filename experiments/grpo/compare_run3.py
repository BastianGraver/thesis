"""Run 3 and its control: held-out DFM charter judge gains at checkpoint 40, paired by prompt.

Old instrument ("dfm"): base, run 2a, the control and run 3, each against base, and run 3 against the control
(raw and at equal length, as compare_seeds.py). New instrument ("dfm-a1"): run 3 against base re-scored with
dfm-a1. Checks that each file was scored with the instrument it is compared on. Decisions-log 2026-11-06.
--scen: the same four runs on the current instrument ("dfm-scen", Table 1's), for the paper (2026-12-13).

    python compare_run3.py --out data/grpo/heldout/run3-control-20261106.json
    python compare_run3.py --scen --out data/grpo/heldout/run3-control-scen-20261213.json
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_seeds import HELD, load, seed_row  # noqa: E402

FILES = {"base": "heldout-base-521b40b3", "run2a": "heldout-run2a-ckpt40", "control": "heldout-run3ctrl-ckpt40",
         "run3": "heldout-dfm-run3-a1-ckpt40", "base_a1": "heldout-dfm-a1-base-521b40b3",
         "run3_a1": "heldout-run3-a1-ckpt40"}
DOC = {"base": "dfm", "run2a": "dfm", "control": "dfm", "run3": "dfm", "base_a1": "dfm-a1", "run3_a1": "dfm-a1"}
PAIRS = [("dfm", "base", "run2a"), ("dfm", "base", "control"), ("dfm", "base", "run3"), ("dfm", "control", "run3"),
         ("dfm-a1", "base_a1", "run3_a1")]
# the same answers re-scored with the current instrument (scenario routing)
SCEN = {n: f"heldout-scen-{t}" for n, t in
        (("base", "base-521b40b3"), ("run2a", "run2a-ckpt40"), ("control", "run3ctrl-ckpt40"), ("run3", "run3-a1-ckpt40"))}


def doc(name: str) -> str:
    meta = json.loads((HELD / f"{FILES[name]}.meta.json").read_text(encoding="utf-8"))
    return (meta.get("judge_instrument") or meta.get("instrument") or {}).get("doc")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--scen", action="store_true", help="the four runs on the current instrument (dfm-scen)")
    args = ap.parse_args()
    if args.scen:
        FILES.clear(); FILES.update(SCEN)
        DOC.clear(); DOC.update({n: "dfm-scen" for n in SCEN})
        PAIRS[:] = [("dfm-scen", a, b) for _, a, b in PAIRS[:4]]
    for name, want in DOC.items():
        if doc(name) != want:
            raise SystemExit(f"{FILES[name]} was scored with {doc(name)!r}, expected {want!r}")
    rows = {n: load(HELD / f"{f}.jsonl") for n, f in FILES.items()}
    res = {}
    for inst, a, b in PAIRS:
        r = seed_row(rows[a], rows[b])
        res[f"{b}-vs-{a}"] = {"instrument": inst, "files": [FILES[a], FILES[b]], **r}
        e = r["equal_length"]
        print(f"{inst:6s} {b:8s} vs {a:8s} raw {r['diff_mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
              f"  equal length {e['gain']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]")
    if args.out:
        args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
