"""Preference study, all raters: the registered readout for both designs, written as one JSON (counts and means only).

R3 rated the length-matched pairs (key-v2), R1 and R2 randomly drawn answers (key-v3; decisions-log 2026-12-06). The two
designs are never pooled. Uses analyse.py's functions unchanged.

    python -I experiments/human-study/readout_all.py            # writes data/human-study/readout-20261218.json
"""

import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import analyse as an  # noqa: E402

OUT = an.DATA / "readout-20261218.json"
DESIGNS = {"random": ("key-v3.json", ("R1", "R2")), "length_matched": ("key-v2.json", ("R3",))}
an.OPPONENTS = ("base", "sft", "dpo", "lenadj")


def results() -> dict:
    """rater -> results file, by the rater named inside it (a browser may save 'results-R2 (1).json')."""
    out = {}
    for f in sorted(an.RESULTS.glob("results-*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["rater"] in out:
            raise SystemExit(f"two files for {d['rater']}")
        out[d["rater"]] = d
    return out


def main() -> None:
    files, res = results(), {"plan": "decisions-log 2026-11-16, amended 12-01 and 12-06", "designs": {}}
    for name, (key_file, raters) in DESIGNS.items():
        key = json.loads((an.DATA / key_file).read_text(encoding="utf-8"))
        rows = an.ratings(key, [files[r] for r in raters])
        assert len(rows) == 28 * len(raters), (name, len(rows))
        res["designs"][name] = {
            "raters": list(raters), "ratings": len(rows),
            "win_rate": {o: an.boot([x for x in rows if x["opponent"] == o], "win") for o in an.OPPONENTS},
            "agreement": an.agreement(rows), "judges": an.judge_agreement(key, rows), "length": an.length_effect(rows),
            "minutes": {r: round(sum(x["ms"] for x in rows if x["rater"] == r) / 60000, 1) for r in raters},
            "median_seconds_per_pair": st.median(x["ms"] for x in rows) / 1000}
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists (append-only)")
    OUT.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for n, d in res["designs"].items():
        print(n, {o: [round(w["mean"], 3), *(round(c, 3) for c in w["ci95"]), w["n"]] for o, w in d["win_rate"].items()})


if __name__ == "__main__":
    main()
