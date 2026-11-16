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


def soft_spearman(path: Path, human: dict, kinds: dict, keys: list) -> dict:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    soft = {(r["rec_arm"], r["prompt_id"], r["turn_index"], r["trajectory"]): r["reward_expected"]
            for r in rows if r["state"] == "ok" and r.get("reward_expected") is not None}
    pairs = [(reward.score(human[k]["verdicts"], human[k]["checks"], kinds), soft[k]) for k in keys
             if k in soft and k in human]
    pairs = [(h, j) for h, j in pairs if h is not None]
    return {"n": len(pairs), "spearman_40_soft": spearman([h for h, _ in pairs], [j for _, j in pairs])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soft", action="append", required=True, help="NAME=FILE (jev_judge rows)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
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
    if args.out:
        args.out.write_text(json.dumps({"arm": ARM, "results": res}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
