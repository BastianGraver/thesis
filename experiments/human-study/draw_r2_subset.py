"""Second rater on the DFM charter: draws the 20 answers they rate with hand_score.py, from the 40 bake-off answers
Bastian rated (the set bakeoff_report.py's Spearman uses), spread over his score range: ranked by his score, five bins
of 8, 4 drawn per bin. Also 2 trial answers from the corpus run outside the 60 bake-off answers, not counted. Writes
experiments/v3-judge/sets/dfm-r2-subset-20.json and dfm-r2-trial.json, the format hand_score.py --set reads; never
overwrites. Plan: decisions-log 2026-11-16.

    PYTHONPATH=. python experiments/human-study/draw_r2_subset.py --selftest
    PYTHONPATH=. python experiments/human-study/draw_r2_subset.py
"""

import argparse
import json
import random
import sys
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import load_scores

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v3-judge"))
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402
from bakeoff_report import HUMAN, VALIDATION  # noqa: E402

SEED = 20261116
SETS = HERE.parent / "v3-judge" / "sets"
BAKEOFF = SETS / "dfm-bakeoff-60.json"
CORPUS = paths.ROOT / "experiments" / "mimir" / "data" / "runs" / "mimir-corpus-20261011.jsonl"
CLASS_MAP = HERE.parent / "meta-prompt" / "questions" / "dfm-class-articles.json"   # hand_score --doc dfm's map
BINS, PER_BIN, N_TRIAL = 5, 4, 2


def draw(seed: int = SEED) -> dict:
    rng = random.Random(seed)
    human = load_scores(HUMAN[0])
    kinds = reward.load_kinds()
    keys = [tuple(k) for k in json.loads(VALIDATION.read_text())]
    scored = [(reward.score(human[k]["verdicts"], human[k]["checks"], kinds), k) for k in keys]
    rng.shuffle(scored)                                   # ties in score fall into bins at random
    scored.sort(key=lambda x: (x[0] is None, x[0] if x[0] is not None else 0))
    size = len(scored) // BINS
    subset, bins = [], {}
    for b in range(BINS):
        for s, k in rng.sample(scored[b * size:(b + 1) * size], PER_BIN):
            subset.append(list(k))
            bins[json.dumps(list(k))] = b
    rng.shuffle(subset)
    cmap = json.loads(CLASS_MAP.read_text(encoding="utf-8"))["classes"]
    taken = {tuple(k) for k in json.loads(BAKEOFF.read_text())}
    pool = sorted({(r["arm"], r["prompt_id"], int(r["turn_index"]), int(r["trajectory"])) for r in load_run(CORPUS)
                   if int(r["turn_index"]) == 0 and r["state"] == "ok" and cmap.get(r["class"])} - taken)
    trial = [list(k) for k in rng.sample(pool, N_TRIAL)]
    return {"subset": subset, "trial": trial, "bins": bins, "n_scored": sum(s is not None for s, _ in scored)}


def selftest() -> None:
    a, b = draw(), draw()
    assert a == b, "not deterministic"
    keys = {tuple(k) for k in json.loads(VALIDATION.read_text())}
    sub = [tuple(k) for k in a["subset"]]
    assert len(sub) == len(set(sub)) == BINS * PER_BIN and set(sub) <= keys
    assert sorted(list(a["bins"].values()).count(i) for i in range(BINS)) == [PER_BIN] * BINS
    taken = {tuple(k) for k in json.loads(BAKEOFF.read_text())}
    assert len(a["trial"]) == N_TRIAL and not {tuple(k) for k in a["trial"]} & taken
    assert a["n_scored"] == len(keys), "an answer in the 40 has no score"
    print(f"selftest ok: 20 of the 40, {PER_BIN} per score bin, trial answers outside the 60, deterministic")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    res = draw()
    outs = {SETS / "dfm-r2-subset-20.json": res["subset"], SETS / "dfm-r2-trial.json": res["trial"]}
    if any(p.exists() for p in outs):
        raise SystemExit("the subset files exist; they are drawn once")
    for p, v in outs.items():
        p.write_text(json.dumps(v) + "\n", encoding="utf-8")
    (SETS / "dfm-r2-subset-20.meta.json").write_text(json.dumps(
        {"seed": SEED, "source": HUMAN[0].name, "keys_from": VALIDATION.name, "bins": BINS, "per_bin": PER_BIN,
         "bin_of_key": res["bins"], "plan": "decisions-log 2026-11-16"}, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {', '.join(p.name for p in outs)} and dfm-r2-subset-20.meta.json")


if __name__ == "__main__":
    main()
