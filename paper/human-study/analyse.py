"""Preference study: win rate of GRPO-DFM264 per opponent, agreement with the judges, and the effect of length.

    python analyse.py

Standard library only. 'No clear difference' counts as half a win. Intervals are 95 % bootstrap intervals over
prompts. The two designs (random answers, length-matched answers) are reported separately and never pooled.
"""

import csv
import json
import random
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
DRAWS = 10000


def win(g: int) -> float:
    return 1.0 if g > 0 else 0.5 if g == 0 else 0.0


def boot(rows: list[tuple[str, float]]) -> str:
    """Mean with a bootstrap interval; rows are (prompt, value), and a drawn prompt keeps all its ratings."""
    by = {}
    for prompt, value in rows:
        by.setdefault(prompt, []).append(value)
    groups, rng = list(by.values()), random.Random(0)
    draws = sorted(st.mean(v for _ in groups for v in rng.choice(groups)) for _ in range(DRAWS))
    lo, hi = draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]
    return f"{st.mean(v for _, v in rows):.2f} [{lo:.2f}, {hi:.2f}]  n={len(rows)}"


def main() -> None:
    pairs = {p["id"]: p for p in json.loads((HERE / "pairs.json").read_text(encoding="utf-8"))}
    with open(HERE / "ratings.csv", encoding="utf-8") as f:
        ratings = [{**r, "g": int(r["preference"]), "p": pairs[r["pair"]]} for r in csv.DictReader(f)]
    for design in ("random", "length-matched"):
        rows = [r for r in ratings if r["p"]["design"] == design]
        print(f"\n{design} answers, raters {sorted({r['rater'] for r in rows})}, {len(rows)} ratings")
        for opp in ("base", "SFT-DFM264", "DPO-DFM264", "length-aware"):
            print(f"  win rate against {opp:13}", boot([(r["p"]["prompt_id"], win(r["g"])) for r in rows if r["p"]["opponent"] == opp]))
        for judge in ("pplx-decider", "DeepSeek", "Clef"):
            hits = []
            for r in rows:
                d = r["p"]["grpo"]["scores"][judge] - r["p"]["other"]["scores"][judge]
                if r["g"] and d:
                    hits.append((r["p"]["prompt_id"], float((d > 0) == (r["g"] > 0))))
            print(f"  {judge:13} scored the preferred answer higher", boot(hits))
        longer = []
        for r in rows:
            d = r["p"]["grpo"]["tokens"] - r["p"]["other"]["tokens"]
            if d:
                longer.append((r["p"]["prompt_id"], win(r["g"]) if d > 0 else 1 - win(r["g"])))
        print("  the longer answer wins", boot(longer))
    print("\nminutes per rater:", {r: round(sum(int(x["seconds"]) for x in ratings if x["rater"] == r) / 60) for r in ("R1", "R2", "R3")})


if __name__ == "__main__":
    main()
