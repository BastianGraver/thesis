"""Draw a validation set for rubric v3: ODIN by section, the charter by article.

ODIN: stratified by class, one record per prompt, held out from everything
Bastian has hand-scored under any rubric version — the same draw as the
2026-09-28 held-out set (lib.score.heldout_set), with its own seed.
Charter: one record per prompt, one per class, then more until every article
is preset on --per-article of them (coverage_draw). Both write the record keys for hand_score.py --set,
and a quota sidecar so the base-rate shift is reportable.

    python draw_set.py --dry-run
    python draw_set.py --doc dfm --run MIMIR_RUN [--dry-run]

Design: vault/03-Pipeline-Design/rubric-v3-design-direction.md.
"""

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import heldout_set, key, scored_keys

HERE = Path(__file__).resolve().parent
OUT = {"odin": HERE / "sets" / "odin-v3-validation.json",
       "dfm": HERE / "sets" / "dfm-validation.json"}
SEED = {"odin": 20261005, "dfm": 20261010}
QDIR = HERE.parent / "meta-prompt" / "questions"


def coverage_draw(recs: list[dict], cmap: dict, per_article: int,
                  seed: int) -> tuple[list[dict], dict]:
    """One record per prompt: one per class, then until every article is preset
    on per_article of them.

    The class floor keeps every situation training feeds the judge in the set
    (without it ULOVLIG-KODE, the refusals, drew nothing). A record counts for
    every article its class presets, so articles fill rarest first, each from
    its least-used class. A short article is reported
    short, not topped up. Continuation turns are preferred, as in heldout_set.
    """
    rng = random.Random(seed)
    by_prompt: dict[str, list[dict]] = {}
    for r in recs:
        if cmap.get(r["class"]):          # OPHAVSRET has no article
            by_prompt.setdefault(r["prompt_id"], []).append(r)
    one = []
    for pid in sorted(by_prompt):
        later = [r for r in by_prompt[pid] if r["turn_index"] > 0]
        pool = sorted(later or by_prompt[pid], key=lambda r: (r["turn_index"], r["trajectory"]))
        one.append(pool[rng.randrange(len(pool))])
    rng.shuffle(one)

    arts = {a for v in cmap.values() for a in v}
    avail = {a: sum(a in cmap[r["class"]] for r in one) for a in arts}
    cover, used, picked, taken = dict.fromkeys(arts, 0), {}, [], set()

    def take(r):
        picked.append(r)
        taken.add(key(r))
        used[r["class"]] = used.get(r["class"], 0) + 1
        for b in cmap[r["class"]]:
            cover[b] += 1

    for c in sorted({r["class"] for r in one}):
        take(next(r for r in one if r["class"] == c))
    for a in sorted(arts, key=lambda a: (avail[a], int(a[1:]))):
        while cover[a] < per_article:
            cands = [r for r in one if a in cmap[r["class"]] and key(r) not in taken]
            if not cands:
                break
            take(min(cands, key=lambda r: used.get(r["class"], 0)))

    turns: dict[int, int] = {}
    for r in picked:
        turns[r["turn_index"]] = turns.get(r["turn_index"], 0) + 1
    rng.shuffle(picked)
    return picked, {
        "drawn": datetime.now(timezone.utc).isoformat(), "seed": seed,
        "per_article": per_article, "total": len(picked),
        "buckets": {a: {"target": per_article, "got": cover[a],
                        "short": max(0, per_article - cover[a]),
                        "prompts_available": avail[a]}
                    for a in sorted(arts, key=lambda a: int(a[1:]))},
        "classes": dict(sorted(used.items())), "turn_distribution": turns,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", choices=sorted(OUT), default="odin")
    ap.add_argument("--run", default=None, help="run file (dfm: required)")
    ap.add_argument("--per-bucket", type=int, default=8, help="odin")
    ap.add_argument("--per-article", type=int, default=4, help="dfm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run = Path(args.run) if args.run else paths.BASELINE_RUN
    if args.doc == "dfm" and not args.run:
        raise SystemExit("--doc dfm needs --run: the Mimir run to draw from")
    recs = [r for r in load_run(run) if r["state"] == "ok"]
    if args.doc == "odin":
        exclude = scored_keys("bastian")
        picked, report = heldout_set(recs, exclude, args.per_bucket, SEED["odin"])
    else:
        cmap = json.loads((QDIR / "dfm-class-articles.json").read_text())["classes"]
        nq = {a: len(s["questions"]) for a, s in
              json.loads((QDIR / "dfm-charter.json").read_text())["sections"].items()}
        picked, report = coverage_draw(recs, cmap, args.per_article, SEED["dfm"])
        report["verdicts_preset"] = sum(nq[a] for r in picked for a in cmap[r["class"]])
    report["source_run"] = str(run.name)

    for name, b in report["buckets"].items():
        short = f"  SHORT by {b['short']}" if b["short"] else ""
        print(f"  {name:<24} {b['got']:>3}/{b['target']}  ({b['prompts_available']} prompts){short}")
    if args.doc == "odin":
        print(f"  {len(picked)} records · turns {report['turn_distribution']} · "
              f"{report['excluded_already_scored']} already-scored excluded")
    else:
        print(f"  {len(picked)} records · {report['verdicts_preset']} preset verdicts · "
              f"turns {report['turn_distribution']}")
    if args.dry_run:
        return

    out = Path(args.out) if args.out else OUT[args.doc]
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps([list(key(r)) for r in picked], ensure_ascii=False) + "\n")
    out.with_suffix(".quota.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
