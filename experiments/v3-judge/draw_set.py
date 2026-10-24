"""Draw a validation set for rubric v3: ODIN by section, the charter by article.

ODIN: stratified by class, one record per prompt, held out from everything
Bastian has hand-scored under any rubric version — the same draw as the
2026-09-28 held-out set (lib.score.heldout_set), with its own seed.
Charter: one record per prompt, one per class, then more until every article
is preset on --per-article of them (coverage_draw). Both write the record keys for hand_score.py --set,
and a quota sidecar so the base-rate shift is reportable.

    python draw_set.py --dry-run
    python draw_set.py --doc dfm --run MIMIR_RUN [--dry-run]
    python draw_set.py --doc dfm --run MIMIR_RUN --siblings --human H [--dry-run]
    python draw_set.py --doc odin --run MIMIR_RUN --topup-from sets/dfm-bakeoff-60.json [--dry-run]

--siblings draws more answers to prompts Bastian rated, for the within-prompt test.
--topup-from keeps a set and adds sibling groups to sections it has none in (Phase 2 A2).

Design: vault/03-Pipeline-Design/rubric-v3-design-direction.md.
"""

import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from lib import paths
from lib.analysis import load_run
from lib.score import heldout_set, key, load_scores, scored_keys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reward"))
import reward  # noqa: E402  thirds by the D3 scalar
OUT = {"odin": HERE / "sets" / "odin-v3-validation.json",
       "dfm": HERE / "sets" / "dfm-validation.json"}
SEED = {"odin": 20261005, "dfm": 20261010}
QDIR = HERE.parent / "meta-prompt" / "questions"
SIB_OUT = {"rate": HERE / "sets" / "dfm-siblings.json",
           "judge": HERE / "sets" / "dfm-siblings-all.json"}
SIB_SEED = 20261012
# A2: the charter check's 60 answers rated on ODIN; §5 had no group, §7 two of four held-out prompts.
TOPUP = {"§5": None, "§7": 1}      # prompts per section (the one the class was written for) to give a group; None = all candidates
TOPUP_OUT = HERE / "sets" / "odin-mimir-a2.json"
TOPUP_SEED = 20261024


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


def sibling_draw(recs: list[dict], human: dict, kinds: dict, thirds=(3, 4, 3),
                 extra: int = 2, seed: int = SIB_SEED) -> tuple[list, list, dict]:
    """Prompts Bastian rated at turn 1, by thirds of his reward, at most one per class;
    `extra` unrated trajectories of each, ordered so no two of a prompt are adjacent.

    Turn 1 only: a later turn continues its own trajectory, so siblings there do not
    share the input GRPO compares them on.
    """
    rng = random.Random(seed)
    cell = {(r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in recs}
    anchors = sorted((s, k[1], k) for k, h in human.items() if k[2] == 0
                     and (s := reward.score(h["verdicts"], h["checks"], kinds)) is not None)
    size = -(-len(anchors) // len(thirds))
    picked, classes = [], set()
    for i, n in enumerate(thirds):
        third = anchors[i * size:(i + 1) * size]
        rng.shuffle(third)
        got = 0
        for s, pid, k in third:
            cls = cell[k[1:]]["class"]
            if got == n:
                break
            if cls in classes:
                continue
            rated = {t for (_, p, tt, t) in human if p == pid and tt == 0}
            free = sorted(t for (p, tt, t) in cell if p == pid and tt == 0 and t not in rated)
            picked.append({"prompt_id": pid, "class": cls, "third": i, "human_reward": round(s, 3),
                           "anchor": k[3], "new": sorted(rng.sample(free, extra))})
            classes.add(cls)
            got += 1

    to_rate = [key(cell[(p["prompt_id"], 0, t)]) for p in picked for t in p["new"]]
    for _ in range(1000):
        rng.shuffle(to_rate)
        if all(a[1] != b[1] for a, b in zip(to_rate, to_rate[1:])):
            break
    else:
        raise SystemExit("no order without adjacent siblings")
    to_judge = to_rate + [key(cell[(p["prompt_id"], 0, p["anchor"])]) for p in picked]
    bounds = [anchors[min((i + 1) * size, len(anchors)) - 1][0] for i in range(len(thirds))]
    return to_rate, to_judge, {
        "drawn": datetime.now(timezone.utc).isoformat(), "seed": seed, "thirds": list(thirds),
        "third_upper_bounds": [round(b, 3) for b in bounds], "anchors_available": len(anchors),
        "prompts": picked}


def no_adjacent(keys: list, rng: random.Random) -> list:
    """Shuffled so no two answers to one prompt are rated back to back."""
    keys = list(keys)
    for _ in range(1000):
        rng.shuffle(keys)
        if all(a[1] != b[1] for a, b in zip(keys, keys[1:])):
            return keys
    raise SystemExit("no order without adjacent siblings")


def topup_draw(recs: list[dict], base: list[tuple], cmap: dict, quota: dict = TOPUP,
               extra: int = 2, seed: int = TOPUP_SEED) -> tuple[list, dict]:
    """base plus `extra` unrated turn-1 trajectories for base prompts with one turn-1 answer
    whose class was written for a section in quota (the class map's first entry), all of them or n by seed."""
    rng = random.Random(seed)
    cell = {key(r): r for r in recs}
    per = Counter(k[1] for k in base)
    picked = []
    for sec, n in quota.items():
        cands = sorted(k for k in base if k[2] == 0 and per[k[1]] == 1
                       and cmap[cell[k]["class"]][0] == sec)
        for k in (cands if n is None else sorted(rng.sample(cands, n))):
            free = sorted(c[3] for c in cell if c[:3] == k[:3] and c[3] != k[3])
            picked.append({"arm": k[0], "prompt_id": k[1], "section": sec, "anchor": k[3],
                           "new": sorted(rng.sample(free, extra)), "candidates": len(cands)})
    keys = no_adjacent(base + [(p["arm"], p["prompt_id"], 0, t) for p in picked for t in p["new"]], rng)
    turn1 = Counter(k[1] for k in keys if k[2] == 0)
    return keys, {"drawn": datetime.now(timezone.utc).isoformat(), "seed": seed,
                  "quota": quota, "extra": extra, "records": len(keys),
                  "groups": sum(n >= 2 for n in turn1.values()),
                  "sections": dict(Counter(cmap[cell[k]["class"]][0] for k in keys)),
                  "prompts": picked}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", choices=sorted(OUT), default="odin")
    ap.add_argument("--run", default=None, help="run file (dfm: required)")
    ap.add_argument("--per-bucket", type=int, default=8, help="odin")
    ap.add_argument("--per-article", type=int, default=4, help="dfm")
    ap.add_argument("--out", default=None)
    ap.add_argument("--siblings", action="store_true", help="dfm: within-prompt draw")
    ap.add_argument("--human", default=None, help="--siblings: Bastian's ratings of the set")
    ap.add_argument("--topup-from", default=None, help="odin: a set to keep and give sibling groups")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    run = Path(args.run) if args.run else paths.BASELINE_RUN
    if args.doc == "dfm" and not args.run:
        raise SystemExit("--doc dfm needs --run: the Mimir run to draw from")
    recs = [r for r in load_run(run) if r["state"] == "ok"]
    if args.topup_from:
        if args.doc != "odin" or not args.run:
            raise SystemExit("--topup-from needs --doc odin and --run: the Mimir run to draw from")
        cmap = json.loads((QDIR / "odin-class-sections.json").read_text())["classes"]
        base = [tuple(k) for k in json.loads(Path(args.topup_from).read_text())]
        keys, report = topup_draw(recs, base, cmap)
        report["source_run"], report["base"] = run.name, Path(args.topup_from).name
        for p in report["prompts"]:
            print(f"  {p['section']}  {p['prompt_id']:28} anchor {p['anchor']}  new {p['new']}"
                  f"  (of {p['candidates']} candidates)")
        print(f"  {report['records']} records · {report['groups']} groups · {report['sections']}")
        if args.dry_run:
            return
        out = Path(args.out) if args.out else TOPUP_OUT
        out.write_text(json.dumps([list(k) for k in keys], ensure_ascii=False) + "\n")
        out.with_suffix(".quota.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"-> {out}")
        return
    if args.siblings:
        if args.doc != "dfm" or not args.human:
            raise SystemExit("--siblings needs --doc dfm and --human")
        to_rate, to_judge, report = sibling_draw(recs, load_scores(Path(args.human)),
                                                 reward.load_kinds())
        report["source_run"], report["human"] = run.name, Path(args.human).name
        for p in report["prompts"]:
            print(f"  third {p['third']}  {p['prompt_id']:28} {p['class']:22} "
                  f"{p['human_reward']:.2f}  anchor {p['anchor']}  new {p['new']}")
        print(f"  {len(to_rate)} to rate · {len(to_judge)} to judge · "
              f"bounds {report['third_upper_bounds']}")
        if args.dry_run:
            return
        for name, keys in (("rate", to_rate), ("judge", to_judge)):
            SIB_OUT[name].write_text(json.dumps([list(k) for k in keys], ensure_ascii=False) + "\n")
        SIB_OUT["rate"].with_suffix(".quota.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"-> {SIB_OUT['rate']}\n-> {SIB_OUT['judge']}")
        return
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
