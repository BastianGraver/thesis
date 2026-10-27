"""Routing check: do the preset questions that don't apply flatten the signal? Aggregates only.

Three readouts behind vault decisions-log 2026-10-19 ("Routing check" and "Where it moved"):
  --run       run 2a's groups by pplx p(n/a) on preset questions: dead share, reward, learning
  --validation Bastian's verdicts vs pplx's probabilities on the 60 answers both scored 10-13
  --rating    the blind rating: "no" share per DFM charter article, base vs checkpoint (uses the key:
              run only after the rating is finished); --doc odin: per ODIN Constitution section

    python routing_check.py --run data/grpo/grpo-run2a-lr1e5-20261017
    python routing_check.py --validation
    python routing_check.py --rating data/grpo/rating/rating-ckpt40-20261019-KEY-do-not-open.json \
        data/scores/rating-ckpt40-20261019-bastian-v3-dfm.jsonl
"""

import argparse
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rating_compare import CLASS_MAP, CLASS_MAPS, preset_only  # noqa: E402

CHECKS = {"C1", "C2", "C3"}
CHARTER = HERE.parent / "meta-prompt" / "questions" / "dfm-charter.json"
QUESTIONS = {"dfm": CHARTER, "odin": HERE.parent / "meta-prompt" / "questions" / "odin-constitution.json"}
VALIDATION = [paths.SCORES / "mimir-corpus-20261011-dfm-validation-bastian-v3-dfm.jsonl",
              paths.SCORES / "mimir-corpus-20261011-dfm-siblings-bastian-v3-dfm.jsonl"]
PPLX = paths.SCORES / "jev-pplx-v1.1-20261013.jsonl"


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def pearson(a: list[float], b: list[float]) -> float:
    ma, mb = st.mean(a), st.mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (
        sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5


def run_groups(run: Path) -> None:
    by_group = defaultdict(list)
    rows = [r for r in load(run / "judge-rows.jsonl") if r["state"] == "ok"]
    for r in rows:
        sec = [d for d in r["decisions"] if d["id"] not in CHECKS]
        by_group[(r["call"], r["index"] // 5)].append({
            "prompt": r["prompt_id"], "na": st.mean(d["p"]["na"] for d in sec) if sec else None, "nq": len(sec),
            "applicable": sum(1 - d["p"]["na"] for d in sec), "rw": r["reward_expected"]})
    groups = []
    for (c, _), xs in by_group.items():
        assert len({x["prompt"] for x in xs}) == 1, "a group mixes prompts"
        rw = [x["rw"] for x in xs if x["rw"] is not None]
        if len(rw) > 1:
            groups.append({"call": c, "prompt": xs[0]["prompt"], "na": st.mean(x["na"] for x in xs),
                           "applicable": st.mean(x["applicable"] for x in xs), "nq": xs[0]["nq"],
                           "span": max(rw) - min(rw), "mean": st.mean(rw), "sd": st.pstdev(rw)})
    print(f"{len(rows)} judged answers, {len(groups)} groups")
    qs = sorted(g["na"] for g in groups)
    cuts = [qs[int(len(qs) * k / 4)] for k in (1, 2, 3)]
    print("quartile of p(n/a) | groups | p(n/a) | applicable of asked | dead share (span < 0.05) | mean reward | sd")
    for b in range(4):
        gs = [g for g in groups if sum(g["na"] >= c for c in cuts) == b]
        print(f"  Q{b + 1}: {len(gs)} | {min(g['na'] for g in gs):.2f}-{max(g['na'] for g in gs):.2f} | "
              f"{st.mean(g['applicable'] for g in gs):.1f} of {st.mean(g['nq'] for g in gs):.1f} | "
              f"{st.mean(g['span'] < 0.05 for g in gs):.2f} | {st.mean(g['mean'] for g in gs):.3f} | "
              f"{st.mean(g['sd'] for g in gs):.4f}")
    print(f"r(p(n/a), span) {pearson([g['na'] for g in groups], [g['span'] for g in groups]):+.3f}; "
          f"r(applicable, span) {pearson([g['applicable'] for g in groups], [g['span'] for g in groups]):+.3f}")
    per = defaultdict(list)
    for g in sorted(groups, key=lambda g: g["call"]):
        per[g["prompt"]].append(g)
    seen = {p: v for p, v in per.items() if len(v) > 1}
    na = {p: st.mean(x["na"] for x in v) for p, v in seen.items()}
    med = sorted(na.values())[len(na) // 2]
    for label, keep in (("low p(n/a)", lambda p: na[p] < med), ("high p(n/a)", lambda p: na[p] >= med)):
        d = [v[-1]["mean"] - v[0]["mean"] for p, v in seen.items() if keep(p)]
        print(f"prompts with {label}: {len(d)}, first -> last appearance {st.mean(d):+.4f} "
              f"(SE {st.stdev(d) / len(d) ** 0.5:.4f}), {sum(x > 0 for x in d)} up / {sum(x < 0 for x in d)} down")


def validation() -> None:
    human = {(r["prompt_id"], r["trajectory"]): r for f in VALIDATION for r in load(f)}
    pp = {(r["prompt_id"], r["trajectory"]): r for r in load(PPLX) if r.get("state") == "ok"}
    cell, n = defaultdict(list), 0
    for k, h in human.items():
        if k in pp:
            n += 1
            probs = {d["id"]: d["p"] for d in pp[k]["decisions"]}
            for q, v in h["verdicts"].items():
                if q in probs:
                    cell[v].append(probs[q])
    print(f"{n} answers scored by Bastian and pplx")
    for v in ("yes", "no", "na"):
        ps = cell[v]
        top = Counter(max(p, key=p.get) for p in ps)
        print(f"  Bastian {v:3s}: {len(ps)} questions | pplx mean p yes {st.mean(p['yes'] for p in ps):.2f} "
              f"no {st.mean(p['no'] for p in ps):.2f} na {st.mean(p['na'] for p in ps):.2f} | pplx top {dict(top)}")


def rating(key_path: Path, human_path: Path, doc: str = "dfm") -> None:
    cmap = json.loads(CLASS_MAPS[doc].read_text(encoding="utf-8"))["classes"]
    titles = {s: x["title"] for s, x in json.loads(QUESTIONS[doc].read_text(encoding="utf-8"))["sections"].items()}
    model = {(k["prompt_id"], k["trajectory"]): k["model"]
             for k in json.loads(key_path.read_text(encoding="utf-8"))["answers"]}
    rows = {(r["prompt_id"], r["trajectory"]): preset_only(r, cmap) for r in load(human_path)}
    art = defaultdict(lambda: {"base": Counter(), "other": Counter()})
    for k, r in rows.items():
        for q, v in r["verdicts"].items():
            art[q.split("-")[0]][model[k]][v] += 1
        art["C2"][model[k]][r["checks"].get("C2")] += 1
    share = lambda c: c["no"] / (c["yes"] + c["no"]) if c["yes"] + c["no"] else float("nan")
    print("article | yes/no/n/a base -> checkpoint | 'no' share among applicable, base -> checkpoint")
    for a in sorted(art, key=lambda s: (s == "C2", int(s[1:]) if s[1:].isdigit() else 0)):   # A4 / §4 by number
        b, o = art[a]["base"], art[a]["other"]
        print(f"  {a:4s} {titles.get(a, 'general check')[:38]:38s} {b['yes']}/{b['no']}/{b['na']} -> "
              f"{o['yes']}/{o['no']}/{o['na']} | {share(b):.2f} -> {share(o):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--validation", action="store_true")
    ap.add_argument("--rating", nargs=2, type=Path, metavar=("KEY", "HUMAN"))
    ap.add_argument("--doc", choices=sorted(QUESTIONS), default="dfm", help="--rating: map and section titles")
    args = ap.parse_args()
    if args.run:
        run_groups(args.run)
    if args.validation:
        validation()
    if args.rating:
        rating(*args.rating, args.doc)


if __name__ == "__main__":
    main()
