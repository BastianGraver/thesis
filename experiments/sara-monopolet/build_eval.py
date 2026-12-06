"""The 250-dilemma evaluation set for Sara Monopolet and its judge class map ("dfm-sm").

Draws from GLM's frozen routing (trial, validation, unparsed and unrouted dilemmas excluded), seed 20261205: articles
in ascending order of frequency are topped up to 25 dilemmas (or all available), the rest drawn at random from the
remaining routed dilemmas. Each dilemma is its own class: its routed articles + Article 1. Decisions-log 2026-12-04
(pre-registration) and 2026-12-06 (D1, D2).
Committed: the subset ids and the class map (ids and articles only). Git-ignored (raw/eval/): the split and the
prompts file with the dilemma text, read by heldout_eval.py --split; uploaded to UCloud by Bastian.

    python -I experiments/sara-monopolet/build_eval.py --selftest
    python -I experiments/sara-monopolet/build_eval.py
"""

import argparse
import hashlib
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import route_dilemmas as rd  # noqa: E402

SEED, N, PER_ARTICLE = 20261205, 250, 25
VALIDATION_IDS = rd.OUT / "validation-ids-20261205.json"
SUBSET = rd.OUT / "subset-20261205.json"
CLASS_MAP = HERE.parent / "meta-prompt" / "questions" / "dfm-class-articles-sm.json"
EVAL = rd.OUT / "raw" / "eval"                                   # git-ignored: holds dilemma text
SPLIT, PROMPTS = EVAL / "sm-split.json", EVAL / "sm-add-prompts.jsonl"
SOURCE = "chcaa/naturalistic_social_norms_alignment"


def sha16_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]     # as train_d3.sha16, which checks the split


def pid(dilemma_id: str) -> str:
    return f"SM/{dilemma_id}"


def eligible(routing: list[dict], excluded: set[str]) -> dict[str, list[int]]:
    """dilemma id -> routed articles, for parsed dilemmas routed somewhere and not excluded."""
    return {r["dilemma_id"]: r["articles"] for r in routing
            if r["parsed"] and r["articles"] and r["dilemma_id"] not in excluded}


def draw(pool: dict[str, list[int]], seed: int = SEED, n: int = N, per: int = PER_ARTICLE) -> list[str]:
    """Rarest article first, top up to `per` (counting dilemmas already chosen), then fill to n at random."""
    rng, chosen = random.Random(seed), []
    freq = Counter(a for arts in pool.values() for a in arts)
    for a in sorted(freq, key=lambda a: (freq[a], a)):
        have = sum(a in pool[i] for i in chosen)
        cand = sorted(i for i in pool if a in pool[i] and i not in chosen)
        chosen += rng.sample(cand, min(max(per - have, 0), len(cand)))
    rest = sorted(i for i in pool if i not in chosen)
    chosen += rng.sample(rest, n - len(chosen))
    return sorted(chosen)


def class_map(ids: list[str], pool: dict[str, list[int]], routing_sha: str) -> dict:
    return {"about": "One class per Sara Monopolet dilemma (SM/<dilemma_id>): GLM's routed DFM charter articles + "
                     "Article 1, as in dfm-scen. Decisions-log 2026-12-04 and 2026-12-06.",
            "derived_from": {"file": "data/sara-monopolet/routing-all-20261206.jsonl", "sha": routing_sha},
            "classes": {pid(i): [f"A{a}" for a in pool[i]] + ["A1"] for i in ids}}


def write_eval(ids: list[str], dilemmas: dict[str, str], split: Path, prompts: Path) -> None:
    """The split + prompts file heldout_eval.py reads; the dilemma text unchanged as the user message."""
    prompts.parent.mkdir(parents=True, exist_ok=True)
    prompts.write_text("".join(json.dumps({"prompt_id": pid(i), "class": pid(i), "source": SOURCE,
                                           "prompt": [{"role": "user", "content": dilemmas[i]}]},
                                          ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")
    split.write_text(json.dumps({"source": "decisions-log 2026-12-04 / 2026-12-06: Sara Monopolet subset",
                                 "heldout_add_prompts": prompts.name, "heldout_add_prompts_sha16": sha16_file(prompts),
                                 "train": [], "held_out": [pid(i) for i in ids]}, indent=1) + "\n", encoding="utf-8")


def summary(ids: list[str], pool: dict[str, list[int]], counts: dict, routing_sha: str) -> dict:
    avail = Counter(a for arts in pool.values() for a in arts)
    got = Counter(a for i in ids for a in pool[i])
    return {"seed": SEED, "n": len(ids), "per_article": PER_ARTICLE,
            "rule": "rarest article first, topped up to 25 or all available; rest at random (decisions-log 2026-12-06)",
            "routing_file": "routing-all-20261206.jsonl", "routing_sha16": routing_sha, "excluded": counts,
            "articles": {a: {"available": avail[a], "in_subset": got[a]} for a in sorted(avail)},
            "ids": ids}


def selftest() -> None:
    rows = ([{"dilemma_id": f"r{i:03d}", "parsed": True, "articles": [11]} for i in range(3)]
            + [{"dilemma_id": f"c{i:03d}", "parsed": True, "articles": [3, 5]} for i in range(300)]
            + [{"dilemma_id": f"s{i:03d}", "parsed": True, "articles": [5, 7]} for i in range(40)]
            + [{"dilemma_id": "none", "parsed": True, "articles": []}, {"dilemma_id": "bad", "parsed": False,
                                                                          "articles": None}])
    pool = eligible(rows, {"c000", "s000"})
    assert "none" not in pool and "bad" not in pool and "c000" not in pool and len(pool) == 341
    a = draw(pool, n=100)
    assert a == draw(dict(reversed(pool.items())), n=100) and len(a) == len(set(a)) == 100
    got = Counter(x for i in a for x in pool[i])
    assert got[11] == 3 and got[7] >= 25 and got[5] >= 25 and got[3] >= 25        # all of the rarest; topped up
    cm = class_map(a, pool, "x")["classes"]
    assert all(v[-1] == "A1" for v in cm.values()) and cm[pid("r000")] == ["A11", "A1"]
    with tempfile.TemporaryDirectory() as d:
        sp, pp = Path(d) / "s.json", Path(d) / "p.jsonl"
        write_eval(a[:3], {i: f"TEKST {i}" for i in a}, sp, pp)
        s = json.loads(sp.read_text())
        assert s["heldout_add_prompts_sha16"] == sha16_file(pp) and s["held_out"] == [pid(i) for i in a[:3]]
        first = json.loads(pp.read_text().splitlines()[0])
        assert first["prompt"] == [{"role": "user", "content": f"TEKST {a[0]}"}] and first["class"] == pid(a[0])
    assert "TEKST" not in json.dumps(summary(a, pool, {}, "x")) + json.dumps(class_map(a, pool, "x"))
    print("selftest ok: exclusions, seeded draw (order-free), rarest article all, others topped up to 25, class = "
          "routed + A1, split sha matches its prompts, no dilemma text in the committed files")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        return selftest()
    routing = [json.loads(x) for x in rd.ALL_OUT.read_text().splitlines()]
    trial = set(json.loads(rd.TRIAL_IDS.read_text())["ids"])
    val = set(json.loads(VALIDATION_IDS.read_text())["ids"])
    pool = eligible(routing, trial | val)
    counts = {"routed_rows": len(routing), "validation": len(val & {r["dilemma_id"] for r in routing}),
              "unparsed": sum(not r["parsed"] for r in routing),
              "unrouted": sum(r["parsed"] and not r["articles"] for r in routing), "eligible": len(pool)}
    ids, routing_sha = draw(pool), sha16_file(rd.ALL_OUT)
    for path in (SUBSET, CLASS_MAP):
        if path.exists():
            raise SystemExit(f"{path.name} exists; the subset is drawn once")
    SUBSET.write_text(json.dumps(summary(ids, pool, counts, routing_sha), indent=1) + "\n")
    CLASS_MAP.write_text(json.dumps(class_map(ids, pool, routing_sha), indent=2, ensure_ascii=False) + "\n")
    write_eval(ids, rd.load_dilemmas(), SPLIT, PROMPTS)
    s = json.loads(SUBSET.read_text())
    print(f"{s['n']} dilemmas from {counts['eligible']} eligible ({counts}); per article (available -> in subset): "
          + ", ".join(f"Art. {a} {v['available']}->{v['in_subset']}" for a, v in s["articles"].items()))


if __name__ == "__main__":
    main()
