"""Blind rating set from stored held-out answers: one answer per model per prompt, shuffled, unlabelled.

For Bastian's rating of base, GRPO-DFM264 and the length-aware model with the "dfm-scen" questions (pre-registered,
vault/00-Meta/decisions-log.md 2026-12-03). Per prompt one training seed, shared by the trained models, then per
model one eligible sample: scored by pplx (not truncated), not in a human-study pair, not shown on the examples page.
Writes the rating file, order and key with rating_set.write; prints counts only.

    python rating_set_stored.py --selftest
    python rating_set_stored.py --tag final3-20261203
"""

import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v3-judge"))
import hand_score  # noqa: E402
import rating_set as rs  # noqa: E402
from heldout_eval import SPLIT, heldout_prompts  # noqa: E402

DOC = "dfm-scen"
SEED = 20261203
SEEDS = (42, 43, 44)
HELDOUT = paths.DATA / "grpo" / "heldout"
MODELS = {"base": {s: "base-521b40b3" for s in SEEDS},       # one base file, whatever the seed
          "GRPO-DFM264": {42: "grpo264-ckpt40", 43: "grpo264-s43-ckpt40", 44: "grpo264-s44-ckpt40"},
          "length-aware": {s: f"grpo264lenadj-s{s}-ckpt40" for s in SEEDS}}
PAIRS = paths.DATA / "human-study" / "key-v2.json"
SHOWN = paths.VAULT / "05-Writing" / "examples" / "d2-light.md"
SHOWN_TAGS = ("base-521b40b3", "grpo264-ckpt40", "grpo264lenadj-s42-ckpt40")   # examples_viewer.MODELS, sample 0


def sha16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def in_pairs(key: dict) -> set[tuple]:
    """(tag, prompt_id, sample) of every answer in a human-study pair, registered and extension."""
    return {(p[s]["tag"], p["prompt_id"], p[s]["sample"]) for p in key["pairs"].values() for s in ("grpo", "opp")}


def shown(page: str) -> set[tuple]:
    """(tag, prompt_id, 0) of every answer printed on the examples page."""
    ids = re.findall(r"^## \d+\. (\S+) \(", page, flags=re.M)
    return {(t, p, 0) for p in ids for t in SHOWN_TAGS}


def eligible(rows: list[dict], tag: str, excluded: set[tuple]) -> dict[str, list[dict]]:
    """prompt_id -> answers that may be drawn: scored (not truncated) and not excluded."""
    out = {}
    for r in rows:
        if r["state"] == "ok" and r["reward"] is not None and (tag, r["prompt_id"], r["sample"]) not in excluded:
            out.setdefault(r["prompt_id"], []).append(r)
    return out


def draw(files: dict, prompts: list[str], excluded: set[tuple], rng: random.Random) -> list[dict]:
    """files: model -> seed -> (tag, rows). Per prompt a seed at which every model has an eligible answer, then
    one eligible sample per model."""
    pool = {m: {s: (tag, eligible(rows, tag, excluded)) for s, (tag, rows) in by.items()} for m, by in files.items()}
    picks = []
    for p in sorted(prompts):
        seeds = [s for s in SEEDS if all(pool[m][s][1].get(p) for m in pool)]
        if not seeds:
            raise SystemExit(f"{p}: no seed with an eligible answer for every model")
        s = rng.choice(seeds)
        for m in sorted(pool):
            tag, el = pool[m][s]
            r = rng.choice(sorted(el[p], key=lambda x: x["sample"]))
            picks.append({"prompt_id": p, "model": m, "train_seed": s, "tag": tag, "row": r})
    return picks


def build(picks: list[dict], prompts: dict, tag: str, rng: random.Random) -> tuple:
    """(records, rating order, key) in rating_set's record format; answer order random within a prompt."""
    run_id, recs, key, by = f"rating-{tag}", [], [], {}
    for k in picks:
        by.setdefault(k["prompt_id"], []).append(k)
    for p in sorted(by):
        for traj, k in enumerate(rng.sample(by[p], len(by[p]))):
            r = k["row"]
            recs.append({"run_id": run_id, "arm": rs.ARM, "prompt_id": p, "turn_index": 0, "trajectory": traj,
                         "state": "ok", "class": prompts[p]["class"], "messages": prompts[p]["prompt"],
                         "content": r["content"]})
            key.append({"prompt_id": p, "trajectory": traj, "model": k["model"], "train_seed": k["train_seed"],
                        "source_tag": k["tag"], "sample": r["sample"], "n_tokens": r["n_tokens"],
                        "truncated": False, "pplx_expected": r["reward"]})
    order = [[rs.ARM, r["prompt_id"], 0, r["trajectory"]] for r in recs]
    rng.shuffle(order)
    return recs, order, key


def load_files() -> tuple[dict, dict]:
    """model -> seed -> (tag, rows), and file -> sha16; every file judged with hand_score's 'dfm-scen' questions."""
    files, shas = {}, {}
    want = hand_score.sha(hand_score.QUESTIONS[DOC])
    for m, by in MODELS.items():
        for s, tag in by.items():
            f = HELDOUT / f"heldout-scen-{tag}.jsonl"
            ins = json.loads(f.with_suffix(".meta.json").read_text(encoding="utf-8"))["judge_instrument"]
            if ins["doc"] != DOC or ins["questions_sha"] != want:
                raise SystemExit(f"{f.name}: judged on {ins['doc']} / {ins['questions_sha']}, not {DOC} / {want}")
            files.setdefault(m, {})[s] = (tag, rs.load(f))
            shas[f.name] = sha16(f)
    return files, shas


def selftest() -> None:
    from lib.analysis import load_run
    cmap = json.loads(hand_score.CLASS_MAPS[DOC].read_text(encoding="utf-8"))["classes"]
    sections = json.loads(hand_score.QUESTIONS[DOC].read_text(encoding="utf-8"))["sections"]
    classes = [c for c in cmap if not c.startswith("DFM-")][:3]
    prompts = {f"{c}/0{i}": {"class": c, "prompt": [{"role": "user", "content": f"q {c} {i}"}]}
               for c in classes for i in (1, 2)}
    ids, code = sorted(prompts), {"base": "x0", "GRPO-DFM264": "x1", "length-aware": "x2"}

    def rows(m, s):
        return [{"tag": f"scen-{m}", "prompt_id": p, "sample": k, "n_tokens": 100 + k,
                 "state": "truncated" if (m == "GRPO-DFM264" and k == 3) else "ok",
                 "reward": None if (m == "GRPO-DFM264" and k == 3) else 0.5 + k / 10,
                 "content": f"answer {p} {code[m]} {s} {k}"} for p in ids for k in range(4)]
    tags = {m: {s: f"{code[m]}-s{s}" for s in SEEDS} for m in code}
    files = {m: {s: (tags[m][s], rows(m, s)) for s in SEEDS} for m in code}
    p0 = ids[0]       # no eligible length-aware answer at seed 42; elsewhere samples 0-1 excluded
    excluded = {(tags["length-aware"][42], p0, k) for k in range(4)}
    excluded |= {(tags[m][s], p, k) for m in code for s in SEEDS for p in ids[1:] for k in (0, 1)}
    picks = draw(files, ids, excluded, random.Random(7))
    assert len(picks) == 3 * len(ids)
    for p in ids:
        got = [k for k in picks if k["prompt_id"] == p]
        assert sorted(k["model"] for k in got) == sorted(code) and len({k["train_seed"] for k in got}) == 1
    assert all(k["train_seed"] != 42 for k in picks if k["prompt_id"] == p0)
    assert all((k["tag"], k["prompt_id"], k["row"]["sample"]) not in excluded for k in picks)
    assert all(k["row"]["state"] == "ok" for k in picks)        # GRPO's sample 3 is truncated: never drawn
    assert draw(files, ids, excluded, random.Random(7)) == picks
    try:
        draw(files, ids, excluded | {(tags["length-aware"][s], p0, k) for s in SEEDS for k in range(4)},
             random.Random(7))
        raise AssertionError("a prompt without an eligible seed must fail")
    except SystemExit:
        pass
    recs, order, key = build(picks, prompts, "t", random.Random(8))
    blob = json.dumps(recs)
    assert all(s not in blob for s in ("scen-", "reward", "model", "n_tokens", "train_seed", "source_tag", "pplx"))
    assert {k for r in recs for k in r} == {"run_id", "arm", "prompt_id", "turn_index", "trajectory", "state",
                                           "class", "messages", "content"}
    by_key = {(k["prompt_id"], k["trajectory"]): k for k in key}
    for r in recs:                      # the key points at the right answer
        k = by_key[r["prompt_id"], r["trajectory"]]
        assert r["content"] == f"answer {r['prompt_id']} {code[k['model']]} {k['train_seed']} {k['sample']}"
    assert sorted(map(tuple, order)) == sorted((rs.ARM, k["prompt_id"], 0, k["trajectory"]) for k in key)
    assert build(picks, prompts, "t", random.Random(8)) == (recs, order, key)
    assert build(picks, prompts, "t", random.Random(9))[1] != order or build(picks, prompts, "t", random.Random(10))[1] != order
    pk = {"pairs": {"a": {"prompt_id": "P/01", "grpo": {"tag": "g", "sample": 2}, "opp": {"tag": "b", "sample": 0}}}}
    assert in_pairs(pk) == {("g", "P/01", 2), ("b", "P/01", 0)}
    page = "## 1. P/01 (P): largest loss, gain -0.1\ntext ## 9. X/09 (X)\n## 2. Q/03 (Q): median\n"
    assert shown(page) == {(t, p, 0) for p in ("P/01", "Q/03") for t in SHOWN_TAGS}
    with tempfile.TemporaryDirectory() as d:
        out = rs.write(Path(d), "t", recs, order, key, {})
        loaded = {(r["arm"], r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in load_run(out["run"])}
        assert len(loaded) == len(recs)
        for k in json.loads(out["set"].read_text()):
            pre = hand_score.presets(loaded[tuple(k)], DOC, cmap)
            assert "A1" in pre and set(pre) & set(sections)
    print("selftest ok: one answer per model per prompt, one seed per prompt shared, exclusions and truncated never "
          "drawn, no eligible seed fails, deterministic, no labels in the rating file, key matches, shuffle seeded, "
          "pairs and page parsed, hand_score reads every record with dfm-scen presets incl. A1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.tag:
        raise SystemExit("--tag is required")
    prompts = {p["prompt_id"]: p for p in heldout_prompts(Path(a.split))}
    cmap = json.loads(hand_score.CLASS_MAPS[DOC].read_text(encoding="utf-8"))["classes"]
    sections = set(json.loads(hand_score.QUESTIONS[DOC].read_text(encoding="utf-8"))["sections"])
    if unrated := [p for p, x in prompts.items() if not set(cmap[x["class"]]) & sections]:
        raise SystemExit(f"prompts hand_score would skip: {unrated}")
    files, shas = load_files()
    pairs, page = in_pairs(json.loads(PAIRS.read_text(encoding="utf-8"))), shown(SHOWN.read_text(encoding="utf-8"))
    if len(page) != 10 * len(SHOWN_TAGS):
        raise SystemExit(f"expected 10 prompts on {SHOWN.name}, found {len(page) // len(SHOWN_TAGS)}")
    rng = random.Random(a.seed)
    picks = draw(files, list(prompts), pairs | page, rng)
    recs, order, key = build(picks, prompts, a.tag, rng)
    meta = {"tag": a.tag, "seed": a.seed, "doc": DOC, "models": MODELS, "source_sha16": shas,
            "pairs_sha16": sha16(PAIRS), "shown_sha16": sha16(SHOWN), "excluded": len(pairs | page),
            "plan": "vault decisions-log 2026-12-03, blind rating of the final models"}
    out = rs.write(rs.OUT, a.tag, recs, order, key, meta)
    drawn = {(k["source_tag"], k["prompt_id"], k["sample"]) for k in key}
    print(f"{len(recs)} answers to {len({k['prompt_id'] for k in key})} prompts; per model "
          f"{dict(Counter(k['model'] for k in key))}; truncated {sum(k['truncated'] for k in key)}; overlap with "
          f"human-study pairs {len(drawn & pairs)}, with the examples page {len(drawn & page)}; prompts per seed "
          f"{dict(sorted(Counter(k['train_seed'] for k in key if k['model'] == 'base').items()))}")
    for name, f in out.items():
        print(f"  {name}: {f}")


if __name__ == "__main__":
    main()
