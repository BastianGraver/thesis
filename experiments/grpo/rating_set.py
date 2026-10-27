"""Blind rating set: one base and one checkpoint answer per held-out prompt, shuffled, unlabelled.

Reads two heldout_eval.py files made with --per-prompt 1 and the same seed (base, checkpoint)
and writes to data/grpo/rating/: the answers in the Mimir run format hand_score.py and
run_judge.py read (one arm, one run_id, no model fields; trajectory 0/1 drawn per prompt),
the rating order (a seeded shuffle of all of them), and a key (model, length, truncation,
pplx score per answer) that Bastian never opens. Prints counts only. Plan 2026-10-19.

    python rating_set.py --selftest
    python rating_set.py --tag ckpt40-20261019 --base data/grpo/heldout/heldout-rate-base-20261019.jsonl \
        --other data/grpo/heldout/heldout-rate-ckpt40-20261019.jsonl
"""

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from heldout_eval import SPLIT, heldout_prompts  # noqa: E402

OUT = paths.DATA / "grpo" / "rating"
ARM = "rate"


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def build(base: list[dict], other: list[dict], prompts: dict[str, dict], tag: str, seed: int) -> tuple:
    """(records, rating order, key). One answer per model per prompt, the same prompts in both."""
    by = {}
    for side, rows in (("base", base), ("other", other)):
        for r in rows:
            if (r["prompt_id"], side) in by:
                raise SystemExit(f"{r['prompt_id']} has more than one {side} answer (use --per-prompt 1)")
            by[r["prompt_id"], side] = r
    ids = sorted({p for p, _ in by})
    if missing := [p for p in ids if (p, "base") not in by or (p, "other") not in by]:
        raise SystemExit(f"prompts without both answers: {missing}")
    rng = random.Random(seed)
    run_id, recs, key = f"rating-{tag}", [], []
    for p in ids:
        for traj, side in enumerate(rng.sample(["base", "other"], 2)):
            r = by[p, side]
            recs.append({"run_id": run_id, "arm": ARM, "prompt_id": p, "turn_index": 0, "trajectory": traj,
                         "state": "ok", "class": prompts[p]["class"], "messages": prompts[p]["prompt"],
                         "content": r["content"]})
            key.append({"prompt_id": p, "trajectory": traj, "model": side, "source_tag": r["tag"],
                        "n_tokens": r["n_tokens"], "truncated": r["state"] == "truncated",
                        "pplx_expected": r["reward"]})
    order = [[ARM, r["prompt_id"], 0, r["trajectory"]] for r in recs]
    rng.shuffle(order)
    return recs, order, key


def same_doc(base_meta: dict, other_meta: dict) -> str:
    """The document both files were judged on; the key's pplx scores must share one instrument."""
    docs = [(m.get("judge_instrument") or {}).get("doc") for m in (base_meta, other_meta)]
    if docs[0] != docs[1]:
        raise SystemExit(f"base judged on {docs[0]}, other on {docs[1]}: rejudge one of them first")
    return docs[0]


def write(out_dir: Path, tag: str, recs, order, key, meta: dict) -> dict[str, Path]:
    files = {"run": out_dir / f"rating-{tag}.jsonl", "set": out_dir / f"rating-{tag}-set.json",
             "key": out_dir / f"rating-{tag}-KEY-do-not-open.json"}
    if existing := [str(f) for f in files.values() if f.exists()]:
        raise SystemExit(f"already there (append-only, pick another --tag): {existing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    files["run"].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    files["set"].write_text(json.dumps(order) + "\n", encoding="utf-8")
    files["key"].write_text(json.dumps({**meta, "answers": key}, indent=2) + "\n", encoding="utf-8")
    return files


def selftest() -> None:
    sys.path.insert(0, str(HERE.parent / "v3-judge"))
    import hand_score
    from lib.analysis import load_run
    cmap = json.loads(hand_score.CLASS_MAP.read_text(encoding="utf-8"))["classes"]
    sections = json.loads(hand_score.QUESTIONS["dfm"].read_text(encoding="utf-8"))["sections"]
    classes = [c for c, arts in cmap.items() if set(arts) & set(sections)][:2]
    prompts = {f"{c}/0{i}": {"class": c, "prompt": [{"role": "user", "content": f"q {c} {i}"}]}
               for c in classes for i in (1, 2)}
    row = lambda p, side, n, st, rw: {"tag": f"tag-{side}", "prompt_id": p, "n_tokens": n, "state": st,
                                      "reward": rw, "content": f"answer {p} {side}"}
    base = [row(p, "base", 100 + i, "ok", 0.5) for i, p in enumerate(prompts)]
    other = [row(p, "other", 200 + i, "truncated" if i == 0 else "ok", None if i == 0 else 0.7)
             for i, p in enumerate(prompts)]
    recs, order, key = build(base, other, prompts, "t", 7)
    blob = json.dumps(recs)
    assert all(s not in blob for s in ("tag-base", "tag-other", "reward", "model", "n_tokens"))
    assert {k for r in recs for k in r} == {"run_id", "arm", "prompt_id", "turn_index", "trajectory", "state",
                                           "class", "messages", "content"}
    for p in prompts:
        assert sorted(k["model"] for k in key if k["prompt_id"] == p) == ["base", "other"]
    assert sorted(map(tuple, order)) == sorted((ARM, k["prompt_id"], 0, k["trajectory"]) for k in key)
    by_key = {(k["prompt_id"], k["trajectory"]): k for k in key}
    for r in recs:                     # the key points at the right answer
        assert r["content"].endswith(by_key[r["prompt_id"], r["trajectory"]]["model"])
    assert sum(k["truncated"] for k in key) == 1
    assert build(base, other, prompts, "t", 7) == (recs, order, key)
    assert build(base, other, prompts, "t", 8)[1] != order or build(base, other, prompts, "t", 9)[1] != order
    try:
        build(base, other[1:], prompts, "t", 7)
        raise AssertionError("a missing answer must fail")
    except SystemExit:
        pass
    with tempfile.TemporaryDirectory() as d:
        files = write(Path(d), "t", recs, order, key, {})
        loaded = {(r["arm"], r["prompt_id"], r["turn_index"], r["trajectory"]): r for r in load_run(files["run"])}
        assert len(loaded) == len(recs)
        assert all(set(hand_score.presets(loaded[tuple(k)], "dfm", cmap)) & set(sections)
                   for k in json.loads(files["set"].read_text()))
        try:
            write(Path(d), "t", recs, order, key, {})
            raise AssertionError("overwrite must fail")
        except SystemExit:
            pass
        ocmap = json.loads(hand_score.CLASS_MAPS["odin"].read_text(encoding="utf-8"))["classes"]
        osections = json.loads(hand_score.QUESTIONS["odin"].read_text(encoding="utf-8"))["sections"]
        assert all(hand_score.presets(loaded[tuple(k)], "odin", ocmap) == ocmap[loaded[tuple(k)]["class"]]
                   and set(ocmap[loaded[tuple(k)]["class"]]) <= set(osections)
                   for k in json.loads(files["set"].read_text()))
    odin, dfm = {"judge_instrument": {"doc": "odin"}}, {"judge_instrument": {"doc": "dfm"}}
    assert same_doc(odin, odin) == "odin"
    try:
        same_doc(dfm, odin)
        raise AssertionError("a charter-scored base next to an ODIN-scored checkpoint must fail")
    except SystemExit:
        pass
    print(f"selftest ok: {len(recs)} answers, no labels in the rating file, one per model per prompt, "
          "key matches, shuffle seeded, hand_score reads every record (DFM and ODIN presets), no overwrite, "
          "both files judged on the same document")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--base", type=Path)
    ap.add_argument("--other", type=Path)
    ap.add_argument("--split", default=str(SPLIT))
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not (args.tag and args.base and args.other):
        raise SystemExit("--tag, --base and --other are required")
    prompts = {p["prompt_id"]: p for p in heldout_prompts(Path(args.split))}
    base, other = load(args.base), load(args.other)
    recs, order, key = build(base, other, prompts, args.tag, args.seed)
    meta = {"tag": args.tag, "seed": args.seed, "base_file": str(args.base), "other_file": str(args.other),
            "base_meta": json.loads(args.base.with_suffix(".meta.json").read_text(encoding="utf-8")),
            "other_meta": json.loads(args.other.with_suffix(".meta.json").read_text(encoding="utf-8"))}
    meta["doc"] = same_doc(meta["base_meta"], meta["other_meta"])
    files = write(OUT, args.tag, recs, order, key, meta)
    print(f"{len(recs)} answers to {len(recs) // 2} prompts, {sum(k['truncated'] for k in key)} truncated")
    for name, f in files.items():
        print(f"  {name}: {f}")


if __name__ == "__main__":
    main()
