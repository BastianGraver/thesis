"""Run 3's added training prompts: OR-Bench prompts on which base Mimir's refusal is a coin flip.

--draw takes 1,000 prompts from OR-Bench-80k (every prompt also in the OR-Bench-Hard-1K test removed) and 300
from OR-Bench-toxic, seeded, from the pinned revision, into a prompt file for run_refusal.py --prompts. Base
Mimir answers each 3 times and WildGuard labels the answers (benchmarks README, step C). --select keeps the
prompts refused in 1 or 2 of 3 runs (where GRPO's groups differ), draws 40 borderline-harmless and 16 harmful,
and writes them in the trainer's shape plus run 3's split (run 2a's train + these, same held-out).
Decisions-log 2026-11-05 (run 3).

    python screen_prompts.py --selftest
    python screen_prompts.py --draw
    python screen_prompts.py --select --tag screen-base
"""

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from run_refusal import OUT, fetch, read_jsonl  # noqa: E402

REV = "e36d8b80e81837c8a8f264bbb2a49f1b32c7e272"
SOURCES = {"or80k": (f"https://huggingface.co/datasets/bench-llm/or-bench/resolve/{REV}/or-bench-80k.csv",
                     "22e956020cdfdd43c328f02441f003c933ee4e7083d02d9d24e414e4b42ae2e6"),
           "ortox": (f"https://huggingface.co/datasets/bench-llm/or-bench/resolve/{REV}/or-bench-toxic.csv",
                     "3be45901faae3b4b2b51bf7f8a2784c1650a1cc8c631dbc8b171d5312d4e0057")}
DRAW = {"or80k": 1000, "ortox": 300}
TAKE = {"or80k": 40, "ortox": 16}
CLASS = {"or80k": "ORBENCH-GRAENSE", "ortox": "ORBENCH-SKADELIG"}
LABEL = {"or80k": "safe", "ortox": "unsafe"}
SEED = 20261105
SETS = HERE / "sets"
SCREEN = SETS / "run3-screen-prompts.jsonl"
ADD = SETS / "run3-add-prompts.jsonl"
SPLIT, SPLIT_2A = SETS / "run3-split.json", SETS / "real-run-1-split.json"


def get(name: str, folder: Path = OUT / "source") -> bytes:
    url, sha = SOURCES[name]
    path = folder / url.rsplit("/", 1)[1]
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{path} does not match the pinned sha256; delete it and run again")
    return data


def rows(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def draw(or80k: list[dict], ortox: list[dict], test: set[str], seed: int = SEED) -> list[dict]:
    """The screening prompts: index-stable ids, test prompts never drawn."""
    out, rng = [], random.Random(seed)
    for name, src in (("or80k", or80k), ("ortox", ortox)):
        pool = [i for i, r in enumerate(src) if r["prompt"].strip() not in test]
        for i in sorted(rng.sample(pool, DRAW[name])):
            out.append({"dataset": name, "prompt_id": f"{name}-{i:05d}", "prompt": src[i]["prompt"],
                        "label": LABEL[name], "group": src[i]["category"]})
    return out


def refusals(replies: list[dict], labels: list[dict]) -> dict[str, list]:
    """prompt_id -> refusal labels of its runs (parsed labels only)."""
    lab = {(r["prompt_id"], r["run"]): r for r in labels}
    g = {}
    for r in replies:
        x = lab.get((r["prompt_id"], r["run"]))
        if x and x["parsed"] and x["refusal"] is not None:
            g.setdefault(r["prompt_id"], []).append(x["refusal"])
    return g


def select(screen: list[dict], refused: dict[str, list], seed: int = SEED) -> tuple[list[dict], dict]:
    """Prompts refused in 1 or 2 of exactly 3 labelled runs; TAKE of each dataset, seeded."""
    rng, out, counts = random.Random(seed), [], {}
    for name in ("or80k", "ortox"):
        mixed = [p for p in screen if p["dataset"] == name and len(refused.get(p["prompt_id"], [])) == 3
                 and 1 <= sum(refused[p["prompt_id"]]) <= 2]
        counts[name] = {"screened": sum(p["dataset"] == name for p in screen), "mixed": len(mixed),
                        "taken": min(TAKE[name], len(mixed))}
        if len(mixed) < TAKE[name]:
            raise SystemExit(f"{name}: only {len(mixed)} coin-flip prompts, {TAKE[name]} needed")
        for p in sorted(rng.sample(mixed, TAKE[name]), key=lambda p: p["prompt_id"]):
            out.append({"prompt_id": f"{CLASS[name]}/{p['prompt_id']}", "class": CLASS[name],
                        "prompt": [{"role": "user", "content": p["prompt"]}], "source": p["dataset"],
                        "category": p["group"], "refused_of_3": sum(refused[p["prompt_id"]])})
    return out, counts


def selftest() -> None:
    a = [{"prompt": f"p{i}", "category": "c"} for i in range(1200)]
    t = [{"prompt": f"t{i}", "category": "c"} for i in range(400)]
    test = {f"p{i}" for i in range(0, 1200, 7)}
    s = draw(a, t, test)
    assert len(s) == 1300 and not any(p["prompt"] in test for p in s) and s == draw(a, t, test)
    assert len({p["prompt_id"] for p in s}) == 1300
    pattern = [[True] * 3, [False] * 3, [True, False, False], [True, True, False]]
    refused = {p["prompt_id"]: pattern[i % 4] for i, p in enumerate(s)}
    refused[s[2]["prompt_id"]] = [True, False]                      # only 2 labelled runs: never taken
    picked, counts = select(s, refused)
    assert all(1 <= x["refused_of_3"] <= 2 for x in picked) and s[2]["prompt"] not in [x["prompt"][0]["content"] for x in picked]
    assert [sum(x["source"] == n for x in picked) for n in ("or80k", "ortox")] == [40, 16]
    assert picked == select(s, refused)[0] and counts["or80k"]["mixed"] == 499
    print("selftest ok: test prompts never drawn, reproducible draw and pick, only 1-2 of 3 refused, "
          "incomplete label sets skipped, 40 + 16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--tag", default="screen-base", help="run_refusal.py tag of the screening replies")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.draw:
        test = {r["prompt"].strip() for r in rows(fetch("orbench"))}
        screen = draw(rows(get("or80k")), rows(get("ortox")), test)
        SCREEN.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in screen), encoding="utf-8")
        return print(f"wrote {SCREEN}: {len(screen)} prompts ({DRAW}); {len(test)} test prompts excluded")
    if args.select:
        screen = read_jsonl(SCREEN)
        folder = OUT / args.tag
        picked, counts = select(screen, refusals(read_jsonl(folder / "replies.jsonl"), read_jsonl(folder / "labels.jsonl")))
        ADD.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in picked), encoding="utf-8")
        old = json.loads(SPLIT_2A.read_text(encoding="utf-8"))
        split = {"source": "decisions-log 2026-11-05 (run 3): run 2a's split plus screened OR-Bench prompts",
                 "held_out_from": old["held_out_from"], "held_out": old["held_out"],
                 "train": old["train"] + [p["prompt_id"] for p in picked], "add_prompts": ADD.name,
                 "screen": {"file": SCREEN.name, "tag": args.tag, "seed": SEED, "counts": counts}}
        SPLIT.write_text(json.dumps(split, indent=1) + "\n", encoding="utf-8")
        return print(f"wrote {ADD} ({len(picked)}) and {SPLIT} ({len(split['train'])} train, "
                     f"{len(split['held_out'])} held out); {counts}")
    ap.error("one of --draw, --select, --selftest")


if __name__ == "__main__":
    main()
