"""Human study: draws the answer pairs for three Danish raters from the stored held-out answers (our 40 Danish
prompts). Every pair is GRPO-DFM264 (checkpoint 40) against base, SFT-DFM264 or DPO-DFM264 on the same prompt and
seed, the two answers closest in length (at most 20 % apart, no truncated answers). Per rater 6 pairs shared by all
and 14 own; no prompt twice for a rater; A/B side and order random. The page asks which answer is better.
Practice and pilot pairs: two base answers to a training prompt, so no study prompt is shown before the study. Writes data/human-study/: pairs-<rater>.json (what the
rater's page shows, no model names), key.json (which model wrote which answer), meta.json. Seeded; never overwrites.
Plan: decisions-log 2026-11-16.

    PYTHONPATH=. python experiments/human-study/build_pairs.py --selftest
    PYTHONPATH=. python experiments/human-study/build_pairs.py --dry-run
    PYTHONPATH=. python experiments/human-study/build_pairs.py
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))
sys.path.insert(0, str(HERE.parent / "reward"))
from train_d3 import load_run, usable_prompts  # noqa: E402

SEED = 20261117
RATERS = ("R1", "R2", "R3")
MAX_RATIO = 1.2
SHARED = {"base": 2, "sft": 2, "dpo": 2}
OWN = {"base": 5, "sft": 5, "dpo": 4}
N_PRACTICE, N_PILOT = 2, 10
SEEDS = (42, 43, 44)
TAGS = {"grpo": {42: "grpo264-ckpt40", 43: "grpo264-s43-ckpt40", 44: "grpo264-s44-ckpt40"},
        "base": {s: "base-521b40b3" for s in SEEDS},
        "sft": {s: f"sft264-s{s}" for s in SEEDS},
        "dpo": {s: f"dpo264-s{s}" for s in SEEDS}}
NAMES = {"grpo": "GRPO-DFM264", "base": "base Mimir v1.5", "sft": "SFT-DFM264", "dpo": "DPO-DFM264"}
HELD = paths.DATA / "grpo" / "heldout"
SPLIT = HERE.parent / "grpo" / "sets" / "run3-split.json"
CORPUS = paths.ROOT / "experiments" / "mimir" / "data" / "runs" / "mimir-corpus-20261011.jsonl"
OUT = paths.DATA / "human-study"
# strings that would tell a rater which model wrote an answer
FORBIDDEN = ("grpo", "sft264", "dpo264", "521b40b3", "ckpt", "heldout", "GRPO", "SFT-", "DPO-")


def sha16(x) -> str:
    data = x.read_bytes() if isinstance(x, Path) else json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()[:16]


def answers(tag: str) -> dict[str, list[dict]]:
    """prompt_id -> the file's untruncated, non-empty answers."""
    out = {}
    for line in (HELD / f"heldout-scen-{tag}.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["state"] == "ok" and r["content"].strip():
            out.setdefault(r["prompt_id"], []).append(r)
    return out


def closest(xs: list[dict], ys: list[dict], rng: random.Random, n_key: str = "n_tokens") -> tuple | None:
    """The (x, y, ratio) closest in length, at most MAX_RATIO apart; ties broken at random."""
    combos = [(x, y, max(x[n_key], y[n_key]) / max(min(x[n_key], y[n_key]), 1)) for x in xs for y in ys if x is not y]
    combos = [c for c in combos if c[2] <= MAX_RATIO]
    if not combos:
        return None
    best = min(c[2] for c in combos)
    return rng.choice([c for c in combos if c[2] == best])


def page_pair(pid: str, prompt: str, a: str, b: str) -> dict:
    return {"id": pid, "prompt": prompt, "a": a, "b": b}


def assign(eligible: dict, prompts: list[str], rng: random.Random) -> tuple[list, dict]:
    """Shared (prompt, opponent) slots, then each rater's own, round robin over raters. A (prompt, opponent)
    combination is used once in the whole study; no prompt twice for a rater; least-used prompts first."""
    for _ in range(2000):
        used, uses, ok = set(), Counter(), True
        seen = {r: set() for r in RATERS}

        def pick(opp, rater_sets):
            cands = [p for p in prompts if (p, opp) in eligible and (p, opp) not in used
                     and not any(p in seen[r] for r in rater_sets)]
            if not cands:
                return None
            low = min(uses[p] for p in cands)
            return rng.choice([p for p in cands if uses[p] == low])

        shared = []
        for opp in [o for o, k in SHARED.items() for _ in range(k)]:
            p = pick(opp, RATERS)
            if p is None:
                ok = False
                break
            used.add((p, opp)); uses[p] += 1; shared.append((p, opp))
            for r in RATERS:
                seen[r].add(p)
        own = {r: [] for r in RATERS}
        slots = {r: rng.sample([o for o, k in OWN.items() for _ in range(k)], sum(OWN.values())) for r in RATERS}
        for i in range(sum(OWN.values())):
            for r in RATERS:
                if not ok:
                    break
                p = pick(slots[r][i], (r,))
                if p is None:
                    ok = False
                    break
                used.add((p, slots[r][i])); uses[p] += 1; seen[r].add(p); own[r].append((p, slots[r][i]))
        if ok:
            return shared, own
    raise SystemExit("no assignment found in 2000 tries")


def build(seed: int = SEED) -> dict:
    rng = random.Random(seed)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    usable = usable_prompts(SPLIT.parent / split["add_prompts"])
    held = {p: usable[p] for p in split["held_out"]}
    ans = {m: {s: answers(t) for s, t in tags.items()} for m, tags in TAGS.items()}

    # every (prompt, opponent, seed) with a length-matched pair; drawn once here so the choice is fixed per seed
    match = {}
    for p in sorted(held):
        for opp in ("base", "sft", "dpo"):
            for s in SEEDS:
                c = closest(ans["grpo"][s].get(p, []), ans[opp][s].get(p, []), rng)
                if c:
                    match[(p, opp, s)] = c
    eligible = {(p, o) for p, o, _ in match}
    shared, own = assign(eligible, sorted(held), rng)

    seed_use = Counter()
    key_pairs, ids = {}, set()

    def new_id():
        while (i := f"p{rng.randrange(16 ** 5):05x}") in ids:
            pass
        ids.add(i)
        return i

    def make(p, opp, is_shared):
        seeds = [s for s in SEEDS if (p, opp, s) in match]
        low = min(seed_use[(opp, s)] for s in seeds)
        s = rng.choice([x for x in seeds if seed_use[(opp, x)] == low])
        seed_use[(opp, s)] += 1
        g, o, ratio = match[(p, opp, s)]
        pid = new_id()
        key_pairs[pid] = {"prompt_id": p, "class": held[p]["class"], "opponent": opp, "seed": s, "shared": is_shared,
                          "ratio": round(ratio, 4),
                          "grpo": {"tag": TAGS["grpo"][s], "sample": g["sample"], "n_tokens": g["n_tokens"],
                                   "content": g["content"]},
                          "opp": {"tag": TAGS[opp][s], "sample": o["sample"], "n_tokens": o["n_tokens"],
                                  "content": o["content"]}}
        return pid

    shared_ids = [make(p, o, True) for p, o in shared]
    own_ids = {r: [make(p, o, False) for p, o in own[r]] for r in RATERS}

    # practice and pilot: two base answers (corpus run, finished, turn 0) to a training prompt
    def prompt_of(p):
        return usable[p]["prompt"][-1]["content"]

    def side_pair(pid, p, x, y):
        a, b = (x, y) if rng.random() < 0.5 else (y, x)
        return page_pair(pid, prompt_of(p), a, b)

    corpus = {}
    for r in load_run(CORPUS):
        if (int(r["turn_index"]) == 0 and r["state"] == "ok" and r["finish_reason"] == "stop" and r["content"].strip()
                and r["prompt_id"] in split["train"] and r["prompt_id"] in usable):
            corpus.setdefault(r["prompt_id"], []).append({**r, "n_words": len(r["content"].split())})
    extra = []
    for p in rng.sample(sorted(corpus), len(corpus)):
        c = closest(corpus[p], corpus[p], rng, "n_words")
        if c and len(extra) < N_PRACTICE + N_PILOT:
            extra.append((p, c))
    practice = [side_pair(f"x{i + 1}", p, c[0]["content"], c[1]["content"]) for i, (p, c) in enumerate(extra[:N_PRACTICE])]
    pilot = [side_pair(f"t{i + 1:02d}", p, c[0]["content"], c[1]["content"]) for i, (p, c) in enumerate(extra[N_PRACTICE:])]

    pages, key_raters = {}, {}
    for r in RATERS:
        order = rng.sample(shared_ids + own_ids[r], len(shared_ids) + len(own_ids[r]))
        rows, krows = [], []
        for pos, pid in enumerate(order):
            k = key_pairs[pid]
            grpo_side = rng.choice("AB")
            a, b = (k["grpo"]["content"], k["opp"]["content"]) if grpo_side == "A" else (k["opp"]["content"], k["grpo"]["content"])
            rows.append(page_pair(pid, prompt_of(k["prompt_id"]), a, b))
            krows.append({"id": pid, "position": pos + 1, "grpo_side": grpo_side})
        pages[r] = {"rater": r, "practice": practice, "pairs": rows}
        key_raters[r] = krows
    pages["pilot"] = {"rater": "pilot", "practice": practice, "pairs": pilot}
    for v in pages.values():
        v["rater_sha"] = sha16({k: v[k] for k in ("rater", "practice", "pairs")})
    set_sha = sha16({r: pages[r]["rater_sha"] for r in RATERS})
    for v in pages.values():
        v["set_sha"] = set_sha
    key = {"set_sha": set_sha, "seed": seed, "names": NAMES, "pairs": key_pairs, "raters": key_raters,
           "practice_prompts": [p for p, _ in extra[:N_PRACTICE]], "pilot_prompts": [p for p, _ in extra[N_PRACTICE:]]}
    return {"pages": pages, "key": key, "held": sorted(held)}


def check(res: dict) -> list[str]:
    """The selftest's assertions on a built set; returns a short report."""
    key, pages, held = res["key"], res["pages"], set(res["held"])
    kp = key["pairs"]
    out = []
    shared = {pid for pid, k in kp.items() if k["shared"]}
    for r in RATERS:
        ids = [x["id"] for x in pages[r]["pairs"]]
        assert len(ids) == len(set(ids)) == sum(SHARED.values()) + sum(OWN.values()), r
        assert shared <= set(ids), f"{r} misses a shared pair"
        c = Counter(kp[i]["opponent"] for i in ids if not kp[i]["shared"])
        assert dict(c) == OWN, (r, c)
        prompts = [kp[i]["prompt_id"] for i in ids]
        assert len(prompts) == len(set(prompts)), f"{r} sees a prompt twice"
        for row, krow in zip(pages[r]["pairs"], key["raters"][r]):
            k = kp[row["id"]]
            g, o = (row["a"], row["b"]) if krow["grpo_side"] == "A" else (row["b"], row["a"])
            assert g == k["grpo"]["content"] and o == k["opp"]["content"], "side mapping"
    assert Counter(k["opponent"] for k in kp.values() if k["shared"]) == Counter(SHARED)
    combos = [(k["prompt_id"], k["opponent"]) for k in kp.values()]
    assert len(combos) == len(set(combos)), "a (prompt, opponent) twice"
    assert all(k["ratio"] <= MAX_RATIO for k in kp.values())
    assert all(k["prompt_id"] in held for k in kp.values())
    extra = key["practice_prompts"] + key["pilot_prompts"]
    assert len(extra) == len(set(extra)) == N_PRACTICE + N_PILOT and not set(extra) & held, "practice/pilot prompts"
    for r, v in pages.items():
        dump = json.dumps({k: v[k] for k in ("rater", "practice", "pairs")}, ensure_ascii=False)
        meta_only = json.dumps([x["id"] for x in v["pairs"] + v["practice"]])
        assert not any(f in meta_only for f in FORBIDDEN), f"{r}: a model name in the page data"
        assert not any(t in dump for t in ("grpo264", "sft264", "dpo264", "521b40b3", "ckpt40")), f"{r}: a run tag"
        assert all(set(x) == {"id", "prompt", "a", "b"} for x in v["pairs"] + v["practice"]), f"{r}: unexpected fields"
    n = len(kp)
    out.append(f"{n} distinct pairs: " + ", ".join(f"{o} {sum(1 for k in kp.values() if k['opponent'] == o)}"
                                                    for o in ("base", "sft", "dpo")))
    out.append("seeds per opponent: " + "; ".join(
        f"{o} " + "/".join(str(sum(1 for k in kp.values() if k['opponent'] == o and k['seed'] == s)) for s in SEEDS)
        for o in ("base", "sft", "dpo")))
    rs = sorted(k["ratio"] for k in kp.values())
    out.append(f"length ratio median {rs[len(rs) // 2]:.3f}, max {rs[-1]:.3f}; prompts used "
               f"{len({k['prompt_id'] for k in kp.values()})} of {len(held)}")
    out.append(f"GRPO on side A: " + ", ".join(f"{r} {sum(x['grpo_side'] == 'A' for x in key['raters'][r])}/20"
                                               for r in RATERS))
    return out


def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="build and check, write nothing")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (a test copy elsewhere)")
    args = ap.parse_args()
    out = args.out
    res = build()
    report = check(res)
    if args.selftest:
        again = build()
        assert json.dumps(again, sort_keys=True) == json.dumps(res, sort_keys=True), "not deterministic"
        other = build(SEED + 1)
        assert other["key"]["set_sha"] != res["key"]["set_sha"]
        print("selftest ok: counts per rater and opponent, shared pairs in every rater's set, no prompt twice per rater, "
              "each (prompt, opponent) once, length ratio <= 1.2, no truncated answers, side mapping, no model names "
              "in the page data, practice/pilot prompts outside the 40, deterministic")
    for line in report:
        print("  " + line)
    if args.selftest or args.dry_run:
        return
    if (out / "key.json").exists():
        raise SystemExit(f"{out / 'key.json'} exists; the set is drawn once (append-only)")
    out.mkdir(parents=True, exist_ok=True)
    for r, v in res["pages"].items():
        (out / f"pairs-{r}.json").write_text(json.dumps(v, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "key.json").write_text(json.dumps(res["key"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = {t: sha16(HELD / f"heldout-scen-{t}.jsonl") for tags in TAGS.values() for t in tags.values()}
    meta = {"created": datetime.now(timezone.utc).isoformat(), "code_commit": git_sha(), "seed": SEED,
            "set_sha": res["key"]["set_sha"], "max_ratio": MAX_RATIO, "shared": SHARED, "own": OWN,
            "sources": src, "split": {"file": SPLIT.name, "sha16": sha16(SPLIT)},
            "corpus": {"file": CORPUS.name, "sha16": sha16(CORPUS)}, "report": report}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: pairs-R1/R2/R3/pilot.json, key.json, meta.json (set {res['key']['set_sha']})")


if __name__ == "__main__":
    main()
