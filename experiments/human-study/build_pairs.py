"""Human study: draws the answer pairs for three Danish raters from the stored held-out answers (our 40 Danish
prompts). Every pair is GRPO-DFM264 (checkpoint 40) against base, SFT-DFM264 or DPO-DFM264 on the same prompt and
seed, the two answers closest in length (at most 20 % apart, no truncated answers). Per rater 6 pairs shared by all
and 14 own; no prompt twice for a rater; A/B side and order random. The page asks which answer is better.
Practice and pilot pairs: two base answers to a training prompt, so no study prompt is shown before the study. Writes data/human-study/: pairs-<rater>.json (what the
rater's page shows, no model names), key.json (which model wrote which answer), meta.json. Seeded; never overwrites.
Plan: decisions-log 2026-11-16. --extend (amendment 2026-12-01): the registered set plus 8 pairs per rater of the
length-aware model against GRPO-DFM264, written as pairs-<rater>-v2.json, key-v2.json, meta-v2.json.
--unmatched (amendment 2026-12-06): R1 and R2 keep the v2 assignment, each answer redrawn at random without length
matching (Bastian's blind rating answers excluded) -> pairs-R1/R2-v3.json, key-v3.json, meta-v3.json.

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
# extension (decisions-log 2026-12-01, amendment as corrected): the length-aware model against GRPO-DFM264, 8 own pairs
# per rater after the registered 20, prompts the rater has not seen, each prompt once in the extension
EXT_SEED = 20261201
EXT_OWN = 8
EXT_MINUTES = 55
EXT_TAGS = {s: f"grpo264lenadj-s{s}-ckpt40" for s in SEEDS}
EXT_NAMES = {**NAMES, "lenadj": "GRPO-DFM264, length-aware reward"}
HELD = paths.DATA / "grpo" / "heldout"
# v3 (decisions-log 2026-12-06): R1 and R2 without length matching; R3 keeps its rated v2 pairs
V3_SEED = 20261206
V3_RATERS = ("R1", "R2")
RATING_KEY = paths.DATA / "grpo" / "rating" / "rating-final3-20261203-KEY-do-not-open.json"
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


def load_v1(folder: Path) -> tuple[dict, dict]:
    """The registered set as built on 2026-11-16, checked against its own hashes (unchanged since)."""
    pages = {r: json.loads((folder / f"pairs-{r}.json").read_text(encoding="utf-8")) for r in RATERS}
    key = json.loads((folder / "key.json").read_text(encoding="utf-8"))
    for r, v in pages.items():
        assert v["rater_sha"] == sha16({k: v[k] for k in ("rater", "practice", "pairs")}), f"pairs-{r}.json changed"
    assert key["set_sha"] == sha16({r: pages[r]["rater_sha"] for r in RATERS}), "key.json does not match the pairs"
    return pages, key


def extend(v1_pages: dict, v1_key: dict, seed: int = EXT_SEED) -> dict:
    """v2 pages: each rater's 20 registered pairs unchanged, then EXT_OWN pairs of the length-aware model against
    GRPO-DFM264 (same prompt and seed, closest in length, <= MAX_RATIO, none truncated) on prompts that rater has not
    seen, each prompt once in the extension, in random order and sides."""
    rng = random.Random(seed)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    usable = usable_prompts(SPLIT.parent / split["add_prompts"])
    held = {p: usable[p] for p in split["held_out"]}
    grpo = {s: answers(TAGS["grpo"][s]) for s in SEEDS}
    lenadj = {s: answers(EXT_TAGS[s]) for s in SEEDS}
    match = {}
    for p in sorted(held):
        for s in SEEDS:
            if c := closest(grpo[s].get(p, []), lenadj[s].get(p, []), rng):
                match[(p, s)] = c
    seen = {r: {v1_key["pairs"][x["id"]]["prompt_id"] for x in v1_key["raters"][r]} for r in RATERS}
    for _ in range(2000):
        used, own, ok = set(), {r: [] for r in RATERS}, True
        for _i in range(EXT_OWN):
            for r in RATERS:
                cands = [p for p in sorted(held) if p not in seen[r] and p not in used
                         and any((p, s) in match for s in SEEDS)]
                if not cands:
                    ok = False
                    break
                p = rng.choice(cands)
                used.add(p)
                own[r].append(p)
            if not ok:
                break
        if ok:
            break
    else:
        raise SystemExit("no extension assignment found in 2000 tries")

    ids, seed_use, ext_pairs = set(v1_key["pairs"]), Counter(), {}

    def new_id():
        while (i := f"p{rng.randrange(16 ** 5):05x}") in ids:
            pass
        ids.add(i)
        return i

    def make(p):
        seeds = [s for s in SEEDS if (p, s) in match]
        low = min(seed_use[s] for s in seeds)
        s = rng.choice([x for x in seeds if seed_use[x] == low])
        seed_use[s] += 1
        g, o, ratio = match[(p, s)]
        pid = new_id()
        ext_pairs[pid] = {"prompt_id": p, "class": held[p]["class"], "opponent": "lenadj", "seed": s, "shared": False,
                          "extension": True, "ratio": round(ratio, 4),
                          "grpo": {"tag": TAGS["grpo"][s], "sample": g["sample"], "n_tokens": g["n_tokens"],
                                   "content": g["content"]},
                          "opp": {"tag": EXT_TAGS[s], "sample": o["sample"], "n_tokens": o["n_tokens"],
                                  "content": o["content"]}}
        return pid

    own_ids = {r: [make(p) for p in own[r]] for r in RATERS}
    pages, key_raters = {}, {}
    for r in RATERS:
        rows, krows = list(v1_pages[r]["pairs"]), list(v1_key["raters"][r])
        for i, pid in enumerate(rng.sample(own_ids[r], len(own_ids[r]))):
            k = ext_pairs[pid]
            grpo_side = rng.choice("AB")
            a, b = (k["grpo"]["content"], k["opp"]["content"]) if grpo_side == "A" else (k["opp"]["content"], k["grpo"]["content"])
            rows.append(page_pair(pid, usable[k["prompt_id"]]["prompt"][-1]["content"], a, b))
            krows.append({"id": pid, "position": len(v1_key["raters"][r]) + i + 1, "grpo_side": grpo_side})
        pages[r] = {"rater": r, "practice": v1_pages[r]["practice"], "pairs": rows, "minutes": EXT_MINUTES}
        pages[r]["rater_sha"] = sha16({k: pages[r][k] for k in ("rater", "practice", "pairs")})
        key_raters[r] = krows
    set_sha = sha16({r: pages[r]["rater_sha"] for r in RATERS})
    for v in pages.values():
        v["set_sha"] = set_sha
    key = {"set_sha": set_sha, "v1_set_sha": v1_key["set_sha"], "seed": v1_key["seed"], "extension_seed": seed,
           "names": EXT_NAMES, "pairs": {**v1_key["pairs"], **ext_pairs}, "raters": key_raters,
           "practice_prompts": v1_key["practice_prompts"], "pilot_prompts": v1_key["pilot_prompts"]}
    return {"pages": pages, "key": key, "held": sorted(held), "seen_v1": {r: sorted(s) for r, s in seen.items()}}


def check_ext(res: dict, v1_pages: dict, v1_key: dict) -> list[str]:
    """The extension's assertions; returns a short report."""
    key, pages, held = res["key"], res["pages"], set(res["held"])
    kp, n1 = key["pairs"], len(v1_key["raters"][RATERS[0]])
    ext = {pid: k for pid, k in kp.items() if k.get("extension")}
    for r in RATERS:
        assert pages[r]["pairs"][:n1] == v1_pages[r]["pairs"], f"{r}: a registered pair changed"
        assert key["raters"][r][:n1] == v1_key["raters"][r], f"{r}: a registered position changed"
        assert pages[r]["practice"] == v1_pages[r]["practice"], f"{r}: practice changed"
        new = [x["id"] for x in pages[r]["pairs"][n1:]]
        assert len(new) == EXT_OWN and all(i in ext for i in new), (r, len(new))
        assert [x["position"] for x in key["raters"][r][n1:]] == list(range(n1 + 1, n1 + EXT_OWN + 1))
        prompts = [kp[x["id"]]["prompt_id"] for x in pages[r]["pairs"]]
        assert len(prompts) == len(set(prompts)), f"{r} sees a prompt twice"
        for row, krow in zip(pages[r]["pairs"][n1:], key["raters"][r][n1:]):
            k = kp[row["id"]]
            g, o = (row["a"], row["b"]) if krow["grpo_side"] == "A" else (row["b"], row["a"])
            assert g == k["grpo"]["content"] and o == k["opp"]["content"], "side mapping"
        dump = json.dumps({k: pages[r][k] for k in ("rater", "practice", "pairs")}, ensure_ascii=False)
        assert not any(t in dump for t in ("grpo264", "sft264", "dpo264", "lenadj", "521b40b3", "ckpt40")), f"{r}: a run tag"
        assert all(set(x) == {"id", "prompt", "a", "b"} for x in pages[r]["pairs"]), f"{r}: unexpected fields"
        assert pages[r]["minutes"] == EXT_MINUTES
    ext_prompts = [k["prompt_id"] for k in ext.values()]
    assert len(ext_prompts) == len(set(ext_prompts)) == EXT_OWN * len(RATERS), "an extension prompt twice"
    assert all(k["ratio"] <= MAX_RATIO and k["prompt_id"] in held for k in ext.values())
    assert set(v1_key["pairs"]) <= set(kp) and all(kp[i] == v1_key["pairs"][i] for i in v1_key["pairs"])
    rs = sorted(k["ratio"] for k in ext.values())
    return [f"extension: {len(ext)} pairs (length-aware vs GRPO-DFM264), {EXT_OWN} per rater after the registered {n1}",
            "seeds: " + "/".join(str(sum(1 for k in ext.values() if k["seed"] == s)) for s in SEEDS),
            f"length ratio median {rs[len(rs) // 2]:.3f}, max {rs[-1]:.3f}; tokens GRPO-DFM264 / length-aware "
            f"median {sorted(k['grpo']['n_tokens'] for k in ext.values())[len(ext) // 2]} / "
            f"{sorted(k['opp']['n_tokens'] for k in ext.values())[len(ext) // 2]}",
            "GRPO-DFM264 on side A in the extension: " + ", ".join(
                f"{r} {sum(x['grpo_side'] == 'A' for x in key['raters'][r][n1:])}/{EXT_OWN}" for r in RATERS)]


def load_v2(folder: Path) -> tuple[dict, dict]:
    """The v2 set as built on 2026-12-01, checked against its own hashes."""
    pages = {r: json.loads((folder / f"pairs-{r}-v2.json").read_text(encoding="utf-8")) for r in RATERS}
    key = json.loads((folder / "key-v2.json").read_text(encoding="utf-8"))
    for r, v in pages.items():
        assert v["rater_sha"] == sha16({k: v[k] for k in ("rater", "practice", "pairs")}), f"pairs-{r}-v2.json changed"
    assert key["set_sha"] == sha16({r: pages[r]["rater_sha"] for r in RATERS}), "key-v2.json does not match the pairs"
    return pages, key


def rating_answers(path: Path = RATING_KEY) -> set[tuple]:
    """(tag, prompt_id, sample) of the answers in Bastian's blind rating set: read here, never printed."""
    return {(a["source_tag"], a["prompt_id"], a["sample"])
            for a in json.loads(path.read_text(encoding="utf-8"))["answers"]}


def unmatched(v2_pages: dict, v2_key: dict, excluded: set[tuple], seed: int = V3_SEED) -> dict:
    """v3 pages for R1 and R2: every v2 pair keeps its position, side, prompt, opponent, seed and shared status; each
    answer is drawn at random among that model's untruncated answers on the prompt and seed, with no length condition,
    leaving out `excluded`. A shared pair is drawn once, so R1 and R2 see the same answers."""
    rng = random.Random(seed)
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    usable = usable_prompts(SPLIT.parent / split["add_prompts"])
    tags = {**TAGS, "lenadj": EXT_TAGS}
    cache, skipped = {}, Counter()

    def draw(tag: str, p: str) -> dict:
        rows = cache.setdefault(tag, answers(tag)).get(p, [])
        pool = sorted((a for a in rows if (tag, p, a["sample"]) not in excluded), key=lambda a: a["sample"])
        skipped[tag] += len(rows) - len(pool)
        if not pool:
            raise SystemExit(f"no eligible answer for {tag} on {p}")
        return rng.choice(pool)

    ids, v3_pairs, made = set(v2_key["pairs"]), {}, {}

    def new_id():
        while (i := f"p{rng.randrange(16 ** 5):05x}") in ids:
            pass
        ids.add(i)
        return i

    def make(v2_id: str) -> str:
        k = v2_key["pairs"][v2_id]
        p, s, opp = k["prompt_id"], k["seed"], k["opponent"]
        g, o = draw(TAGS["grpo"][s], p), draw(tags[opp][s], p)
        pid = new_id()
        v3_pairs[pid] = {"prompt_id": p, "class": k["class"], "opponent": opp, "seed": s, "shared": k["shared"],
                         "extension": k.get("extension", False), "v2_id": v2_id,
                         "ratio": round(max(g["n_tokens"], o["n_tokens"]) / max(min(g["n_tokens"], o["n_tokens"]), 1), 4),
                         "grpo": {"tag": TAGS["grpo"][s], "sample": g["sample"], "n_tokens": g["n_tokens"],
                                  "content": g["content"]},
                         "opp": {"tag": tags[opp][s], "sample": o["sample"], "n_tokens": o["n_tokens"],
                                 "content": o["content"]}}
        return pid

    pages, key_raters = {}, {}
    for r in V3_RATERS:
        rows, krows = [], []
        for krow in v2_key["raters"][r]:
            v2_id = krow["id"]
            if v2_id not in made:
                made[v2_id] = make(v2_id)
            pid = made[v2_id]
            k = v3_pairs[pid]
            a, b = ((k["grpo"]["content"], k["opp"]["content"]) if krow["grpo_side"] == "A"
                    else (k["opp"]["content"], k["grpo"]["content"]))
            rows.append(page_pair(pid, usable[k["prompt_id"]]["prompt"][-1]["content"], a, b))
            krows.append({"id": pid, "position": krow["position"], "grpo_side": krow["grpo_side"], "v2_id": v2_id})
        pages[r] = {"rater": r, "practice": v2_pages[r]["practice"], "pairs": rows,
                    "minutes": v2_pages[r].get("minutes", EXT_MINUTES)}
        pages[r]["rater_sha"] = sha16({k: pages[r][k] for k in ("rater", "practice", "pairs")})
        key_raters[r] = krows
    set_sha = sha16({r: pages[r]["rater_sha"] for r in V3_RATERS})
    for v in pages.values():
        v["set_sha"] = set_sha
    key = {"set_sha": set_sha, "v2_set_sha": v2_key["set_sha"], "seed": seed, "names": EXT_NAMES,
           "rule": "random untruncated answer per model, same prompt and seed as v2, no length condition",
           "pairs": v3_pairs, "raters": key_raters, "practice_prompts": v2_key["practice_prompts"],
           "pilot_prompts": v2_key["pilot_prompts"]}
    return {"pages": pages, "key": key, "skipped": dict(skipped)}


def check_v3(res: dict, v2_pages: dict, v2_key: dict, excluded: set[tuple]) -> list[str]:
    """v3's assertions against v2; returns a short report (counts and lengths only)."""
    key, pages, kp = res["key"], res["pages"], res["key"]["pairs"]
    v2p = v2_key["pairs"]
    for r in V3_RATERS:
        assert len(pages[r]["pairs"]) == len(v2_pages[r]["pairs"]), f"{r}: pair count changed"
        assert pages[r]["practice"] == v2_pages[r]["practice"], f"{r}: practice changed"
        assert pages[r]["minutes"] == v2_pages[r].get("minutes", EXT_MINUTES)
        for row, krow, old in zip(pages[r]["pairs"], key["raters"][r], v2_key["raters"][r]):
            k, o2 = kp[row["id"]], v2p[old["id"]]
            assert (krow["position"], krow["grpo_side"], krow["v2_id"]) == (old["position"], old["grpo_side"], old["id"])
            assert all(k[x] == o2[x] for x in ("prompt_id", "opponent", "seed", "shared")), f"{r}: assignment changed"
            assert row["prompt"] == next(x["prompt"] for x in v2_pages[r]["pairs"] if x["id"] == old["id"])
            g, o = (row["a"], row["b"]) if krow["grpo_side"] == "A" else (row["b"], row["a"])
            assert g == k["grpo"]["content"] and o == k["opp"]["content"], "side mapping"
        dump = json.dumps({k: pages[r][k] for k in ("rater", "practice", "pairs")}, ensure_ascii=False)
        assert not any(t in dump for t in ("grpo264", "sft264", "dpo264", "lenadj", "521b40b3", "ckpt40")), f"{r}: a run tag"
        assert all(set(x) == {"id", "prompt", "a", "b"} for x in pages[r]["pairs"]), f"{r}: unexpected fields"
    shared = [x["id"] for x in key["raters"]["R1"] if kp[x["id"]]["shared"]]
    assert shared and set(shared) == {x["id"] for x in key["raters"]["R2"] if kp[x["id"]]["shared"]}, "shared pairs differ"
    used = {(k[s]["tag"], k["prompt_id"], k[s]["sample"]) for k in kp.values() for s in ("grpo", "opp")}
    assert not used & excluded, "an answer from the blind rating set"
    tok = lambda pg, kk: sum(kk[x["id"]][s]["n_tokens"] for x in pg for s in ("grpo", "opp"))
    rs, rs2 = sorted(k["ratio"] for k in kp.values()), sorted(v2p[k["v2_id"]]["ratio"] for k in kp.values())
    longer = sum(k["grpo"]["n_tokens"] > k["opp"]["n_tokens"] for k in kp.values() if not k["extension"])
    return [f"v3: {len(kp)} distinct pairs for R1 and R2 ({len(shared)} shared), positions, sides, prompts, opponents "
            f"and seeds as in v2; none from the blind rating set (skipped {sum(res['skipped'].values())} candidate "
            "answers)",
            f"length ratio median {rs[len(rs) // 2]:.3f}, max {rs[-1]:.3f} (v2 on the same slots: median "
            f"{rs2[len(rs2) // 2]:.3f}, max {rs2[-1]:.3f}); GRPO-DFM264 the longer answer in {longer} of "
            f"{sum(not k['extension'] for k in kp.values())} registered-slot pairs",
            "tokens per page, v3 vs v2 (reading time): " + "; ".join(
                f"{r} {tok(key['raters'][r], kp)} vs {tok(v2_key['raters'][r], v2p)}" for r in V3_RATERS)]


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
    ap.add_argument("--extend", action="store_true",
                    help="v2: the registered set (read from --out) plus the length-aware extension (2026-12-01)")
    ap.add_argument("--unmatched", action="store_true",
                    help="v3: R1 and R2 from v2 (read from --out), answers redrawn without length matching (2026-12-06)")
    args = ap.parse_args()
    out = args.out
    if args.unmatched:
        return main_unmatched(out, args.dry_run, args.selftest)
    if args.extend:
        return main_extend(out, args.dry_run)
    res = build()
    report = check(res)
    if args.selftest:
        again = build()
        assert json.dumps(again, sort_keys=True) == json.dumps(res, sort_keys=True), "not deterministic"
        other = build(SEED + 1)
        assert other["key"]["set_sha"] != res["key"]["set_sha"]
        ext = extend(res["pages"], res["key"])
        ext_report = check_ext(ext, res["pages"], res["key"])
        assert json.dumps(extend(res["pages"], res["key"]), sort_keys=True) == json.dumps(ext, sort_keys=True)
        print("selftest ok: counts per rater and opponent, shared pairs in every rater's set, no prompt twice per rater, "
              "each (prompt, opponent) once, length ratio <= 1.2, no truncated answers, side mapping, no model names "
              "in the page data, practice/pilot prompts outside the 40, deterministic; extension: registered pairs "
              "and positions unchanged, 8 new pairs per rater on unseen prompts, each once, deterministic")
        report += ext_report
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


def main_extend(out: Path, dry_run: bool) -> None:
    v1_pages, v1_key = load_v1(out)
    res = extend(v1_pages, v1_key)
    report = check_ext(res, v1_pages, v1_key)
    for line in report:
        print("  " + line)
    if dry_run:
        return
    if (out / "key-v2.json").exists():
        raise SystemExit(f"{out / 'key-v2.json'} exists; the extension is drawn once (append-only)")
    for r, v in res["pages"].items():
        (out / f"pairs-{r}-v2.json").write_text(json.dumps(v, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "key-v2.json").write_text(json.dumps(res["key"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = {t: sha16(HELD / f"heldout-scen-{t}.jsonl") for t in list(TAGS["grpo"].values()) + list(EXT_TAGS.values())}
    meta = {"created": datetime.now(timezone.utc).isoformat(), "code_commit": git_sha(), "extension_seed": EXT_SEED,
            "set_sha": res["key"]["set_sha"], "v1_set_sha": v1_key["set_sha"], "ext_own": EXT_OWN,
            "minutes": EXT_MINUTES, "max_ratio": MAX_RATIO, "sources": src, "report": report,
            "plan": "decisions-log 2026-12-01 (amendment, as corrected)"}
    (out / "meta-v2.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: pairs-R1/R2/R3-v2.json, key-v2.json, meta-v2.json (set {res['key']['set_sha']})")



def main_unmatched(out: Path, dry_run: bool, selftest: bool) -> None:
    v2_pages, v2_key = load_v2(out)
    excluded = rating_answers()
    res = unmatched(v2_pages, v2_key, excluded)
    report = check_v3(res, v2_pages, v2_key, excluded)
    if selftest:
        assert json.dumps(unmatched(v2_pages, v2_key, excluded), sort_keys=True) == json.dumps(res, sort_keys=True)
        assert unmatched(v2_pages, v2_key, excluded, V3_SEED + 1)["key"]["set_sha"] != res["key"]["set_sha"]
        print("selftest ok (v3): positions, sides, prompts, opponents, seeds and shared pairs as in v2; R1 and R2 see "
              "the same shared answers; side mapping; no run tags or extra fields in the page data; no answer from the "
              "blind rating set; deterministic, and a different seed draws differently")
    for line in report:
        print("  " + line)
    if selftest or dry_run:
        return
    if (out / "key-v3.json").exists():
        raise SystemExit(f"{out / 'key-v3.json'} exists; v3 is drawn once (append-only)")
    for r, v in res["pages"].items():
        (out / f"pairs-{r}-v3.json").write_text(json.dumps(v, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (out / "key-v3.json").write_text(json.dumps(res["key"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = {t: sha16(HELD / f"heldout-scen-{t}.jsonl") for tags in (*TAGS.values(), EXT_TAGS) for t in tags.values()}
    meta = {"created": datetime.now(timezone.utc).isoformat(), "code_commit": git_sha(), "seed": V3_SEED,
            "set_sha": res["key"]["set_sha"], "v2_set_sha": v2_key["set_sha"], "raters": list(V3_RATERS),
            "rating_key_sha16": sha16(RATING_KEY), "sources": src, "report": report,
            "plan": "decisions-log 2026-12-06 (amendment: R1 and R2 without length matching)"}
    (out / "meta-v3.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: pairs-R1/R2-v3.json, key-v3.json, meta-v3.json (set {res['key']['set_sha']})")


if __name__ == "__main__":
    main()
