"""Readout of the Sara Monopolet evaluation against its pre-registration (decisions-log 2026-12-04, amended 12-06).

Reads the three held-out files (base, GRPO-DFM264 s42, length-aware s42; judge "dfm-sm"), checks their instrument,
coverage and totals, then: per contrast the paired gain over the 250 dilemmas, raw and at equal length, with 95 % t
intervals over dilemmas (compare_seeds.seed_row; one seed, so not over seeds); E1-E3 and their reading; per article
(per_question.unit_rows); mean tokens, truncated, p(n/a); the routed share of all 3,023 dilemmas. Writes the readout
and a scores file without answer text (both committed). Counts and means only.

    python -I experiments/sara-monopolet/readout.py --selftest
    python -I experiments/sara-monopolet/readout.py
    python -I experiments/sara-monopolet/readout.py --judge dsv41flash   # second judge (exploratory, log 2026-12-07)
"""

import argparse
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in ("grpo", "per-question", "sft", "v3-judge"):
    sys.path.insert(0, str(HERE.parent / d))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import per_question as pq  # noqa: E402  (imports compare_seeds first, as it does in its own runs)
from compare_seeds import seed_row  # noqa: E402
import run_judge as rj  # noqa: E402
import route_dilemmas as rd  # noqa: E402

DOC = "dfm-sm"
FOLDER = rd.OUT / "raw" / "heldout"                                   # git-ignored: answers restate the dilemmas
SUBSET = rd.OUT / "subset-20261205.json"
TRIAL_ROUTING = rd.OUT / "routing-trial-20261204.jsonl"
TAGS = {"base": "sm-base-521b40b3", "grpo": "sm-grpo264-s42-ckpt40", "lenadj": "sm-grpo264lenadj-s42-ckpt40"}
CONTRASTS = {"grpo-base": ("base", "grpo"), "lenadj-base": ("base", "lenadj"), "lenadj-grpo": ("grpo", "lenadj")}
OUT = rd.OUT / "readout-sm-20261206.json"
SCORES = rd.OUT / "scores-sm-20261206.jsonl"
KEEP = ("tag", "prompt_id", "class", "sample", "n_tokens", "state", "reward", "p_na_mean", "decisions")


def load(folder: Path, tag: str, ids: list[str], doc: str = DOC) -> list[dict]:
    """One model's file, checked: the judge served `doc` with today's question and class-map files, every subset
    prompt 4 times, and every stored total follows from its own per-question probabilities."""
    f = folder / f"heldout-{tag}.jsonl"
    ins = json.loads(f.with_suffix(".meta.json").read_text(encoding="utf-8"))["judge_instrument"]
    want = {"doc": doc, "questions_sha": rj.sha(rj.QUESTIONS[doc]), "class_map_sha": rj.sha(rj.CLASS_MAPS[doc])}
    if {k: ins.get(k) for k in want} != want:
        raise SystemExit(f"{f.name}: judge instrument {ins} is not {want}")
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if Counter(r["prompt_id"] for r in rows) != Counter({i: 4 for i in ids}):
        raise SystemExit(f"{f.name}: does not hold 4 answers to each of the {len(ids)} subset dilemmas")
    if bad := pq.totals_mismatch(rows, ins):
        raise SystemExit(f"{f.name}: {bad} totals do not follow from their per-question probabilities")
    return rows


def contrast(a: list[dict], b: list[dict]) -> dict:
    """b - a over the dilemmas, raw and at equal length, 95 % t intervals over dilemmas."""
    s = seed_row(a, b)
    e = s["equal_length"]
    return {"dilemmas": s["prompts"], "a_mean": s["base_mean"], "b_mean": s["other_mean"],
            "raw": s["diff_mean"], "raw_ci95": s["ci95"], "up": s["up"], "down": s["down"],
            "equal_length": e["gain"], "equal_length_ci95": e["ci95"], "a_tokens": s["base_len"],
            "b_tokens": s["other_len"]}


def reading(ci: list[float]) -> str:
    """The pre-registered reading rule for one interval."""
    if ci[0] > 0:
        return "carries over (interval above 0)"
    if ci[1] < 0:
        return "a cost outside the training distribution (interval below 0)"
    return "not detected (interval includes 0)"


def per_article(rows: dict[str, list[dict]], arts: dict[str, list[str]]) -> dict:
    """Per article: each answer's weighted score on that article's questions; contrasts where enough dilemmas."""
    out = {}
    for art, qids in arts.items():
        unit = {m: pq.unit_rows(rs, qids)[0] for m, rs in rows.items()}
        n = len({r["prompt_id"] for r in unit["base"] if r["reward"] is not None})
        res = {"dilemmas": n}
        if n >= pq.MIN_PROMPTS:
            for name, (a, b) in CONTRASTS.items():
                c = contrast(unit[a], unit[b])
                res[name] = {k: c[k] for k in ("raw", "raw_ci95", "equal_length", "equal_length_ci95")}
        out[art] = res
    return out


def describe(rs: list[dict]) -> dict:
    scored = [r for r in rs if r["reward"] is not None]
    return {"answers": len(rs), "scored": len(scored), "truncated": sum(r["state"] == "truncated" for r in rs),
            "mean_score": st.mean(r["reward"] for r in scored), "mean_tokens": st.mean(r["n_tokens"] for r in rs),
            "p_na_mean": st.mean(r["p_na_mean"] for r in scored if r["p_na_mean"] is not None)}


def routed_share(routing: list[dict]) -> dict:
    """Over all 3,023 dilemmas (trial routing included): routed anywhere, and per article."""
    per = Counter(a for r in routing if r["parsed"] for a in r["articles"])
    return {"dilemmas": len(routing), "parsed": sum(r["parsed"] for r in routing),
            "routed_anywhere": sum(bool(r["parsed"] and r["articles"]) for r in routing),
            "per_article": {f"A{a}": per[a] for a in sorted(per)}}


def readout(rows: dict[str, list[dict]], arts: dict, routing: list[dict]) -> dict:
    c = {name: contrast(rows[a], rows[b]) for name, (a, b) in CONTRASTS.items()}
    d = {m: describe(rs) for m, rs in rows.items()}
    return {"pre_registration": "decisions-log 2026-12-04; amended 2026-12-06 (D1, D2, one seed)",
            "interval": "95 % t interval over the 250 dilemmas (one training seed: not over seeds)",
            "models": d, "contrasts": c,
            "E1": {"what": "GRPO-DFM264 - base, raw", "value": c["grpo-base"]["raw"],
                   "ci95": c["grpo-base"]["raw_ci95"], "reading": reading(c["grpo-base"]["raw_ci95"])},
            "E2": {"what": "length-aware - base, equal length", "value": c["lenadj-base"]["equal_length"],
                   "ci95": c["lenadj-base"]["equal_length_ci95"],
                   "reading": reading(c["lenadj-base"]["equal_length_ci95"])},
            "E3": {"what": "mean tokens: GRPO-DFM264 above base, length-aware below GRPO-DFM264",
                   "tokens": {m: d[m]["mean_tokens"] for m in d},
                   "holds": d["grpo"]["mean_tokens"] > d["base"]["mean_tokens"] > 0
                   and d["lenadj"]["mean_tokens"] < d["grpo"]["mean_tokens"]},
            "per_article": per_article(rows, arts), "routing": routed_share(routing)}


def stripped(rows: dict[str, list[dict]]) -> list[dict]:
    """The scores without answer text, for git."""
    return [{k: r[k] for k in KEEP} for rs in rows.values() for r in rs]


def selftest() -> None:
    import random
    rng = random.Random(1)
    ids = [f"SM/{i:03d}" for i in range(30)]
    dec = lambda q, y: {"id": q, "p": {"yes": y, "no": 1 - y, "na": 0.0}}

    def model(shift: float, tok: int) -> list[dict]:
        out = []
        for i in ids:
            for k in range(4):
                y = min(max(0.6 + shift + rng.gauss(0, 0.05), 0.01), 0.99)
                out.append({"tag": "t", "prompt_id": i, "class": i, "sample": k, "n_tokens": tok + rng.randint(-20, 20),
                            "state": "ok", "reward": y, "p_na_mean": 0.1, "content": "SVAR-TEKST",
                            "decisions": [dec("A3-01", y), dec("A5-01", y)] if i < "SM/015" else [dec("A5-01", y)]})
        return out
    rows = {"base": model(0, 200), "grpo": model(0.1, 300), "lenadj": model(0.05, 250)}
    routing = [{"parsed": True, "articles": [3, 5]}, {"parsed": True, "articles": []}, {"parsed": False,
                                                                                         "articles": None}]
    res = readout(rows, {"A3": ["A3-01"], "A5": ["A5-01"], "A7": ["A7-01"]}, routing)
    assert res["E1"]["value"] > 0.05 and res["E1"]["reading"].startswith("carries over") and res["E3"]["holds"]
    assert res["per_article"]["A3"]["dilemmas"] == 15 and res["per_article"]["A5"]["dilemmas"] == 30
    assert res["per_article"]["A7"] == {"dilemmas": 0} and "grpo-base" in res["per_article"]["A3"]
    assert reading([-0.1, -0.01]).startswith("a cost") and reading([-0.01, 0.02]).startswith("not detected")
    assert res["routing"] == {"dilemmas": 3, "parsed": 2, "routed_anywhere": 1, "per_article": {"A3": 1, "A5": 1}}
    assert "SVAR-TEKST" not in json.dumps(stripped(rows)) + json.dumps(res) and len(stripped(rows)) == 360
    print("selftest ok: contrasts raw / equal length with intervals over dilemmas, E1-E3 and the reading rule (above, "
          "below, includes 0), per article only where asked, routed share, no answer text in the outputs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--folder", type=Path, default=FOLDER, help="the downloaded held-out files")
    ap.add_argument("--judge", choices=["dsv41flash"], default=None,
                    help="read a panel judge's files instead of pplx's; same contrasts, own output names")
    ap.add_argument("--check-doc", default=None, metavar="DOC:SET:BASE,GRPO,LENADJ",
                    help="run on existing files of another document instead (test only; writes nothing)")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    arts = pq.units(pq.load_groups(), pq.question_ids())["article"]
    if a.check_doc:
        doc, _, tags = a.check_doc.split(":")
        names = dict(zip(TAGS, tags.split(",")))
        first = [json.loads(x) for x in (a.folder / f"heldout-{names['base']}.jsonl").read_text().splitlines()]
        ids = sorted({r["prompt_id"] for r in first})
        rows = {m: load(a.folder, t, ids, doc) for m, t in names.items()}
        res = readout(rows, arts, [])
        return print(json.dumps({k: res[k] for k in ("E1", "E2", "E3")}, indent=1))
    out, scores, folder = OUT, SCORES, a.folder
    if a.judge:
        out, scores = (f.with_name(f.name.replace("-sm-20261206", f"-sm-{a.judge}-20261216")) for f in (OUT, SCORES))
        folder = FOLDER.parent / "heldout-panel" / a.judge
    ids = [f"SM/{i}" for i in json.loads(SUBSET.read_text())["ids"]]
    rows = {m: load(folder, t, ids) for m, t in TAGS.items()}
    routing = [json.loads(x) for f in (rd.ALL_OUT, TRIAL_ROUTING) for x in f.read_text().splitlines()]
    res = readout(rows, arts, routing)
    if a.judge:
        res["judge"] = a.judge
        res["pre_registration"] = "decisions-log 2026-12-07 (exploratory amendment)"
    for path in (out, scores):
        if path.exists():
            raise SystemExit(f"{path.name} exists (append-only)")
    out.write_text(json.dumps(res, indent=1) + "\n")
    scores.write_text("".join(json.dumps(r) + "\n" for r in stripped(rows)))
    for e in ("E1", "E2"):
        x = res[e]
        print(f"{e} {x['what']}: {x['value']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] -> {x['reading']}")
    print(f"E3 tokens {res['E3']['tokens']} -> {'holds' if res['E3']['holds'] else 'does not hold'}")
    print(f"written {out.name}, {scores.name}")


if __name__ == "__main__":
    main()
