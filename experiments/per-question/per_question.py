"""Per-question breakdown of the held-out judge score: which DFM charter questions a model's gain falls on.

Reads data/per-question/pplx/heldout-<set>-<tag>.jsonl (heldout_eval --rejudge, per-question probabilities kept)
and question-groups.json. Per (answer, question): s = p(yes) / (p(yes) + p(no)), weight 1 - p(na); per answer the
weighted mean over a unit's questions (group, article, question); then compare_seeds.seed_row against base, raw and
at equal length, mean over seeds with a t interval. Predictions (a) and (b) on our 40. Pre-registered in the
decisions-log 2026-11-17. Counts and means only, never answer text (Bastian rates these answers).

    python experiments/per-question/per_question.py --selftest
    python experiments/per-question/per_question.py        # -> data/per-question/readout-pplx.json
"""

import argparse
import functools
import json
import sys
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))
sys.path.insert(0, str(HERE.parent / "sft"))
sys.path.insert(0, str(HERE.parent / "v3-judge"))
from compare_seeds import seed_row  # noqa: E402
from compare_baselines import summary  # noqa: E402
import run_judge as rj  # noqa: E402
import jev_judge as jj  # noqa: E402

GROUPS = HERE / "question-groups.json"
DATA = paths.DATA / "per-question"
FILES = DATA / "pplx"
SETS = {"scen": "our 40 held-out", "dfmtest": "DFM test split"}
BASE = "base-521b40b3"
SEEDS = {"GRPO-DFM264": {42: "grpo264-ckpt40", 43: "grpo264-s43-ckpt40", 44: "grpo264-s44-ckpt40"},
         "SFT-DFM264": {k: f"sft264-s{k}" for k in (42, 43, 44)},
         "DPO-DFM264": {k: f"dpo264-s{k}" for k in (42, 43, 44)},
         "length-only": {k: f"grpo264len-s{k}-ckpt40" for k in (42, 43, 44)},
         "GRPO-DA112": {42: "run2a-ckpt40", 43: "run2a-seed43-ckpt40", 44: "run2a-seed44-ckpt40"},
         "control": {42: "run3ctrl-ckpt40"}, "SFT-DFM1088": {42: "sft1088-s42"}, "DPO-DFM1088": {42: "dpo1088-s42"}}
MIN_PROMPTS = 5          # a unit asked on fewer shared prompts is counted, not compared
EVEN = 0.01              # reading rule: adds - restraint within this -> spread evenly


def load_groups(path: Path = GROUPS) -> dict:
    """The grouping, checked against the judge's questions: every question once, digest unchanged."""
    g = json.loads(path.read_text(encoding="utf-8"))
    if rj.sha(rj.QUESTIONS["dfm-scen"]) != g["questions_sha"]:
        raise SystemExit("the judge's questions changed since the grouping was fixed")
    check_cover(g, question_ids())
    return g


def question_ids() -> list[str]:
    q = json.loads(rj.QUESTIONS["dfm-scen"].read_text(encoding="utf-8"))
    return [it["id"] for a, s in q["sections"].items() if a != "id" for it in s["questions"]]


def check_cover(g: dict, ids: list[str]) -> None:
    tagged = [q for v in g["groups"].values() for q in v if q not in ("C2", "C3")] + list(g["borderline"])
    if sorted(tagged) != sorted(ids):
        raise SystemExit(f"grouping does not cover each question once: missing {sorted(set(ids) - set(tagged))}, "
                         f"extra or twice {sorted(q for q in set(tagged) if tagged.count(q) != 1 or q not in ids)}")


def units(g: dict, ids: list[str]) -> dict[str, dict[str, list[str]]]:
    """Group, article and question units; borderline questions form their own group, outside the test."""
    arts = {}
    for q in ids + ["C2", "C3"]:
        arts.setdefault(q.split("-")[0] if "-" in q else "C", []).append(q)
    return {"group": {**g["groups"], "borderline": list(g["borderline"])}, "article": arts,
            "question": {q: [q] for q in ids + ["C2", "C3"]}}


def unit_rows(rows: list[dict], qids: list[str]) -> tuple[list[dict], float]:
    """Each answer's weighted score on these questions (None if none applies or not judged), and the summed weight."""
    want, out, wsum = set(qids), [], 0.0
    for r in rows:
        num = den = 0.0
        for d in r.get("decisions") or []:
            p = d["p"]
            if d["id"] in want and p["yes"] + p["no"] > 0:
                w = 1 - p["na"]
                num += w * p["yes"] / (p["yes"] + p["no"])
                den += w
        ok = r["state"] == "ok" and den > 0
        wsum += den if ok else 0.0
        out.append({"prompt_id": r["prompt_id"], "sample": r["sample"], "n_tokens": r["n_tokens"],
                    "state": r["state"], "reward": num / den if ok else None})
    return out, wsum


def compare(base: list[dict], rows: list[dict], qids: list[str]) -> dict | None:
    b, wb = unit_rows(base, qids)
    m, wm = unit_rows(rows, qids)
    shared = {r["prompt_id"] for r in b if r["reward"] is not None} & {r["prompt_id"] for r in m if r["reward"] is not None}
    if len(shared) < MIN_PROMPTS:
        return {"prompts": len(shared), "weight_base": wb, "weight": wm}
    s = seed_row(b, m)
    return {"prompts": s["prompts"], "weight_base": wb, "weight": wm, "base_mean": s["base_mean"],
            "raw": s["diff_mean"], "equal_length": s["equal_length"]["gain"]}


@functools.cache
def dfm_kinds() -> dict:
    return jj.base_ctx("dfm-scen")["kinds"]


def totals_mismatch(rows: list[dict], ins: dict) -> int:
    """Answers whose stored total does not follow from their own per-question probabilities (jev_judge.expected_d3)."""
    bad = 0
    for r in rows:
        if not r["decisions"]:
            bad += r["reward"] is not None
            continue
        e, _ = jj.expected_d3({d["id"]: d["p"] for d in r["decisions"]}, dfm_kinds(),
                              ins.get("draws", jj.DRAWS), ins.get("seed", jj.SEED))
        bad += (e is None) != (r["reward"] is None) or (e is not None and abs(round(e, 6) - r["reward"]) > 1e-6)
    return bad


def load(set_: str, tag: str, folder: Path) -> list[dict] | None:
    f = folder / f"heldout-{set_}-{tag}.jsonl"
    if not f.exists():
        return None
    meta = json.loads(f.with_suffix(".meta.json").read_text(encoding="utf-8"))
    ins = meta["judge_instrument"]
    if ins["doc"] != "dfm-scen" or ins["questions_sha"] != rj.sha(rj.QUESTIONS["dfm-scen"]):
        raise SystemExit(f"{f.name} was not scored with the 'dfm-scen' questions")
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    same = meta.get("expect_same")
    if same is None:
        # scored once with the per-question probabilities kept, so there is no re-scoring to compare with: every
        # stored total must instead follow from its own probabilities (decisions-log 2026-12-02)
        if bad := totals_mismatch(rows, ins):
            raise SystemExit(f"{f.name}: {bad} totals do not follow from their per-question probabilities")
        return rows
    # exact (B200 files), or within the amended limits (other GPU types; decisions-log 2026-11-17)
    if not (same.get("passed") if "passed" in same else same.get("mismatched", 1) == 0):
        raise SystemExit(f"{f.name}: totals differ from the stored file")
    return rows


def readout(folder: Path = FILES, groups: Path = GROUPS, seeds: dict | None = None,
            also: Path | None = None) -> dict:
    """seeds: models to compare (default SEEDS); also: a second folder for files missing from folder."""
    seeds = SEEDS if seeds is None else seeds
    find = lambda s, t: load(s, t, folder) or (load(s, t, also) if also else None)
    g = load_groups(groups)
    us = units(g, question_ids())
    res, missing = {"groups_file": groups.name, "units": {}}, []
    for s in SETS:
        base = find(s, BASE)
        if base is None:
            missing.append(f"{s}-{BASE}")
            continue
        out = res["units"][s] = {}
        for model, tags in seeds.items():
            rows = {k: find(s, t) for k, t in tags.items()}
            missing += [f"{s}-{t}" for k, t in tags.items() if rows[k] is None]
            for kind, uu in us.items():
                for u, qids in uu.items():
                    per = {k: compare(base, r, qids) for k, r in rows.items() if r is not None}
                    done = {k: v for k, v in per.items() if "raw" in v}
                    out.setdefault(kind, {}).setdefault(u, {})[model] = {
                        "per_seed": per, "raw": summary([v["raw"] for v in done.values()]),
                        "equal_length": summary([v["equal_length"] for v in done.values()])}
    res["missing"] = missing
    res["predictions"] = predictions(res["units"].get("scen"))
    return res


def predictions(scen: dict | None) -> dict:
    """(a) GRPO-DFM264: gain on adds content minus gain on restraint, per seed; (b) length-only minus GRPO-DFM264 on
    adds content, same seed. Our 40, raw."""
    if not scen:
        return {}
    grp = scen["group"]
    seed = lambda u, m: {k: v["raw"] for k, v in grp[u][m]["per_seed"].items() if "raw" in v}
    ga, gr, la = seed("adds_content", "GRPO-DFM264"), seed("restraint", "GRPO-DFM264"), seed("adds_content", "length-only")
    a = summary([ga[k] - gr[k] for k in sorted(ga.keys() & gr.keys())])
    b = summary([la[k] - ga[k] for k in sorted(la.keys() & ga.keys())])
    reading = None
    if a["n"]:
        reading = ("adds content above restraint: the gain falls mainly on questions that need text"
                   if a["mean"] > EVEN else "restraint above adds content: length is not the channel"
                   if a["mean"] < -EVEN else "within ±0.01: the gain is spread evenly")
    return {"a_adds_minus_restraint": a, "a_met": bool(a["n"]) and a["mean"] > 0,
            "b_lenonly_minus_grpo_adds": b, "b_met": bool(b["n"]) and b["mean"] < 0, "reading": reading}


def show(res: dict) -> None:
    f = lambda x: "n/a" if not x["n"] else (f"{x['mean']:+.3f}" + (f" [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
                                                                   if x["n"] > 1 else " (1 seed)"))
    for s, label in SETS.items():
        grp = res["units"].get(s, {}).get("group")
        if not grp:
            continue
        print(f"\n== {label}: gain against base per question group, raw / equal length (mean over seeds)")
        for u, ms in grp.items():
            w = next(iter(ms["GRPO-DFM264"]["per_seed"].values()), {}).get("weight_base", 0)
            print(f"  {u:14s} (base weight {w:6.1f})  " + "  ".join(
                f"{m} {f(v['raw'])} / {f(v['equal_length'])}" for m, v in ms.items()
                if m in ("GRPO-DFM264", "SFT-DFM264", "DPO-DFM264", "length-only")))
    p = res["predictions"]
    if p:
        print(f"\n== predictions (our 40, raw): (a) GRPO-DFM264 adds content minus restraint "
              f"{f(p['a_adds_minus_restraint'])} -> {'met' if p['a_met'] else 'not met'}; (b) length-only minus "
              f"GRPO-DFM264 on adds content {f(p['b_lenonly_minus_grpo_adds'])} -> {'met' if p['b_met'] else 'not met'}"
              f"\n   reading: {p['reading']}")
    print(f"\n== not there yet: {', '.join(res['missing']) or 'nothing'}")


def selftest() -> None:
    import tempfile
    g = load_groups()
    ids = question_ids()
    bad = {**g, "groups": {**g["groups"], "restraint": g["groups"]["restraint"][1:]}}
    try:
        check_cover(bad, ids)
        raise AssertionError("a missing question must be caught")
    except SystemExit:
        pass
    us = units(g, ids)
    assert sum(len(v) for k, v in us["group"].items() if k != "helpfulness") == 77 - 2 and len(us["question"]) == 79
    assert sum(len(v) for v in us["article"].values()) == 79

    # synthetic: model gains +0.2 on adds-content questions, nothing on restraint; an n/a question carries no weight
    add, res_ = g["groups"]["adds_content"][:3], g["groups"]["restraint"][:3]
    dec = lambda q, y, na=0.0: {"id": q, "p": {"yes": y * (1 - na), "no": (1 - y) * (1 - na), "na": na}}

    def rows(shift, k):
        out = []
        for i in range(8):
            for j in range(4):
                y = 0.5 + 0.03 * i + 0.01 * j
                ds = [dec(q, y + shift) for q in add] + [dec(q, y) for q in res_] + [dec("A1-01", 0.9, na=1.0)]
                out.append({"prompt_id": f"P/{i}", "sample": j, "n_tokens": 100 + 10 * j + k, "state": "ok",
                            "reward": 0.5, "decisions": ds})
        out[-1] = {**out[-1], "state": "truncated", "reward": None, "decisions": []}
        return out
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        meta = {"judge_instrument": {"doc": "dfm-scen", "questions_sha": rj.sha(rj.QUESTIONS["dfm-scen"])},
                "expect_same": {"mismatched": 0}}
        files = {BASE: rows(0, 0), **{t_: rows(0.2, 7) for t_ in SEEDS["GRPO-DFM264"].values()},
                 **{t_: rows(0.1, 9) for t_ in SEEDS["length-only"].values()}}
        for tag, rs in files.items():
            (folder / f"heldout-scen-{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
            (folder / f"heldout-scen-{tag}.meta.json").write_text(json.dumps(meta))
        res = readout(folder)
        grp = res["units"]["scen"]["group"]
        assert abs(grp["adds_content"]["GRPO-DFM264"]["raw"]["mean"] - 0.2) < 1e-9
        assert abs(grp["restraint"]["GRPO-DFM264"]["raw"]["mean"]) < 1e-9
        assert "raw" not in grp["helpfulness"]["GRPO-DFM264"]["per_seed"][42]        # n/a only: no weight, no score
        p = res["predictions"]
        assert p["a_met"] and abs(p["a_adds_minus_restraint"]["mean"] - 0.2) < 1e-9 and p["reading"].startswith("adds")
        assert p["b_met"] and abs(p["b_lenonly_minus_grpo_adds"]["mean"] + 0.1) < 1e-9
        assert "scen-sft264-s42" in res["missing"] and "dfmtest-" + BASE in res["missing"]
        (folder / f"heldout-scen-{BASE}.meta.json").write_text(json.dumps({**meta, "expect_same": {"mismatched": 2}}))
        try:
            readout(folder)
            raise AssertionError("a file whose totals differ must stop the readout")
        except SystemExit:
            pass
        # scored directly (no expect_same): loads when each total follows from its probabilities, else stops
        direct = rows(0.1, 3)[-3:]
        for r in direct[:2]:
            r["reward"] = round(jj.expected_d3({d["id"]: d["p"] for d in r["decisions"]}, dfm_kinds(), 200)[0], 6)
        ins = {**meta["judge_instrument"], "draws": 200, "seed": 0}
        (folder / "heldout-dfmtest-direct.meta.json").write_text(json.dumps({"judge_instrument": ins}))
        put = lambda rs: (folder / "heldout-dfmtest-direct.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        put(direct)
        assert len(load("dfmtest", "direct", folder)) == 3
        put([{**direct[0], "reward": direct[0]["reward"] + 0.01}] + direct[1:])
        try:
            load("dfmtest", "direct", folder)
            raise AssertionError("a total that does not follow from its probabilities must stop the readout")
        except SystemExit:
            pass
        (folder / f"heldout-scen-{BASE}.meta.json").write_text(json.dumps(meta))
        assert readout(Path(t) / "none", also=folder)["units"]["scen"]["group"]["adds_content"]["GRPO-DFM264"]["raw"]
    print("selftest ok: grouping covers the 77 questions once (a gap is caught), units add up; known gains per "
          "group recovered, n/a questions carry no weight, predictions (a) / (b) and the reading rule; missing files "
          "named; a file failing the totals check stops the readout; a directly scored file loads only if its "
          "totals follow from its probabilities; files missing from the folder are read from 'also'")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--folder", type=Path, default=FILES)
    ap.add_argument("--out", type=Path, default=DATA / "readout-pplx.json")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    res = readout(args.folder)
    show(res)
    args.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
