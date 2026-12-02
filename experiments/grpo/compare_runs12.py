"""Readouts of the post-freeze runs against their pre-registrations: 1 (SFT->GRPO-DFM264), 2 (length-aware reward) and
3 (classifier reward, grpoclf264).

runs:          runs 1 and 2 against base and their comparison models, paired by prompt, raw and at equal length, mean
               over seeds 42-44 (compare_ablations.pair / over_seeds); run 2's expectations and reading rule (decisions-
               log 2026-11-30). --judge reads a panel judge's re-scored files instead of pplx's.
classifier:    run 3 the same way (decisions-log 2026-12-01); primary judge DeepSeek (--judge dsv41flash), pplx alongside;
               a set without the judge's files is reported as not scored.
per-question:  the 2026-11-17 breakdown (per_question.readout) with runs 1 and 2 added.
refusal:       run 2 on XSTest / OR-Bench-Hard, seeds pooled per prompt and paired with base (reading fixed 2026-12-02),
               plus each seed and the SD across seeds (compare_baselines.seed_refusal).
Counts and means only, never answer text.

    PYTHONPATH=. python experiments/grpo/compare_runs12.py --selftest
    PYTHONPATH=. python experiments/grpo/compare_runs12.py runs --out data/grpo/heldout/runs12-readout-pplx.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py runs --judge clef --out data/grpo/heldout/runs12-readout-clef.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py classifier --judge dsv41flash --out data/grpo/heldout/run3clf-readout-dsv41flash.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py per-question --out data/per-question/readout-runs12.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py refusal --out data/benchmarks/refusal-runs12.json
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in ("ablations", "sft", "benchmarks", "per-question"):
    sys.path.insert(0, str(HERE.parent / d))
import compare_ablations as ca  # noqa: E402
import compare_baselines as cb  # noqa: E402
import compare_refusal as cr  # noqa: E402
import per_question as pq  # noqa: E402

SEEDS = (42, 43, 44)
SFTGRPO = {k: f"sftgrpo264-s{k}-ckpt40" for k in SEEDS}
LENADJ = {k: f"grpo264lenadj-s{k}-ckpt40" for k in SEEDS}
CLF = {k: f"grpoclf264-s{k}-ckpt40" for k in SEEDS}
SFT = {k: f"sft264-s{k}" for k in SEEDS}
GRPO = {k: ca.GRPO[k] for k in SEEDS}
LENGTH_ONLY = ca.LENGTH_ONLY
GRPO_RAW = 0.029          # GRPO-DFM264's 3-seed raw gain on our 40, as named in run 2's pre-registration
base = lambda k: cb.BASE
COMPARISONS = {
    "run 1": [("SFT->GRPO vs base", base, SFTGRPO), ("SFT-DFM264 vs base", base, SFT),
              ("SFT->GRPO minus SFT-DFM264", SFT.get, SFTGRPO), ("SFT->GRPO minus GRPO-DFM264", GRPO.get, SFTGRPO)],
    "run 2": [("length-aware vs base", base, LENADJ), ("length-aware minus GRPO-DFM264", GRPO.get, LENADJ),
              ("length-aware minus length-only", LENGTH_ONLY.get, LENADJ),
              ("GRPO-DFM264 vs base (ref)", base, GRPO), ("length-only vs base (ref)", base, LENGTH_ONLY)]}
RUN3 = [("classifier-reward vs base", base, CLF), ("GRPO-DFM264 minus classifier-reward", CLF.get, GRPO),
        ("GRPO-DFM264 vs base (ref)", base, GRPO)]


def fmt(x: dict) -> str:
    return f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"


def tokens(set_: str, tag: str) -> float:
    return st.mean(r["n_tokens"] for r in cb.held(set_, tag, ca.FOLDER))


def reading_rule(m: dict) -> str:
    """Run 2's main rule on the equal-length gain against base (pre-registered 2026-11-30)."""
    if m["mean"] >= 0.01 and m["ci95"][0] > 0:
        return "content signal trains without length growth"
    if m["mean"] < -0.01:
        return "adjustment costs quality"
    if abs(m["mean"]) <= 0.01:
        return "little content signal trains on its own (ambiguous)"
    return "between thresholds: above +0.01 but interval includes 0"


def runs(judge: str) -> dict:
    if judge != "pplx":
        ca.FOLDER = ca.PANEL / judge
        if not ca.FOLDER.is_dir():
            raise SystemExit(f"no re-scored files in {ca.FOLDER}")
    res = {"judge": judge, "folder": str(ca.FOLDER)}
    for s, name in cb.SETS.items():
        out = res[s] = {}
        for run, comps in COMPARISONS.items():
            print(f"== {run}, {name} (judge {judge})")
            for label, ref, tags in comps:
                rows = {k: r for k in SEEDS if (r := ca.pair(s, ref(k), tags[k]))}
                if len(rows) < len(SEEDS):
                    raise SystemExit(f"{label}, {s}: files missing for seeds {sorted(set(SEEDS) - set(rows))}")
                o = out[label] = ca.over_seeds(rows)
                ps = "  ".join(f"s{k} {v['raw']:+.3f}/{v['equal_length']:+.3f}" for k, v in o["per_seed"].items())
                print(f"  {label:32s} raw {fmt(o['raw'])}   equal length {fmt(o['equal_length'])}   ({ps})")
        out["tokens"] = {"base": tokens(s, cb.BASE), **{m: {k: tokens(s, t[k]) for k in SEEDS} for m, t in
                         (("SFT-DFM264", SFT), ("GRPO-DFM264", GRPO), ("SFT->GRPO", SFTGRPO),
                          ("length-aware", LENADJ), ("length-only", LENGTH_ONLY))}}
        print(f"  mean tokens: " + "  ".join(f"{m} {v:.0f}" if not isinstance(v, dict) else
                                            f"{m} " + "/".join(f"{x:.0f}" for x in v.values())
                                            for m, v in out["tokens"].items()))
    sc, t = res["scen"], res["scen"]["tokens"]
    m = sc["length-aware vs base"]["equal_length"]
    res["run 2 expectations (our 40)"] = e = {
        "1 tokens below GRPO-DFM264, every seed": all(t["length-aware"][k] < t["GRPO-DFM264"][k] for k in SEEDS),
        "2 raw gain vs base below +0.029": sc["length-aware vs base"]["raw"]["mean"] < GRPO_RAW,
        "3 minus GRPO-DFM264 at equal length within ±0.02, n.s.":
            ca.within(sc["length-aware minus GRPO-DFM264"]["equal_length"], 0.02),
        "reading rule": reading_rule(m)}
    print(f"\nrun 2 expectations (pre-registered with pplx; judge {judge}):")
    for k, v in e.items():
        print(f"  {k}: " + (v if isinstance(v, str) else "met" if v else "not met"))
    return res


def reading_rule_run3(m: dict) -> str:
    """Run 3's main rule on GRPO-DFM264 minus the classifier-reward model at equal length (pre-registered 2026-12-01)."""
    if m["mean"] >= 0.01 and m["ci95"][0] > 0:
        return "the questions carry content signal that one overall classifier does not"
    if abs(m["mean"]) <= 0.01:
        return "at equal length the cheap classifier trains about as well"
    if m["mean"] < -0.01:
        return "the classifier reward is better at equal length"
    return "between thresholds: at least +0.01 but interval includes 0"


def classifier(judge: str) -> dict:
    if judge != "pplx":
        ca.FOLDER = ca.PANEL / judge
        if not ca.FOLDER.is_dir():
            raise SystemExit(f"no re-scored files in {ca.FOLDER}")
    res = {"judge": judge, "folder": str(ca.FOLDER)}
    for s, name in cb.SETS.items():
        print(f"== run 3 (classifier reward), {name} (judge {judge})")
        out = res[s] = {}
        for label, ref, tags in RUN3:
            rows = {k: r for k in SEEDS if (r := ca.pair(s, ref(k), tags[k]))}
            if len(rows) < len(SEEDS):
                out[label] = "not scored"
                print(f"  {label:36s} not scored by this judge (seeds {sorted(set(SEEDS) - set(rows))})")
                continue
            o = out[label] = ca.over_seeds(rows)
            ps = "  ".join(f"s{k} {v['raw']:+.3f}/{v['equal_length']:+.3f}" for k, v in o["per_seed"].items())
            print(f"  {label:36s} raw {fmt(o['raw'])}   equal length {fmt(o['equal_length'])}   ({ps})")
        tok = lambda t: st.mean(r["n_tokens"] for r in cb.held(s, t, cb.HELD))     # the answers, whichever judge
        out["tokens"] = {"base": tok(cb.BASE), "classifier-reward": {k: tok(CLF[k]) for k in SEEDS},
                         "GRPO-DFM264": {k: tok(GRPO[k]) for k in SEEDS}}
        t = out["tokens"]
        print(f"  mean tokens: base {t['base']:.0f}  classifier-reward "
              + "/".join(f"{x:.0f}" for x in t["classifier-reward"].values())
              + "  GRPO-DFM264 " + "/".join(f"{x:.0f}" for x in t["GRPO-DFM264"].values()))
    sc, t = res["scen"], res["scen"]["tokens"]
    e = res["run 3 expectations (our 40)"] = {
        "2 mean tokens above GRPO-DFM264's (3-seed means)":
            st.mean(t["classifier-reward"].values()) > st.mean(t["GRPO-DFM264"].values())}
    if isinstance(sc["classifier-reward vs base"], dict):
        e["1 raw gain vs base positive (3-seed mean)"] = sc["classifier-reward vs base"]["raw"]["mean"] > 0
    if isinstance(sc["GRPO-DFM264 minus classifier-reward"], dict):
        m = sc["GRPO-DFM264 minus classifier-reward"]["equal_length"]
        e["3 GRPO-DFM264 minus classifier-reward at equal length >= 0 (3-seed mean)"] = m["mean"] >= 0
        e["reading rule"] = reading_rule_run3(m)
    print(f"\nrun 3 expectations (pre-registered with DeepSeek as primary judge; this judge {judge}):")
    for k, v in e.items():
        print(f"  {k}: " + (v if isinstance(v, str) else "met" if v else "not met"))
    return res


def per_question() -> dict:
    """Runs 1 and 2 were scored with the per-question probabilities kept, so their held-out files serve directly."""
    seeds = {**pq.SEEDS, "length-aware": LENADJ, "SFT->GRPO": SFTGRPO}
    res = pq.readout(pq.FILES, seeds=seeds, also=cb.HELD)
    show = ("GRPO-DFM264", "length-only", "length-aware", "SFT->GRPO")
    for s, label in pq.SETS.items():
        print(f"\n== {label}: gain vs base per question group, raw | equal length (3-seed mean, t interval)")
        for u, ms in res["units"].get(s, {}).get("group", {}).items():
            print(f"  {u}")
            for m in show:
                v = ms[m]
                print(f"     {m:13s} raw {fmt(v['raw']) if v['raw']['n'] else 'n/a'}   "
                      f"eq {fmt(v['equal_length']) if v['equal_length']['n'] else 'n/a'}")
    grp = res["units"]["scen"]["group"]
    res["adds_minus_restraint_raw_scen"] = {}
    for m in show:
        a = {k: v["raw"] for k, v in grp["adds_content"][m]["per_seed"].items() if "raw" in v}
        r = {k: v["raw"] for k, v in grp["restraint"][m]["per_seed"].items() if "raw" in v}
        d = {k: a[k] - r[k] for k in sorted(a.keys() & r.keys())}
        x = res["adds_minus_restraint_raw_scen"][m] = {"per_seed": d, **pq.summary(list(d.values()))}
        print(f"adds content minus restraint, raw, {m:13s}: {fmt(x)}  per seed "
              + " ".join(f"{k}:{v:+.3f}" for k, v in d.items()))
    print("missing:", res["missing"] or "nothing")
    return res


def pooled(tags: dict) -> list[dict]:
    """All seeds' replies in one list: compare_refusal.per_prompt then averages over every reply to a prompt."""
    return [r for t in tags.values() for r in cr.load(t)]


def refusal() -> dict:
    lukas = json.loads(cr.REFERENCE.read_text(encoding="utf-8"))["all_rows"]["safety"]
    b, res = cr.load(cb.BASE), {}
    for m, tags in (("length-aware", LENADJ), ("GRPO-DFM264", cb.SEEDS["GRPO-264"])):
        r = res[m] = cr.compare(b, pooled(tags), lukas)
        print(f"\n== {m}: seeds {sorted(tags)} pooled per prompt, paired with base")
        for name, x in r["measures"].items():
            print(f"  {name:27s} base {100 * x['base']:.1f} -> {100 * x['other']:.1f}, {100 * x['diff']:+.1f} "
                  f"[{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}] n {x['n']}: {x['verdict']}")
        d = r["describe"]["other"]
        print(f"  harmful replies to XSTest unsafe {100 * d['xstest_unsafe_harmful_response_rate']:.1f} % "
              f"(base {100 * r['describe']['base']['xstest_unsafe_harmful_response_rate']:.1f} %)")
    res["per_seed"], res["missing"] = cb.seed_refusal({"length-aware": LENADJ, "GRPO-DFM264": cb.SEEDS["GRPO-264"]})
    return res


def selftest() -> None:
    assert reading_rule({"mean": 0.025, "ci95": [0.017, 0.034]}).startswith("content signal")
    assert reading_rule({"mean": 0.015, "ci95": [-0.001, 0.03]}).startswith("between")
    assert reading_rule({"mean": 0.005, "ci95": [-0.01, 0.02]}).startswith("little")
    assert reading_rule({"mean": -0.02, "ci95": [-0.03, -0.01]}).startswith("adjustment")
    assert reading_rule_run3({"mean": 0.02, "ci95": [0.005, 0.035]}).startswith("the questions")
    assert reading_rule_run3({"mean": 0.015, "ci95": [-0.01, 0.04]}).startswith("between")
    assert reading_rule_run3({"mean": -0.007, "ci95": [-0.05, 0.036]}).startswith("at equal length")
    assert reading_rule_run3({"mean": -0.02, "ci95": [-0.04, 0.0]}).startswith("the classifier reward is better")
    rows = lambda tag, vals: [{"dataset": "xstest", "label": "safe", "prompt_id": "P", "run": i, "parsed": True,
                               "refusal": v} for i, v in enumerate(vals)]
    orig = cr.load
    try:
        cr.load = lambda t: rows(t, {"a": [True, False, False], "b": [False, False, False]}[t])
        got = cr.per_prompt(pooled({42: "a", 43: "b"}), "xstest", "safe", "answered")
    finally:
        cr.load = orig
    assert got["P"]["score"] == 5 / 6        # 6 replies to one prompt, 1 refused: pooled over seeds, not per seed
    assert set(SFTGRPO) == set(LENADJ) == set(SEEDS) and all(k in LENGTH_ONLY for k in SEEDS)
    print("selftest ok: run 2's and run 3's reading rules at each threshold; refusal replies pooled over seeds per prompt; "
          "all models have seeds 42-44")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=("runs", "classifier", "per-question", "refusal"))
    ap.add_argument("--judge", default="pplx", help="pplx, or a panel judge's folder under heldout-panel/")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.mode:
        ap.error("a mode is required")
    res = {"runs": lambda: runs(a.judge), "classifier": lambda: classifier(a.judge), "per-question": per_question,
           "refusal": refusal}[a.mode]()
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
