"""Readouts of the post-freeze runs against their pre-registrations: 1 (SFT->GRPO-DFM264), 2 (length-aware reward),
3 (classifier reward, grpoclf264), the weight blends (freeze exception 5) and the log-odds reward (exception 8).

runs / classifier: runs 1-2 / run 3 against base and their comparison models, paired by prompt, raw and at equal
               length, mean over seeds 42-44 (compare_ablations.pair / over_seeds); --judge reads a panel judge's files.
per-question:  the 2026-11-17 breakdown (per_question.readout) with runs 1 and 2 added.
refusal:       run 2 on XSTest / OR-Bench-Hard, seeds pooled per prompt and paired with base (reading fixed 2026-12-02).
logodds:       GRPO-DFM264 with a log-odds reward against base and GRPO-DFM264 of the same seed; reads whichever
               seeds are present, the 3-seed rule only when all are (decisions-log 2026-12-13).
blend:         the weight blends and half-update controls: line test, control reading, per-question groups, lengths
               (decisions-log 2026-12-03). Counts and means only, never answer text.

    PYTHONPATH=. python experiments/grpo/compare_runs12.py --selftest
    PYTHONPATH=. python experiments/grpo/compare_runs12.py runs --out data/grpo/heldout/runs12-readout-pplx.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py classifier --judge dsv41flash --out data/grpo/heldout/run3clf-readout-dsv41flash.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py per-question --out data/per-question/readout-runs12.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py refusal --out data/benchmarks/refusal-runs12.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py logodds --out data/grpo/heldout/logodds-readout-pplx.json
    PYTHONPATH=. python experiments/grpo/compare_runs12.py blend --out data/grpo/heldout/blend-readout-pplx.json
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for d in ("ablations", "sft", "benchmarks", "per-question"):
    sys.path.insert(0, str(HERE.parent / d))
from lib import paths  # noqa: E402
import compare_ablations as ca  # noqa: E402
import compare_baselines as cb  # noqa: E402
import compare_refusal as cr  # noqa: E402
import per_question as pq  # noqa: E402

SEEDS = (42, 43, 44)
SFTGRPO = {k: f"sftgrpo264-s{k}-ckpt40" for k in SEEDS}
LENADJ = {k: f"grpo264lenadj-s{k}-ckpt40" for k in SEEDS}
CLF = {k: f"grpoclf264-s{k}-ckpt40" for k in SEEDS}
LOGODDS = {k: f"grpo264logodds-s{k}-ckpt40" for k in SEEDS}
LOGODDS_RUN = {k: f"grpo264logodds-s{k}" for k in SEEDS}      # training folder under data/grpo/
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
LAMS = (0.25, 0.5, 0.75)
BLEND = {lam: {k: f"blend264-l{round(100 * lam):03d}-s{k}-ckpt40" for k in SEEDS} for lam in LAMS}
HALF_GRPO = {k: f"half-grpo264-s{k}-ckpt40" for k in SEEDS}
HALF_LENADJ = {k: f"half-lenadj264-s{k}-ckpt40" for k in SEEDS}
BLEND_MODELS = {"GRPO-DFM264 (lam 0)": GRPO, **{f"blend lam {lam}": BLEND[lam] for lam in LAMS},
                "length-aware (lam 1)": LENADJ, "half-GRPO": HALF_GRPO, "half-length-aware": HALF_LENADJ}
LOGGED_PARENTS = {"G": (0.029, 0.004), "L": (0.012, 0.025)}   # raw / equal length, our 40, as logged before the run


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


def reading_rule_logodds(m: dict) -> str:
    """Exception 8's main rule on log-odds minus GRPO-DFM264 at equal length, our 40 (pre-registered 2026-12-13)."""
    if m["mean"] >= 0.01 and m["ci95"][0] > 0:
        return "reviving the dead groups helps"
    if abs(m["mean"]) <= 0.01:
        return "no detectable effect of the spacing"
    if m["mean"] < -0.01:
        return "it hurts (more weight on near-ceiling prompts)"
    return "between thresholds: at least +0.01 but interval includes 0"


def train_means(run: str) -> dict | None:
    """Mean over logged steps of the dead-group shares (score and log-odds scale) and the log-odds span."""
    f = paths.DATA / "grpo" / run / "train-log.jsonl"
    if not f.exists():
        return None
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    out = {}
    for name in ("d3/dead_share", "d3/logodds_dead_share", "d3/logodds_span_median", "d3/span_median"):
        vals = [v for r in rows for k, v in r.items() if k.endswith(name) and v is not None]
        out[name.split("/")[1]] = st.mean(vals) if vals else None
    out["logged_steps"] = sum(any(k.endswith("d3/dead_share") for k in r) for r in rows)
    return out


def logodds() -> dict:
    """Whatever seeds are present: per seed paired by prompt (interval over prompts); over seeds only with all three."""
    present = [k for k in SEEDS if cb.held("scen", LOGODDS[k]) is not None]
    if not present:
        raise SystemExit("no log-odds held-out file yet")
    res = {"seeds_present": present}
    comps = [("log-odds vs base", base, LOGODDS), ("log-odds minus GRPO-DFM264", GRPO.get, LOGODDS),
             ("GRPO-DFM264 vs base (ref)", base, GRPO)]
    for s, name in cb.SETS.items():
        print(f"== log-odds reward, {name} (pplx), seeds {present}")
        out = res[s] = {}
        for label, ref, tags in comps:
            rows = {k: r for k in present if (r := ca.pair(s, ref(k), tags[k]))}
            if not rows:
                out[label] = "not scored yet"
                print(f"  {label:30s} not scored yet")
                continue
            out[label] = {"per_seed": {k: {"raw": v["diff_mean"], "raw_ci95": v["ci95"],
                                           "equal_length": v["equal_length"]["gain"],
                                           "equal_length_ci95": v["equal_length"]["ci95"]} for k, v in rows.items()}}
            for k, v in rows.items():
                e = v["equal_length"]
                print(f"  {label:30s} s{k}  raw {v['diff_mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]   "
                      f"equal length {e['gain']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]  (interval over prompts)")
            if len(rows) == len(SEEDS):
                o = ca.over_seeds(rows)
                out[label] |= {"raw": o["raw"], "equal_length": o["equal_length"]}
                print(f"  {label:30s} 3 seeds  raw {fmt(o['raw'])}   equal length {fmt(o['equal_length'])}")
        tok = lambda t: st.mean(r["n_tokens"] for r in cb.held(s, t))
        out["tokens"] = {"base": tok(cb.BASE), "log-odds": {k: tok(LOGODDS[k]) for k in present
                                                            if cb.held(s, LOGODDS[k]) is not None},
                         "GRPO-DFM264": {k: tok(GRPO[k]) for k in present}}
        t = out["tokens"]
        print(f"  mean tokens: base {t['base']:.0f}  log-odds " + "/".join(f"{x:.0f}" for x in t["log-odds"].values())
              + "  GRPO-DFM264 " + "/".join(f"{x:.0f}" for x in t["GRPO-DFM264"].values()))
    res["training"] = {k: train_means(LOGODDS_RUN[k]) for k in present}
    print("\ntraining (mean over logged steps; expectation 1: log-odds dead share near 0, score dead share near "
          "GRPO-DFM264's 0.32 / 0.37):")
    for k, v in res["training"].items():
        print(f"  s{k}: " + ("train log not downloaded" if v is None else
                             "  ".join(f"{n} {x:.3f}" if isinstance(x, float) else f"{n} {x}" for n, x in v.items())))
    sc = res["scen"]
    e = res["expectations (our 40)"] = {
        "2 mean tokens at least GRPO-DFM264's, same seed": {k: sc["tokens"]["log-odds"][k] >= sc["tokens"]["GRPO-DFM264"][k]
                                                           for k in sc["tokens"]["log-odds"]}}
    m = sc["log-odds minus GRPO-DFM264"]
    if isinstance(m, dict) and "equal_length" in m:
        e["3 minus GRPO-DFM264 at equal length within ±0.02, n.s."] = ca.within(m["equal_length"], 0.02)
        e["reading rule"] = reading_rule_logodds(m["equal_length"])
    else:
        e["3 and reading rule"] = f"wait for all three seeds (have {present})"
    print("\nexpectations (pre-registered 2026-12-13):")
    for k, v in e.items():
        print(f"  {k}: " + (v if isinstance(v, str) else ("met" if v else "not met") if isinstance(v, bool)
                            else ", ".join(f"s{s} {'met' if b else 'not met'}" for s, b in v.items())))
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


def line_test(parents: dict, gains: dict) -> dict:
    """Rewarded soups' Hypothesis 1 per lam: raw and equal-length gain at least the straight line between the parents.
    parents: {"G": (raw, eq), "L": (raw, eq)}; gains: {lam: (raw, eq)} (3-seed means, our 40)."""
    (rg, eg), (rl, el) = parents["G"], parents["L"]
    out = {}
    for lam, (r, e) in gains.items():
        lr, le = (1 - lam) * rg + lam * rl, (1 - lam) * eg + lam * el
        out[lam] = {"raw": r, "line_raw": lr, "eq": e, "line_eq": le, "above_both": r >= lr and e >= le,
                    "below_both_parents": r < min(rg, rl) and e < min(eg, el)}
    return out


def control_reading(minus_half_grpo_eq: float, minus_half_lenadj_raw: float) -> str:
    """lam 0.5: blend minus half-GRPO at equal length, blend minus half-length-aware raw (3-seed means)."""
    ok = (minus_half_grpo_eq > 0) + (minus_half_lenadj_raw > 0)
    return {2: "each half adds its own channel (the two combine)", 1: "partial",
            0: "the blend behaves as one half-update"}[ok]


def blend_rule(line: dict, control: str) -> str:
    """The main reading rule of 2026-12-03."""
    above = [lam for lam, v in line.items() if v["above_both"]]
    if not above or any(v["below_both_parents"] for v in line.values()):
        return "averaging does not combine them here"
    if len(above) == len(line):
        return ("weight averaging combines the two channels on Mimir" if control.startswith("each half")
                else f"above the line, explained by half an update, not by combining (control: {control})")
    return f"partial: above the line at lam {', '.join(str(x) for x in above)}"


def blend() -> dict:
    res = {"judge": "pplx", "logged_parents": LOGGED_PARENTS}
    missing = []
    for s, name in cb.SETS.items():
        print(f"== weight blends, {name} (pplx): gain vs base, raw | equal length (3-seed mean, t interval)")
        out = res[s] = {}
        comps = [(f"{m} vs base", base, t) for m, t in BLEND_MODELS.items()]
        comps += [("blend lam 0.5 minus half-GRPO", HALF_GRPO.get, BLEND[0.5]),
                  ("blend lam 0.5 minus half-length-aware", HALF_LENADJ.get, BLEND[0.5])]
        for label, ref, tags in comps:
            rows = {k: r for k in SEEDS if (r := ca.pair(s, ref(k), tags[k]))}
            if len(rows) < len(SEEDS):
                out[label] = "not yet"
                missing.append(f"{s}: {label} (seeds {sorted(set(SEEDS) - set(rows))})")
                print(f"  {label:40s} not yet (seeds {sorted(set(SEEDS) - set(rows))})")
                continue
            o = out[label] = ca.over_seeds(rows)
            ps = "  ".join(f"s{k} {v['raw']:+.3f}/{v['equal_length']:+.3f}" for k, v in o["per_seed"].items())
            print(f"  {label:40s} raw {fmt(o['raw'])}   eq {fmt(o['equal_length'])}   ({ps})")
        tok = {}
        for m, tags in BLEND_MODELS.items():
            got = [r for k in SEEDS if (r := cb.held(s, tags[k], cb.HELD))]
            tok[m] = st.mean(x["n_tokens"] for rows in got for x in rows) if len(got) == len(SEEDS) else None
        out["tokens"] = {"base": tokens(s, cb.BASE), **tok}
        print("  mean tokens: " + "  ".join(f"{m} {'-' if v is None else f'{v:.0f}'}" for m, v in out["tokens"].items()))
    res["missing"] = missing
    sc = res["scen"]
    done = lambda label: isinstance(sc.get(label), dict)
    need = [f"{m} vs base" for m in BLEND_MODELS] + ["blend lam 0.5 minus half-GRPO", "blend lam 0.5 minus half-length-aware"]
    if not all(done(x) for x in need):
        print("\nour 40 incomplete: no reading yet")
        return res
    m = lambda label, k: sc[label][k]["mean"]
    parents = {"G": (m("GRPO-DFM264 (lam 0) vs base", "raw"), m("GRPO-DFM264 (lam 0) vs base", "equal_length")),
               "L": (m("length-aware (lam 1) vs base", "raw"), m("length-aware (lam 1) vs base", "equal_length"))}
    line = line_test(parents, {lam: (m(f"blend lam {lam} vs base", "raw"), m(f"blend lam {lam} vs base", "equal_length"))
                               for lam in LAMS})
    control = control_reading(m("blend lam 0.5 minus half-GRPO", "equal_length"),
                              m("blend lam 0.5 minus half-length-aware", "raw"))
    t = sc["tokens"]
    order = ["GRPO-DFM264 (lam 0)", *[f"blend lam {lam}" for lam in LAMS], "length-aware (lam 1)"]
    res["reading (our 40)"] = r = {
        "parents recomputed": parents, "line test": {str(k): v for k, v in line.items()},
        "1 lam 0.5 above the line on both axes": line[0.5]["above_both"],
        "2 mean tokens fall with lam (3-seed means)": all(t[a] > t[b] for a, b in zip(order, order[1:])),
        "control reading": control, "main reading rule": blend_rule(line, control)}
    print(f"\nparents recomputed: GRPO-DFM264 raw {parents['G'][0]:+.3f} / eq {parents['G'][1]:+.3f}; "
          f"length-aware {parents['L'][0]:+.3f} / {parents['L'][1]:+.3f} (logged {LOGGED_PARENTS})")
    for lam, v in line.items():
        print(f"  lam {lam}: raw {v['raw']:+.3f} vs line {v['line_raw']:+.3f}, eq {v['eq']:+.3f} vs line "
              f"{v['line_eq']:+.3f} -> {'above on both' if v['above_both'] else 'not above on both'}")
    for k in ("1 lam 0.5 above the line on both axes", "2 mean tokens fall with lam (3-seed means)"):
        print(f"  expectation {k}: {'met' if r[k] else 'not met'}")
    print(f"  control reading: {control}\n  main reading rule: {r['main reading rule']}")
    return res


def blend_per_question() -> dict:
    """Per-question groups for the blend models, from the stored per-question probabilities (no rescoring)."""
    # per_question.readout computes its 2026-11-17 predictions, which look up these two models by their standard names
    name = {"GRPO-DFM264 (lam 0)": "GRPO-DFM264"}
    seeds = {name.get(m, m): t for m, t in BLEND_MODELS.items()} | {"length-only": LENGTH_ONLY}
    res = pq.readout(pq.FILES, seeds=seeds, also=cb.HELD)
    for s, label in pq.SETS.items():
        print(f"\n== {label}: gain vs base per question group, raw | equal length (3-seed mean)")
        for u, ms in res["units"].get(s, {}).get("group", {}).items():
            print(f"  {u}")
            for mname in BLEND_MODELS:
                v = ms[name.get(mname, mname)]
                print(f"     {mname:22s} raw {fmt(v['raw']) if v['raw']['n'] else 'n/a'}   "
                      f"eq {fmt(v['equal_length']) if v['equal_length']['n'] else 'n/a'}")
    print("missing:", res["missing"] or "nothing")
    return res


def blend_all() -> dict:
    """The held-out readout is kept even if the per-question part fails."""
    res = {"heldout": blend()}
    try:
        res["per_question"] = blend_per_question()
    except Exception as e:     # noqa: BLE001 - reported in the output, the pre-registered part stands
        res["per_question_error"] = repr(e)
        print(f"per-question part failed: {e!r}")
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
    lt = line_test(LOGGED_PARENTS, {0.5: (0.0205, 0.0145), 0.25: (0.0247, 0.0092), 0.75: (0.01, 0.01)})
    assert lt[0.5]["above_both"] and abs(lt[0.5]["line_raw"] - 0.0205) < 1e-12 and abs(lt[0.5]["line_eq"] - 0.0145) < 1e-12
    assert not lt[0.25]["above_both"] and not lt[0.75]["above_both"] and lt[0.75]["below_both_parents"] is False
    assert control_reading(0.01, 0.01).startswith("each half") and control_reading(0.01, -0.01) == "partial"
    assert control_reading(-0.01, 0.0).startswith("the blend behaves")
    up = {lam: {"above_both": True, "below_both_parents": False} for lam in LAMS}
    assert blend_rule(up, control_reading(0.01, 0.01)).startswith("weight averaging combines")
    assert blend_rule(up, "partial").startswith("above the line, explained")
    assert blend_rule({**up, 0.75: {"above_both": False, "below_both_parents": False}}, "partial").startswith("partial")
    assert blend_rule({**up, 0.75: {"above_both": False, "below_both_parents": True}}, "partial").startswith("averaging does not")
    assert BLEND[0.25][42] == "blend264-l025-s42-ckpt40" and BLEND[0.5][43] == "blend264-l050-s43-ckpt40"
    assert reading_rule_logodds({"mean": 0.012, "ci95": (0.001, 0.02)}).startswith("reviving")
    assert reading_rule_logodds({"mean": 0.012, "ci95": (-0.001, 0.02)}).startswith("between")
    assert reading_rule_logodds({"mean": 0.005, "ci95": (-0.01, 0.02)}).startswith("no detectable")
    assert reading_rule_logodds({"mean": -0.02, "ci95": (-0.04, 0.0)}).startswith("it hurts")
    assert LOGODDS[44] == "grpo264logodds-s44-ckpt40" and LOGODDS_RUN[42] == "grpo264logodds-s42"
    print("selftest ok: run 2's and run 3's reading rules at each threshold; refusal replies pooled over seeds per prompt; "
          "all models have seeds 42-44; blend line test, control reading and main rule at each branch; blend tags")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", choices=("runs", "classifier", "logodds", "per-question", "refusal", "blend"))
    ap.add_argument("--judge", default="pplx", help="pplx, or a panel judge's folder under heldout-panel/")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.mode:
        ap.error("a mode is required")
    res = {"runs": lambda: runs(a.judge), "classifier": lambda: classifier(a.judge), "logodds": logodds, "per-question": per_question,
           "refusal": refusal, "blend": blend_all}[a.mode]()
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
