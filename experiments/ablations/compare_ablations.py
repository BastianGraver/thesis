"""Readout of the robustness ablations' first runs against their pre-registration (decisions-log 2026-11-10).

Judge "dfm-scen" on our 40 held-out prompts and DFM's test split, paired by prompt, raw and at equal length
(compare_seeds.seed_row). (1) Checkpoint curve, SFT / DPO side: epoch 1 against the final model, seeds with data.
(2) Budget match, SFT side: GRPO-264 against SFT-264 on GRPO's schedule, paired by seed. (3, 4) Length-only and random
reward (seed 42) against base and against GRPO-264's 3-seed mean, with the held-out answer lengths behind the
equal-length readout. (5) Seeds 42-46 through compare_baselines (judge and
refusal). Weight change per model, training checks, the hardware each run used. Each test is printed next to its
expectation and reading rule. Counts and means only, never answer text.

    python experiments/ablations/compare_ablations.py --selftest
    python experiments/ablations/compare_ablations.py --out data/ablations/readout-20261111.json
    python experiments/ablations/compare_ablations.py --judge dsv41flash   # a panel judge's re-scored files
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sft"))
sys.path.insert(0, str(HERE.parent / "grpo"))
import compare_baselines as cb  # noqa: E402
from compare_seeds import seed_row  # noqa: E402

SETS = cb.SETS
GRPO = {42: "grpo264-ckpt40", 43: "grpo264-s43-ckpt40", 44: "grpo264-s44-ckpt40",
        45: "grpo264-s45-ckpt40", 46: "grpo264-s46-ckpt40"}
SEEDS5 = {"SFT-264": {k: f"sft264-s{k}" for k in range(42, 47)},
          "DPO-264": {k: f"dpo264-s{k}" for k in range(42, 47)},
          "GRPO-264": GRPO}
BUDGET = {k: f"sft264c40-s{k}" for k in (42, 43, 44)}
# GRPO-264 trained again on 2026-11-16 (seeds 42-44, settings unchanged): not weight-identical to the originals, so the
# curve and the budget match's GRPO side use the rerun's own checkpoints (decisions-log 2026-11-16)
GRPO_R = {c: {k: f"grpo264r-s{k}-ckpt{c}" for k in (42, 43, 44)} for c in (20, 40, 60)}
CONTROLS = {"length-only reward": "grpo264len-s42-ckpt40", "random reward": "grpo264rand-s42-ckpt40"}
GRPO_MEAN3 = 0.029        # GRPO-264's 3-seed raw gain against base on our 40, as named in the pre-registration
LENGTH_ONLY = {k: f"grpo264len-s{k}-ckpt40" for k in (42, 43, 44)}
RUN2A = {42: "run2a-ckpt40", 43: "run2a-seed43-ckpt40", 44: "run2a-seed44-ckpt40"}
ONE_SEED = {"control": "run3ctrl-ckpt40", "SFT-1088": "sft1088-s42", "DPO-1088": "dpo1088-s42"}
WEIGHT = paths.DATA / "sft" / "weight-delta"
PANEL = paths.DATA / "grpo" / "heldout-panel"
FOLDER = cb.HELD          # held-out files read; --judge points it at a panel judge's folder


def pair(set_: str, a: str, b: str) -> dict | None:
    """b - a on one set, or None if either file is missing."""
    ra, rb = cb.held(set_, a, FOLDER), cb.held(set_, b, FOLDER)
    return seed_row(ra, rb) if ra is not None and rb is not None else None


def over_seeds(rows: dict) -> dict:
    return {"per_seed": {k: {"raw": v["diff_mean"], "equal_length": v["equal_length"]["gain"]} for k, v in rows.items()},
            "raw": cb.summary([v["diff_mean"] for v in rows.values()]),
            "equal_length": cb.summary([v["equal_length"]["gain"] for v in rows.values()])}


def within(x: dict, lim: float) -> bool:
    """Mean within ±lim and (with 2+ seeds) the interval covering 0."""
    return abs(x["mean"]) <= lim and (x["n"] < 2 or x["ci95"][0] <= 0 <= x["ci95"][1])


def budget_match() -> dict:
    print("\n== (2) budget match, SFT side: GRPO-264 (checkpoint 40) minus SFT-264 on GRPO's schedule, paired by seed")
    out = {}
    for s, label in SETS.items():
        c = over_seeds({k: r for k, t in BUDGET.items() if (r := pair(s, t, GRPO[k]))})
        own = over_seeds({k: r for k, t in BUDGET.items() if (r := pair(s, f"sft264-s{k}", t))})
        ok = c["raw"]["n"] and c["raw"]["mean"] > 0 and within(c["equal_length"], 0.02)
        out[s] = {"grpo_minus_sft_grpo_schedule": c, "sft_grpo_schedule_minus_sft264": own, "as_expected": bool(ok)}
        print(f"  {label}: " + cb.show_summary("raw", c["raw"]) + "  " + cb.show_summary("equal length", c["equal_length"])
              + f"  -> {'as expected' if ok else 'NOT as expected'} (raw > 0; equal length within ±0.02, n.s.)")
        print(f"    SFT on GRPO's schedule minus SFT-264, same seed: " + cb.show_summary("raw", own["raw"]) + "  "
              + cb.show_summary("equal length", own["equal_length"]))
    return out


def grpo_curve(budget: dict) -> dict:
    """GRPO side of the checkpoint curve and of the budget match (pre-registered 2026-11-10), on the rerun's own
    checkpoints 20 / 40 / 60; plus rerun minus original at checkpoint 40 (same seed, same settings)."""
    print("\n== (1) checkpoint curve, GRPO side: GRPO-264 rerun at checkpoints 20 / 40 / 60, seeds 42-44")
    out = {"vs_base": {}, "vs_sft": {}, "vs_dpo": {}, "rerun_minus_original_ckpt40": {}}
    for s, label in SETS.items():
        for key, ref in (("vs_base", lambda k: cb.BASE), ("vs_sft", lambda k: f"sft264-s{k}"),
                         ("vs_dpo", lambda k: f"dpo264-s{k}")):
            out[key][s] = {c: over_seeds({k: r for k, t in tags.items() if (r := pair(s, ref(k), t))})
                           for c, tags in GRPO_R.items()}
        out["rerun_minus_original_ckpt40"][s] = over_seeds(
            {k: r for k, t in GRPO_R[40].items() if (r := pair(s, GRPO[k], t))})
        vb = out["vs_base"][s]
        print(f"  {label}: against base, raw / equal length per checkpoint: " + "  ".join(
            f"{c}: {v['raw']['mean']:+.3f} / {v['equal_length']['mean']:+.3f} ({v['raw']['n']} seeds)"
            for c, v in vb.items() if v["raw"]["n"]))
        for c in GRPO_R:
            for key, name in (("vs_sft", "SFT-264"), ("vs_dpo", "DPO-264")):
                v = out[key][s][c]
                if v["raw"]["n"]:
                    print(f"    checkpoint {c} minus {name}: " + cb.show_summary("raw", v["raw"]) + "  "
                          + cb.show_summary("equal length", v["equal_length"]))
        rr = out["rerun_minus_original_ckpt40"][s]
        print(f"    rerun minus original at checkpoint 40, same seed: " + cb.show_summary("raw", rr["raw"]) + "  "
              + cb.show_summary("equal length", rr["equal_length"]) + "  per seed "
              + " ".join(f"{k}:{v['raw']:+.3f}" for k, v in rr["per_seed"].items()))
    exp = {}
    for s, label in SETS.items():
        vb = out["vs_base"][s]
        if not all(vb[c]["raw"]["n"] for c in (20, 60)):
            continue
        e = {"raw_rises_20_to_60": vb[60]["raw"]["mean"] > vb[20]["raw"]["mean"],
             "equal_length_change_20_to_60": vb[60]["equal_length"]["mean"] - vb[20]["equal_length"]["mean"]}
        for key in ("vs_sft", "vs_dpo"):
            v = out[key][s][60]
            e[f"{key}_ckpt60_raw_positive"] = v["raw"]["mean"] > 0
            e[f"{key}_ckpt60_equal_length_within_0.02_ns"] = within(v["equal_length"], 0.02)
        exp[s] = e
        print(f"  expectations, {label}: raw gain rises 20 -> 60 {'met' if e['raw_rises_20_to_60'] else 'not met'}; "
              f"equal-length gain 20 -> 60 {e['equal_length_change_20_to_60']:+.3f} (expected about flat); at 60 vs "
              f"SFT / DPO raw > 0 {'met' if e['vs_sft_ckpt60_raw_positive'] else 'not met'} / "
              f"{'met' if e['vs_dpo_ckpt60_raw_positive'] else 'not met'}, equal length within ±0.02 n.s. "
              f"{'met' if e['vs_sft_ckpt60_equal_length_within_0.02_ns'] else 'not met'} / "
              f"{'met' if e['vs_dpo_ckpt60_equal_length_within_0.02_ns'] else 'not met'}")
    out["expectations"] = exp
    print("\n== (2) budget match, GRPO side: rerun checkpoint 20 (sum of LR 2.0e-4) minus SFT-264 (1.75e-4), paired by seed")
    rule = {}
    for s, label in SETS.items():
        g = out["vs_sft"][s][20]
        sft_side = budget[s]["grpo_minus_sft_grpo_schedule"]["raw"]
        if not g["raw"]["n"]:
            continue
        both_le0 = g["raw"]["mean"] <= 0 and sft_side["mean"] <= 0
        rule[s] = {"grpo_side_raw": g["raw"]["mean"], "sft_side_raw": sft_side["mean"], "both_le_0": both_le0}
        print(f"  {label}: " + cb.show_summary("raw", g["raw"]) + "  " + cb.show_summary("equal length", g["equal_length"])
              + f"  | SFT side raw {sft_side['mean']:+.3f}")
    if len(rule) == len(SETS):
        attr = all(v["both_le_0"] for v in rule.values())
        print("  reading rule (raw <= 0 in the mean on both sets, GRPO and SFT side): "
              + ("met -> GRPO's raw edge is attributed to its larger budget" if attr
                 else "not met -> the raw edge is not attributed to budget alone"))
        rule["attributed_to_budget"] = attr
    out["budget_match_grpo_side"] = rule
    return out


def controls() -> dict:
    print("\n== (3, 4) length-only and random reward, seed 42, checkpoint 40: against base (prompt-level interval)")
    out = {}
    for name, tag in CONTROLS.items():
        out[name] = {}
        for s, label in SETS.items():
            vb, vg = pair(s, cb.BASE, tag), pair(s, GRPO[42], tag)
            if vb is None:
                print(f"  {name}, {label}: missing")
                continue
            out[name][s] = {"vs_base": {"raw": vb["diff_mean"], "ci95": vb["ci95"], "equal_length": vb["equal_length"]},
                            "minus_grpo264_s42": vg and {"raw": vg["diff_mean"], "ci95": vg["ci95"],
                                                          "equal_length": vg["equal_length"]["gain"]}}
            print(f"  {name:19s} {label:16s} raw {vb['diff_mean']:+.3f} [{vb['ci95'][0]:+.3f}, {vb['ci95'][1]:+.3f}]"
                  f"  equal length {vb['equal_length']['gain']:+.3f}"
                  + (f"  | minus GRPO-264 seed 42: raw {vg['diff_mean']:+.3f}, equal length {vg['equal_length']['gain']:+.3f}"
                     if vg else ""))
    ln, rd = out["length-only reward"].get("scen"), out["random reward"].get("scen")
    if ln:
        g = ln["vs_base"]["raw"]
        rule = ("judge adds little beyond length on this data" if abs(g - GRPO_MEAN3) <= 0.01 else
                "judge carries signal beyond length" if g < GRPO_MEAN3 - 0.01 else
                "above GRPO-264's mean by more than 0.01: not covered by the reading rule")
        exp = 0 < g < GRPO_MEAN3
        out["length-only reward"]["reading"] = {"rule": rule, "expected_raw_between_0_and_grpo": exp}
        print(f"  length-only, our 40: raw {g:+.3f} against GRPO-264's {GRPO_MEAN3:+.3f} -> reading rule: {rule}; "
              f"expectation (0 < raw < {GRPO_MEAN3}) {'met' if exp else 'not met'}")
    if rd:
        g = rd["vs_base"]["raw"]
        exp = abs(g) <= 0.01
        out["random reward"]["reading"] = {"expected_within_0.01": exp}
        print(f"  random reward, our 40: raw {g:+.3f} -> expectation (within ±0.01) {'met' if exp else 'not met'}"
              + ("" if exp else "; reading rule: GRPO's training dynamics alone move the score"))
    return out


def checkpoint_curve() -> dict:
    print("\n== (1) checkpoint curve, SFT / DPO side: epoch 1 minus final model (seeds with an epoch-1 file)")
    out = {}
    for m, pattern in (("SFT-264", "sft264-s{}"), ("DPO-264", "dpo264-s{}")):
        out[m] = {}
        for s, label in SETS.items():
            # seed 42's epoch-1 checkpoint was not kept; its rerun (2026-11-16, final weights within 7.5e-5 of the
            # original, relative, H module) stands in, against the original final model
            ep1 = lambda k: pattern.replace("264-", "264r-").format(k) + "-ep1" if k == 42 else pattern.format(k) + "-ep1"
            d = over_seeds({k: r for k in range(42, 47) if (r := pair(s, pattern.format(k), ep1(k)))})
            ok = d["raw"]["n"] and within(d["raw"], 0.01)
            out[m][s] = {**d, "as_expected": bool(ok)}
            print(f"  {m} {label:16s} seeds {sorted(d['per_seed'])}  " + cb.show_summary("raw", d["raw"]) + "  "
                  + cb.show_summary("equal length", d["equal_length"])
                  + f"  -> {'as expected' if ok else 'NOT as expected'} (within ±0.01)")
    return out


def length_overlap() -> dict:
    """Held-out answer lengths (tokens) of base, GRPO-264 and the controls: how far the equal-length readout of the
    length-only model must extrapolate. Truncated answers (1,280 tokens) are counted here but not judged."""
    print("\n== held-out answer lengths (tokens): overlap of the length-only model with base")
    tags = {"base": cb.BASE, **{f"GRPO-264 s{k}": GRPO[k] for k in (42, 43, 44)}, **CONTROLS,
            **{f"length-only s{k}": LENGTH_ONLY[k] for k in (43, 44)}}
    out = {}
    for s, label in SETS.items():
        rows = {name: r for name, t in tags.items() if (r := cb.held(s, t)) is not None}
        n = {name: np.array([r["n_tokens"] for r in rs]) for name, rs in rows.items()}
        trunc = {name: sum(r["state"] == "truncated" for r in rs) for name, rs in rows.items()}
        out[s] = {name: {"mean": float(v.mean()), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
                         "truncated": trunc[name], "n": len(v)} for name, v in n.items()}
        b, ln = n["base"], n["length-only reward"]
        out[s]["overlap"] = {"length_only_above_base_p90": float(np.mean(ln > np.percentile(b, 90))),
                             "base_at_or_above_length_only_median": float(np.mean(b >= np.median(ln)))}
        print(f"  {label}:")
        for name, v in out[s].items():
            if name != "overlap":
                print(f"    {name:20s} mean {v['mean']:5.0f}  median {v['median']:5.0f}  p90 {v['p90']:5.0f}  "
                      f"truncated {v['truncated']}/{v['n']}")
        o = out[s]["overlap"]
        print(f"    length-only answers above base's 90th percentile: {o['length_only_above_base_p90']:.0%}; "
              f"base answers at or above length-only's median: {o['base_at_or_above_length_only_median']:.0%}")
    return out


def missing_length_only() -> list[str]:
    return [f"heldout-{s}-{t}" for t in LENGTH_ONLY.values() for s in SETS if cb.held(s, t, FOLDER) is None]


def length_only_seeds(grpo_mean: float) -> dict:
    """Length-only reward over seeds 42-44 (decisions-log 2026-11-11): against base, and minus GRPO-264 of the same
    seed. Expected: raw on our 40 at least grpo_mean - 0.01; equal length minus GRPO within ±0.02, n.s."""
    print(f"\n== length-only reward, seeds with a file (pre-registered 2026-11-11; GRPO-264's mean {grpo_mean:+.3f})")
    out = {}
    for s, label in SETS.items():
        vb = over_seeds({k: r for k, t in LENGTH_ONLY.items() if (r := pair(s, cb.BASE, t))})
        vg = over_seeds({k: r for k, t in LENGTH_ONLY.items() if (r := pair(s, GRPO[k], t))})
        out[s] = {"vs_base": vb, "minus_grpo264": vg}
        print(f"  {label}: seeds {sorted(vb['per_seed'])}  vs base " + cb.show_summary("raw", vb["raw"]) + "  "
              + cb.show_summary("equal length", vb["equal_length"]))
        print("    minus GRPO-264, same seed: " + cb.show_summary("raw", vg["raw"]) + "  "
              + cb.show_summary("equal length", vg["equal_length"]))
    vb, vg = out["scen"]["vs_base"], out["scen"]["minus_grpo264"]
    if vb["raw"]["n"]:
        g = vb["raw"]["mean"]
        rule = ("raw score reachable by length alone" if g >= grpo_mean - 0.01 else
                "judge carries signal beyond length (seed 42 an outlier)")
        exp = {"raw_at_least_grpo_minus_0.01": g >= grpo_mean - 0.01,
               "equal_length_minus_grpo_within_0.02": bool(vg["equal_length"]["n"]) and within(vg["equal_length"], 0.02)}
        out["reading"] = {"seeds": vb["raw"]["n"], "rule": rule, "expected": exp}
        print(f"  our 40, {vb['raw']['n']} seeds: raw {g:+.3f} -> reading rule: {rule}; expectations "
              + ", ".join(f"{k} {'met' if v else 'not met'}" for k, v in exp.items()))
    return out


def missing_exploratory() -> list[str]:
    tags = list(RUN2A.values()) + list(ONE_SEED.values())
    return [f"heldout-{s}-{t}" for t in tags for s in SETS if cb.held(s, t, FOLDER) is None]


def exploratory() -> dict:
    """Not pre-registered (decisions-log 2026-11-11): run 2a (seeds 42-44) against base and minus GRPO-264 of the
    same seed; the control and the 1,088 models (one seed) against base and minus GRPO-264 seed 42."""
    print("\n== exploratory: Bastian's corpus and 4x DFM's written data (not pre-registered)")
    out = {}
    for s, label in SETS.items():
        vb = over_seeds({k: r for k, t in RUN2A.items() if (r := pair(s, cb.BASE, t))})
        vg = over_seeds({k: r for k, t in RUN2A.items() if (r := pair(s, GRPO[k], t))})
        out[s] = {"run 2a": {"vs_base": vb, "minus_grpo264": vg}}
        print(f"  {label}: run 2a, seeds {sorted(vb['per_seed'])}  vs base " + cb.show_summary("raw", vb["raw"])
              + "  " + cb.show_summary("equal length", vb["equal_length"]))
        print("    minus GRPO-264, same seed: " + cb.show_summary("raw", vg["raw"]) + "  "
              + cb.show_summary("equal length", vg["equal_length"]))
        for name, t in ONE_SEED.items():
            rb, rg = pair(s, cb.BASE, t), pair(s, GRPO[42], t)
            out[s][name] = {"vs_base": rb, "minus_grpo264_s42": rg}
            if rb:
                print(f"    {name:9s} vs base {cb.fmt(rb)}")
            if rg:
                print(f"    {name:9s} minus GRPO-264 s42 {rg['diff_mean']:+.3f} [{rg['ci95'][0]:+.3f}, "
                      f"{rg['ci95'][1]:+.3f}]  equal length {rg['equal_length']['gain']:+.3f}")
    return out


def length_slope() -> dict:
    """The judge's score per unit of log answer length (equal-length regression), GRPO-264 seeds 42-44 vs base."""
    out = {}
    for s, label in SETS.items():
        v = [r["equal_length"]["per_log_length"] for k in (42, 43, 44) if (r := pair(s, cb.BASE, GRPO[k]))]
        out[s] = {"seeds": len(v), "mean": sum(v) / len(v) if v else None}
    print("\n== length slope (score per unit of log length): " + "; ".join(
        f"{SETS[s]} {v['mean']:+.3f} ({v['seeds']} seeds)" for s, v in out.items() if v["mean"] is not None))
    return out


def panel(judge: str, out: Path | None) -> None:
    """The readout for a panel judge: same answers, same contrasts, that judge's own scale."""
    global FOLDER
    FOLDER = PANEL / judge
    if not FOLDER.is_dir():
        raise SystemExit(f"no re-scored files in {FOLDER}")
    print(f"panel judge {judge}: files in {FOLDER}")
    res = {"judge": judge}
    res["seeds"], miss = cb.seed_scores(folder=FOLDER)
    grpo_mean = res["seeds"]["scen"]["vs base"]["GRPO-264"]["raw"]["mean"]
    res["length_only"] = length_only_seeds(grpo_mean)
    res["length_slope"] = length_slope()
    res["exploratory"] = exploratory()
    res["missing"] = sorted(set(miss + missing_length_only() + missing_exploratory()))
    print("\n== not there yet: " + (", ".join(res["missing"]) or "nothing"))
    out = out or paths.DATA / "judge-panel" / f"readout-{judge}.json"
    out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def weight_change() -> dict:
    print("\n== weight change against base: relative change ||delta|| / ||theta|| per group")
    out = {}
    for f in sorted(WEIGHT.glob("*.json")):
        groups = json.loads(f.read_text())["pairs"][0]["groups"]
        out[f.stem] = {g: v["relative_change"] for g, v in groups.items()}
        print(f"  {f.stem:16s} " + "  ".join(f"{g} {v:.2e}" for g, v in out[f.stem].items()))
    return out


def hardware() -> dict:
    """GPU of every held-out file from the 2026-11-10 runs. The generation batch is not in the meta: 20 on the H100
    (h100-chain-20261110.sh), 10 on the RTX (rtx-ckpt-chain-20261110.sh), 40 for every earlier evaluation."""
    out = {}
    for f in sorted(cb.HELD.glob("heldout-*.meta.json")):
        if any(t in f.name for t in ("sft264c40", "-s45", "-s46", "grpo264len", "grpo264rand", "-ep1")):
            gpu = json.loads(f.read_text()).get("gpu")
            out[f.name] = {"gpu": gpu, "batch": 10 if "-ep1" in f.name else 20}
    combos = sorted({(v["gpu"], v["batch"]) for v in out.values()}, key=str)
    print("\n== hardware and generation batch of the new held-out files (batch from the chain scripts; earlier "
          "evaluations: 40): " + "; ".join(f"{g}, batch {b}" for g, b in combos))
    return out


def selftest() -> None:
    assert within({"n": 3, "mean": 0.01, "ci95": [-0.01, 0.03]}, 0.02)
    assert not within({"n": 3, "mean": 0.01, "ci95": [0.005, 0.015]}, 0.02)
    assert not within({"n": 3, "mean": 0.03, "ci95": [-0.01, 0.07]}, 0.02)
    assert within({"n": 1, "mean": -0.005}, 0.01)
    rows = {42: {"diff_mean": 0.02, "equal_length": {"gain": 0.0}}, 43: {"diff_mean": 0.04, "equal_length": {"gain": 0.01}}}
    o = over_seeds(rows)
    assert o["raw"]["n"] == 2 and abs(o["raw"]["mean"] - 0.03) < 1e-12 and o["per_seed"][43]["equal_length"] == 0.01
    print("selftest ok: the within-margin rule (mean and interval), summaries over seeds")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--judge", default=None, help="a panel judge: read data/grpo/heldout-panel/<judge>/")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.judge:
        return panel(args.judge, args.out)
    res = {"checkpoint_curve": checkpoint_curve(), "budget_match": budget_match()}
    res["grpo_curve"] = grpo_curve(res["budget_match"])
    res |= {"controls": controls(), "length_only_seeds": length_only_seeds(GRPO_MEAN3), "lengths": length_overlap(),
            "exploratory": exploratory()}
    print("\n== (5) seeds 42-46 (extension of the 2026-11-09 pre-registration)")
    res["seeds5"], miss = cb.seed_scores(seeds=SEEDS5)
    res["seeds5_refusal"], miss_r = cb.seed_refusal(seeds=SEEDS5)
    for s, label in SETS.items():
        for b in ("SFT-264", "DPO-264"):
            c = res["seeds5"][s]["clean"][f"GRPO-264 vs {b}"]
            ok = c["raw"]["n"] and c["raw"]["mean"] > 0 and within(c["equal_length"], 0.02)
            excl = c["raw"]["n"] > 1 and c["raw"]["ci95"][0] > 0
            print(f"  {label}, GRPO-264 vs {b}: {'as expected' if ok else 'NOT as expected'}; "
                  f"5-seed raw interval {'excludes' if excl else 'includes'} 0")
    res["weight_change"] = weight_change()
    res["training"] = {r: cb.sft_training(r) for r in list(BUDGET.values()) + ["sft264-s45", "dpo264-s45", "sft264-s46", "dpo264-s46"]}
    res["training"].update({r: cb.grpo_training(r) for r in ("grpo264len-s42", "grpo264rand-s42", "grpo-dfm264-s45", "grpo-dfm264-s46")})
    print("\n== training")
    for r, t in res["training"].items():
        print(f"  {r:16s} {json.dumps(t, default=str)[:220]}")
    res["hardware"] = hardware()
    res["missing"] = sorted(set(miss + miss_r + missing_length_only() + missing_exploratory()))
    print("\n== not there yet: " + (", ".join(res["missing"]) or "nothing"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
