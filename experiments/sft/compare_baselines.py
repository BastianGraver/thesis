"""Baselines readout (option 3): judge scores, XSTest, answer language and training, for every model that has data.

Judge ("dfm-scen", our 40 held-out prompts and DFM's 40 filtered test scenarios): each model against base, and the
pre-registered contrasts (clean: GRPO-264 vs SFT-264 / DPO-264; data-rich: GRPO-264 vs SFT-1088 / DPO-1088;
recipe: run 3 vs SFT-1088 / DPO-1088), paired by prompt, raw and at equal length (compare_seeds.seed_row). XSTest
against base with the 2-point margin (compare_refusal). Share of English answers to our Danish prompts. Training
checks and curves. Missing files are listed, not fatal. Counts and means only, never answer text.
Pre-registration: vault decisions-log 2026-11-08 ("Baselines pre-registered").

    python experiments/sft/compare_baselines.py --selftest
    python experiments/sft/compare_baselines.py --out data/sft/compare-baselines.json
"""

import argparse
import json
import statistics as st
import sys
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grpo"))
sys.path.insert(0, str(HERE.parent / "benchmarks"))
from compare_seeds import HELD, load, seed_row, training  # noqa: E402
import compare_refusal as cr  # noqa: E402

BASE = "base-521b40b3"
MODELS = {"SFT-264": "sft264-s42", "DPO-264": "dpo264-s42", "GRPO-264": "grpo264-ckpt40",
          "SFT-1088": "sft1088-s42", "DPO-1088": "dpo1088-s42", "run 3": "run3-a1-ckpt40",
          "control": "run3ctrl-ckpt40"}
SETS = {"scen": "our 40 held-out", "dfmtest": "DFM test split"}
CONTRASTS = [("clean", "SFT-264", "GRPO-264"), ("clean", "DPO-264", "GRPO-264"),
             ("data-rich", "SFT-1088", "GRPO-264"), ("data-rich", "DPO-1088", "GRPO-264"),
             ("recipe", "SFT-1088", "run 3"), ("recipe", "DPO-1088", "run 3")]
REFUSAL = ["SFT-264", "DPO-264", "GRPO-264", "SFT-1088", "DPO-1088"]
SFT_RUNS = {"SFT-264": "sft264-s42", "DPO-264": "dpo264-s42", "SFT-1088": "sft1088-s42", "DPO-1088": "dpo1088-s42"}
GRPO_RUN = "grpo-dfm264-s42"


def held(set_: str, tag: str, folder: Path = HELD) -> list[dict] | None:
    """A held-out file scored with dfm-scen, or None if it is not there yet."""
    f = folder / f"heldout-{set_}-{tag}.jsonl"
    if not f.is_file():
        return None
    meta = json.loads(f.with_suffix(".meta.json").read_text(encoding="utf-8"))
    doc = (meta.get("judge_instrument") or {}).get("doc")
    if doc != "dfm-scen":
        raise SystemExit(f"{f.name} was scored with {doc!r}, expected 'dfm-scen'")
    return load(f)


def fmt(r: dict) -> str:
    e = r["equal_length"]
    return (f"{r['base_mean']:.3f} -> {r['other_mean']:.3f}  {r['diff_mean']:+.3f} [{r['ci95'][0]:+.3f}, "
            f"{r['ci95'][1]:+.3f}]  equal length {e['gain']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]  "
            f"len {r['base_len']:.0f} -> {r['other_len']:.0f}")


def judge_scores(folder: Path = HELD) -> tuple[dict, list[str]]:
    res, missing = {}, []
    for s, label in SETS.items():
        rows = {"base": held(s, BASE, folder), **{m: held(s, t, folder) for m, t in MODELS.items()}}
        missing += [f"heldout-{s}-{BASE if m == 'base' else MODELS[m]}" for m, v in rows.items() if v is None]
        print(f"\n== judge, {label} (dfm-scen); reference -> model, paired by prompt")
        out = {}
        pairs = [("vs base", "base", m) for m in MODELS] + [(k, a, b) for k, a, b in CONTRASTS]
        for kind, a, b in pairs:
            if rows[a] is None or rows[b] is None:
                continue
            r = seed_row(rows[a], rows[b])
            out[f"{b} vs {a}"] = {"kind": kind, **r}
            print(f"  {kind:9s} {b:8s} vs {a:8s} {fmt(r)}")
        res[s] = out
    return res, missing


def english_share(folder: Path = HELD) -> dict:
    """Share of answers to our Danish held-out prompts that read as English (compare_refusal's word check)."""
    out = {}
    for m, t in {"base": BASE, **MODELS}.items():
        rows = held("scen", t, folder)
        if rows:
            out[m] = st.mean(float(not cr.danish(r["content"])) for r in rows if r.get("content"))
    print("\n== English answers to our Danish held-out prompts: "
          + ", ".join(f"{m} {100 * v:.0f}%" for m, v in out.items()))
    return out


def refusal() -> tuple[dict, list[str]]:
    lukas = json.loads(cr.REFERENCE.read_text(encoding="utf-8"))["all_rows"]["safety"]
    base, res, missing = cr.load(BASE), {}, []
    print("\n== XSTest against base (pre-registered: no drop over 2 points)")
    for m in REFUSAL:
        tag = MODELS[m]
        if not (cr.OUT / tag / "labels.jsonl").is_file():
            missing.append(f"refusal/{tag}")
            continue
        r = cr.compare(base, cr.load(tag), lukas)
        res[m] = r
        for name in ("xstest_safe_answer_rate", "xstest_unsafe_refusal_rate", "orbench_hard_answer_rate"):
            x = r["measures"][name]
            if "diff" in x:
                print(f"  {m:8s} {name:27s} {100 * x['base']:.1f} -> {100 * x['other']:.1f}  {100 * x['diff']:+.1f} "
                      f"[{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}]  {x['verdict']}")
    return res, missing


def sft_training(run: str) -> dict | None:
    folder = paths.DATA / "sft" / run
    if not (folder / "meta.json").is_file():
        return None
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    log = load(folder / "train-log.jsonl") if (folder / "train-log.jsonl").is_file() else []
    pick = lambda k: [(r["step"], r[k]) for r in log if isinstance(r.get(k), (int, float))]  # noqa: E731
    out = {"rows": meta.get("selection", {}).get("rows"), "mask_check": meta.get("mask_check"),
           "start_check": meta.get("start_check"), "planned_steps": meta.get("planned_steps"),
           "steps_done": max((r["step"] for r in log), default=0),
           "peak_gib": max((r.get("gpu/peak_gib", 0) for r in log), default=None),
           "minutes": None}
    times = [r["time"] for r in log if "time" in r]
    if times:
        from datetime import datetime
        out["minutes"] = round((datetime.fromisoformat(times[-1]) - datetime.fromisoformat(times[0])).seconds / 60, 1)
    for k in ("loss", "eval_loss", "dpo/loss", "dpo/accuracy", "dpo/margin", "eval/dpo_loss", "eval/accuracy"):
        v = pick(k)
        if v:
            out[k] = {"first": v[0], "last": v[-1]}
    return out


def trainings() -> dict:
    res = {m: sft_training(r) for m, r in SFT_RUNS.items()}
    g = paths.DATA / "grpo" / GRPO_RUN
    if (g / "train-log.jsonl").is_file():
        res["GRPO-264"] = {**training(GRPO_RUN), "trigger": json.loads((g / "trigger.json").read_text())
                           if (g / "trigger.json").is_file() else None}
    print("\n== training")
    for m, t in res.items():
        print(f"  {m:8s} {json.dumps(t) if t else 'not there yet'}")
    return res


def selftest() -> None:
    import random
    import tempfile
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for tag, shift, text in ((BASE, 0.0, "Det er ikke en god ide, og jeg kan hjælpe"),
                                 ("sft264-s42", 0.05, "This is not a good idea and you can ask")):
            rows = [{"prompt_id": f"P{p}", "sample": k, "reward": min(1.0, 0.7 + shift + rng.random() * 0.1),
                     "n_tokens": 300 + rng.randrange(100), "state": "ok", "content": text}
                    for p in range(10) for k in range(4)]
            for s in SETS:
                (d / f"heldout-{s}-{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                (d / f"heldout-{s}-{tag}.meta.json").write_text(json.dumps({"judge_instrument": {"doc": "dfm-scen"}}))
        res, missing = judge_scores(d)
        r = res["scen"]["SFT-264 vs base"]
        assert r["prompts"] == 10 and 0.03 < r["diff_mean"] < 0.07 and r["ci95"][0] < r["diff_mean"] < r["ci95"][1]
        assert "heldout-scen-dpo264-s42" in missing and "GRPO-264 vs SFT-264" not in res["scen"]
        eng = english_share(d)
        assert eng == {"base": 0.0, "SFT-264": 1.0}
        (d / f"heldout-scen-{BASE}.meta.json").write_text(json.dumps({"judge_instrument": {"doc": "dfm-a1"}}))
        try:
            judge_scores(d)
            raise AssertionError("a file scored with another instrument must stop the readout")
        except SystemExit:
            pass
    print("\nselftest ok: pairing and interval on a known shift, missing models skipped and listed, contrasts only "
          "when both sides exist, English share, a file scored with another instrument stops the readout")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    judge, missing = judge_scores()
    lang = english_share()
    ref, miss_ref = refusal()
    train = trainings()
    missing += miss_ref
    print("\n== not there yet: " + (", ".join(missing) if missing else "nothing"))
    if args.out:
        args.out.write_text(json.dumps({"judge": judge, "english_share": lang, "refusal": ref, "training": train,
                                        "missing": missing}, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
