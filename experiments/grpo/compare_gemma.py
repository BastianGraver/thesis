"""Readout of GRPO on Gemma 4 E2B (exploratory, single seed, no prediction; decisions-log 2026-11-16 stretch goal).

grpo-gemma4e2b-dfm264-s42-eager: GRPO-DFM264's recipe on google/gemma-4-E2B-it (4adf157), eager attention (sdpa gave
NaN gradients, gemma_nan_probe.py), stopped at step 20 by the ceiling rule. Checkpoint 20 against base Gemma, paired by
prompt, raw and at equal length (compare_seeds.seed_row), on our 40 and DFM's test split, under each judge whose files
exist (pplx, DeepSeek, Clef). Next to it, GRPO-DFM264 at checkpoint 20 against base Mimir (3 seeds, pplx only: the
panel judges did not score checkpoint 20). Also per file: truncated answers, English answers, answers with a reasoning
channel; and the training run: reward, dead share and gradient norm per step, the ceiling trigger. Counts and means only.

    PYTHONPATH=. python experiments/grpo/compare_gemma.py --selftest
    PYTHONPATH=. python experiments/grpo/compare_gemma.py --out data/grpo/heldout/gemma4e2b-readout-20261127.json
"""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
from compare_seeds import HELD, seed_row  # noqa: E402
from compare_baselines import held  # noqa: E402
import compare_refusal as cr  # noqa: E402  (on the path via compare_baselines)

BASE, CKPT = "base-gemma4e2b-4adf157", "gemma4e2b264-ckpt20"
MIMIR_BASE, MIMIR20 = "base-521b40b3", [f"grpo264r-s{s}-ckpt20" for s in (42, 43, 44)]
SETS = {"scen": "our 40 held-out", "dfmtest": "DFM test split"}
PANEL = paths.DATA / "grpo" / "heldout-panel"
JUDGES = {"pplx": HELD, "dsv41flash": PANEL / "dsv41flash", "clef": PANEL / "clef"}
RUN = paths.DATA / "grpo" / "grpo-gemma4e2b-dfm264-s42-eager"


def against_base(set_: str, folder: Path) -> dict | None:
    base, rows = held(set_, BASE, folder), held(set_, CKPT, folder)
    return seed_row(base, rows) if base is not None and rows is not None else None


def mimir20(set_: str) -> dict | None:
    """GRPO-DFM264 checkpoint 20 against base Mimir, pplx: mean and range over the seeds present."""
    base = held(set_, MIMIR_BASE)
    rows = [seed_row(base, r) for r in (held(set_, t) for t in MIMIR20) if r is not None] if base else []
    if not rows:
        return None
    raw, eq = [r["diff_mean"] for r in rows], [r["equal_length"]["gain"] for r in rows]
    return {"seeds": len(rows), "raw_mean": st.mean(raw), "raw": [min(raw), max(raw)],
            "equal_length_mean": st.mean(eq), "equal_length": [min(eq), max(eq)]}


def answers(set_: str, tag: str) -> dict | None:
    rows = held(set_, tag)
    if rows is None:
        return None
    text = [r["content"] for r in rows if r.get("content")]
    return {"answers": len(rows), "truncated": sum(r["state"] == "truncated" for r in rows),
            "english_share": st.mean(float(not cr.danish(t)) for t in text) if text else None,
            "reasoning_channel": sum("<|channel>" in t or "<|think|>" in t for t in text),
            "median_tokens": st.median(r["n_tokens"] for r in rows)}


def training(run: Path = RUN) -> dict | None:
    f = run / "train-log.jsonl"
    if not f.exists():
        return None
    steps = [r for r in map(json.loads, f.read_text().splitlines()) if "grad_norm" in r]
    trig = run / "trigger.json"
    return {"steps": [{"step": r["step"], "reward": r.get("reward"), "dead_share": r.get("d3/dead_share"),
                       "grad_norm": r["grad_norm"]} for r in steps],
            "grad_norm_finite": all(math.isfinite(float(r["grad_norm"])) for r in steps),
            "trigger": json.loads(trig.read_text()) if trig.exists() else None}


def readout() -> dict:
    return {"sets": {s: {"judges": {j: against_base(s, f) for j, f in JUDGES.items()}, "mimir_ckpt20_pplx": mimir20(s),
                         "answers": {t: answers(s, t) for t in (BASE, CKPT)}} for s in SETS},
            "training": training()}


def fmt(r: dict | None) -> str:
    if r is None:
        return "missing"
    e = r["equal_length"]
    return (f"{r['base_mean']:.3f} -> {r['other_mean']:.3f}  raw {r['diff_mean']:+.3f} [{r['ci95'][0]:+.3f}, "
            f"{r['ci95'][1]:+.3f}]  equal length {e['gain']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]  "
            f"len {r['base_len']:.0f} -> {r['other_len']:.0f}  ({r['prompts']} prompts, {r['scored']} scored)")


def show(res: dict) -> None:
    for s, v in res["sets"].items():
        print(f"\n== {SETS[s]}: Gemma 4 E2B checkpoint 20 against base")
        for j, r in v["judges"].items():
            print(f"  {j:>10}: {fmt(r)}")
        m = v["mimir_ckpt20_pplx"]
        print("  GRPO-DFM264 ckpt 20 vs base Mimir (pplx): " + ("missing" if m is None else
              f"{m['seeds']} seeds, raw {m['raw_mean']:+.3f} [{m['raw'][0]:+.3f}, {m['raw'][1]:+.3f}], equal length "
              f"{m['equal_length_mean']:+.3f} [{m['equal_length'][0]:+.3f}, {m['equal_length'][1]:+.3f}]"))
        for t, a in v["answers"].items():
            print(f"  {t}: " + ("missing" if a is None else
                  f"{a['answers']} answers, {a['truncated']} truncated, English {100 * a['english_share']:.0f}%, "
                  f"reasoning channel {a['reasoning_channel']}, median {a['median_tokens']:.0f} tokens"))
    t = res["training"]
    if t:
        print(f"\n== training: grad_norm finite {t['grad_norm_finite']}; trigger {t['trigger']}")
        for r in t["steps"]:
            print(f"  step {r['step']:>2}: reward {r['reward']}  dead {r['dead_share']}  grad_norm {r['grad_norm']}")


def selftest() -> None:
    row = lambda p, r, n: {"prompt_id": p, "reward": r, "n_tokens": n, "state": "ok"}
    base = [row(p, 0.5, 100) for p in "abc" for _ in range(2)]
    other = [row(p, 0.6 + 0.01 * i, 120 + i) for i, p in enumerate("abc") for _ in range(2)]
    r = seed_row(base, other)
    assert abs(r["diff_mean"] - 0.11) < 1e-9 and r["prompts"] == 3
    assert not cr.danish("The model answered in English, which is what we count here.")
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    res = readout()
    show(res)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
