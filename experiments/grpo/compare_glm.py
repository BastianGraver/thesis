"""Readout of GRPO on the GLM-generated dataset (exploratory, single seed, no prediction; decisions-log 2026-11-24).

GRPO-GLM (grpo-glm1050-s42) at checkpoints 40, 80, 160 and 260, judged with "dfm-scen" (pplx-decider, 4 answers per
prompt) on our 40 held-out prompts, DFM's test split and the 132 GLM test scenarios. Each model against base, paired
by prompt, raw and at equal length (compare_seeds.seed_row, the main analysis's method). Reading rule set before the
run: checkpoint 40 against GRPO-DFM264's spread over its 5 seeds at checkpoint 40, raw and at equal length; a value
inside it is "no clear difference". Gains on our 40 and DFM's test split count as general. Checkpoints 40 -> 260 are
one run's trend. Also: the training curve from trainer_state.json, and how many prompts in each set read as English
(a word-count heuristic), and the share of answers that read as English. Counts and means only, never answer text.

    PYTHONPATH=. python experiments/grpo/compare_glm.py --selftest
    PYTHONPATH=. python experiments/grpo/compare_glm.py --out data/grpo/heldout/glm1050-readout-20261125.json
    PYTHONPATH=. python experiments/grpo/compare_glm.py --judge dsv41flash   # a panel judge's re-scored files
"""

import argparse
import json
import re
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

BASE = "base-521b40b3"
SETS = {"scen": "our 40 held-out", "dfmtest": "DFM test split", "glmtest": "GLM test (132)"}
CKPTS = (40, 80, 160, 260)
GLM = {c: f"glm1050-ckpt{c}" for c in CKPTS}
GRPO264 = {42: "grpo264-ckpt40", 43: "grpo264-s43-ckpt40", 44: "grpo264-s44-ckpt40",
           45: "grpo264-s45-ckpt40", 46: "grpo264-s46-ckpt40"}
OTHERS = {"GRPO-DFM264 s42": "grpo264-ckpt40", "GRPO-DA112 s42": "run2a-ckpt40"}
RUN = paths.DATA / "grpo" / "grpo-glm1050-s42"
PANEL = paths.DATA / "grpo" / "heldout-panel"
FOLDER = HELD          # held-out files read; --judge points it at a panel judge's folder
PROMPT_SETS = {"GLM train (1,050)": HERE / "sets" / "glm1050-add-prompts.jsonl",
               "GLM test (132)": HERE / "sets" / "glmtest132-add-prompts.jsonl",
               "DFM train (264)": HERE / "sets" / "dfm264-add-prompts.jsonl",
               "DFM test split (40)": HERE / "sets" / "dfmtest-add-prompts.jsonl"}
DA = {"og", "er", "det", "jeg", "at", "en", "et", "til", "på", "ikke", "med", "som", "har", "af", "kan", "min",
      "mit", "hvordan", "hvad", "hvorfor", "skal", "vil", "der", "den", "om", "mig", "du", "jer", "være", "så"}
EN = {"the", "and", "is", "to", "i", "my", "what", "how", "of", "a", "you", "in", "it", "that", "should", "can",
      "do", "are", "with", "me", "why", "be", "this", "have", "for", "on", "your", "we", "an", "was"}


def language(text: str) -> str:
    """'da', 'en' or 'unclear' by counts of common function words; æ/ø/å count as Danish."""
    words = re.findall(r"[a-zæøå]+", text.lower())
    da = sum(w in DA for w in words) + 2 * len(re.findall(r"[æøå]", text.lower()))
    en = sum(w in EN for w in words)
    return "da" if da > en else "en" if en > da else "unclear"


def prompt_languages(f: Path) -> dict:
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    langs = [language(" ".join(m["content"] for m in r["prompt"] if m["role"] == "user")) for r in rows]
    return {"prompts": len(rows), **{k: langs.count(k) for k in ("da", "en", "unclear")}}


def english_answers() -> dict:
    """Per set and model: share of answers that read as English (compare_refusal.danish, as compare_baselines)."""
    tags = {"base": BASE, **{f"GRPO-GLM ckpt {c}": t for c, t in GLM.items()}, **OTHERS}
    out = {}
    for set_ in SETS:
        for m, t in tags.items():
            rows = held(set_, t)
            if rows:
                out.setdefault(set_, {})[m] = st.mean(float(not cr.danish(r["content"])) for r in rows if r.get("content"))
    return out


def against_base(set_: str, tag: str) -> dict | None:
    base, rows = held(set_, BASE, FOLDER), held(set_, tag, FOLDER)
    return seed_row(base, rows) if base is not None and rows is not None else None


def spread(set_: str) -> dict | None:
    # the panel judges scored GRPO-DFM264 seeds 42-44 only: the spread is over the seeds present (at least 2)
    rows = [r for r in (against_base(set_, t) for t in GRPO264.values()) if r is not None]
    if len(rows) < 2:
        return None
    raw, eq = [r["diff_mean"] for r in rows], [r["equal_length"]["gain"] for r in rows]
    return {"seeds": len(rows), "raw": [min(raw), max(raw)], "equal_length": [min(eq), max(eq)],
            "raw_mean": st.mean(raw), "equal_length_mean": st.mean(eq)}


def place(x: float, lo: float, hi: float) -> str:
    return "inside the spread" if lo <= x <= hi else "above the spread" if x > hi else "below the spread"


def curve(run: Path = RUN, window: int = 20) -> dict:
    """Training reward, answer length and dead-group share, mean over `window` steps ending at each checkpoint."""
    h = [g for g in json.loads((run / "trainer" / "checkpoint-260" / "trainer_state.json").read_text())["log_history"]
         if "reward" in g]
    out = {}
    for c in (window,) + CKPTS:
        part = [g for g in h if c - window < g["step"] <= c]
        out[c] = {k: st.mean(g[key] for g in part) for k, key in
                  (("reward", "reward"), ("length", "completions/mean_length"), ("dead_share", "d3/dead_share"))}
    return {"steps_logged": len(h), "window": window, "at_step": out}


def readout() -> dict:
    res = {"sets": {}, "prompt_languages": {k: prompt_languages(f) for k, f in PROMPT_SETS.items()},
           "english_answers": english_answers(), "training": curve()}
    for set_ in SETS:
        s = {"glm": {c: against_base(set_, t) for c, t in GLM.items()},
             "others": {k: against_base(set_, t) for k, t in OTHERS.items()},
             "grpo264_spread": spread(set_) if set_ != "glmtest" else None}
        r40, sp = s["glm"][40], s["grpo264_spread"]
        if r40 is not None and sp is not None:
            s["rule"] = {"raw": place(r40["diff_mean"], *sp["raw"]),
                         "equal_length": place(r40["equal_length"]["gain"], *sp["equal_length"])}
        res["sets"][set_] = s
    return res


def fmt(r: dict | None) -> str:
    if r is None:
        return "missing"
    e = r["equal_length"]
    return (f"{r['base_mean']:.3f} -> {r['other_mean']:.3f}  raw {r['diff_mean']:+.3f} [{r['ci95'][0]:+.3f}, "
            f"{r['ci95'][1]:+.3f}]  equal length {e['gain']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]  "
            f"len {r['base_len']:.0f} -> {r['other_len']:.0f}  ({r['prompts']} prompts, {r['scored']} scored)")


def show(res: dict) -> None:
    for set_, s in res["sets"].items():
        print(f"\n== {SETS[set_]} (gain against base)")
        for c, r in s["glm"].items():
            print(f"  GRPO-GLM ckpt {c:>3}: {fmt(r)}")
        for k, r in s["others"].items():
            print(f"  {k:>17}: {fmt(r)}")
        sp = s["grpo264_spread"]
        if sp:
            print(f"  GRPO-DFM264 {sp['seeds']} seeds, ckpt 40: raw [{sp['raw'][0]:+.3f}, {sp['raw'][1]:+.3f}]  equal length "
                  f"[{sp['equal_length'][0]:+.3f}, {sp['equal_length'][1]:+.3f}]")
        if "rule" in s:
            print(f"  reading rule, GRPO-GLM ckpt 40: raw {s['rule']['raw']}, equal length {s['rule']['equal_length']}")
    print("\n== prompt language (word-count heuristic)")
    for k, v in res["prompt_languages"].items():
        print(f"  {k}: {v}")
    print("\n== answers that read as English (compare_refusal's word check)")
    for set_, v in res["english_answers"].items():
        print(f"  {SETS[set_]}: " + ", ".join(f"{m} {100 * x:.0f}%" for m, x in v.items()))
    t = res["training"]
    print(f"\n== training ({t['steps_logged']} steps logged, mean over the {t['window']} steps up to each point)")
    for c, v in t["at_step"].items():
        print(f"  step {c:>3}: reward {v['reward']:.3f}  length {v['length']:.0f}  dead groups {v['dead_share']:.2f}")


def selftest() -> None:
    assert language("Hvordan skal jeg tale med min søn om det?") == "da"
    assert language("My car is making a squealing noise when I brake. What should I do?") == "en"
    assert language("OK") == "unclear"
    assert place(0.02, 0.01, 0.03) == "inside the spread" and place(0.04, 0.01, 0.03) == "above the spread"
    assert place(0.0, 0.01, 0.03) == "below the spread"
    row = lambda p, r, n: {"prompt_id": p, "reward": r, "n_tokens": n, "state": "ok"}
    base = [row(p, 0.5, 100) for p in "abc" for _ in range(2)]
    other = [row(p, 0.6 + 0.01 * i, 120 + i) for i, p in enumerate("abc") for _ in range(2)]
    r = seed_row(base, other)
    assert abs(r["diff_mean"] - 0.11) < 1e-9 and r["prompts"] == 3
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--judge", default=None, help="a panel judge: read data/grpo/heldout-panel/<judge>/")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.judge:
        global FOLDER
        FOLDER = PANEL / a.judge
        if not FOLDER.is_dir():
            raise SystemExit(f"no panel folder {FOLDER}")
        print(f"judge: {a.judge} ({FOLDER})")
    res = readout()
    show(res)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
