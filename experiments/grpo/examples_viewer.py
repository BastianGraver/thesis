"""Side-by-side answers on our 40 held-out prompts, for reading (catch-up guide Part D2).

Selection, fixed in code before reading: GRPO-DFM264's gain over base per prompt (pplx, mean of the scored answers,
seed 42): the 3 largest losses, 3 at the median, 3 largest gains, plus 1 prompt (closest to its class median) from
the largest class not yet covered. Shown per model: answer sample 0, its tokens and score, and the prompt's mean.
Writes one Markdown page into the vault (05-Writing/examples/). Not for raters: these prompts feed the human study.

    PYTHONPATH=. python experiments/grpo/examples_viewer.py --selftest
    PYTHONPATH=. python experiments/grpo/examples_viewer.py --out d2-light.md
"""

import argparse
import statistics as st
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from lib import paths

HERE = Path(__file__).resolve().parent
for d in ("ablations", "sft"):
    sys.path.insert(0, str(HERE.parent / d))
import compare_ablations as ca  # noqa: E402
import compare_baselines as cb  # noqa: E402
from train_d3 import usable_prompts  # noqa: E402

MODELS = {"base Mimir": "base-521b40b3", "GRPO-DFM264": "grpo264-ckpt40",
          "GRPO-DFM264, length-aware": "grpo264lenadj-s42-ckpt40"}
REF, TRAINED = "base Mimir", "GRPO-DFM264"
OUT_DIR = paths.VAULT / "05-Writing" / "examples"


def means(rows: list[dict]) -> dict:
    """prompt_id -> mean score of its scored answers."""
    by = {}
    for r in rows:
        if r.get("reward") is not None:
            by.setdefault(r["prompt_id"], []).append(r["reward"])
    return {p: st.mean(v) for p, v in by.items()}


def select(gain: dict, cls: dict) -> list[tuple[str, str]]:
    """[(prompt_id, role)] by the fixed rule; ties broken by prompt id, so the choice is the same on every run."""
    order = sorted(gain, key=lambda p: (gain[p], p))
    n = len(order)
    mid = (n - 3) // 2
    picked = ([(p, "largest loss") for p in order[:3]] + [(p, "median") for p in order[mid:mid + 3]]
              + [(p, "largest gain") for p in order[-3:]])
    covered = {cls[p] for p, _ in picked}
    sizes = Counter(cls[p] for p in order if cls[p] not in covered)
    if sizes:
        top = max(sizes.items(), key=lambda kv: (kv[1], kv[0]))[0]
        members = sorted((p for p in order if cls[p] == top), key=lambda p: (gain[p], p))
        med = st.median(gain[p] for p in members)
        extra = min(members, key=lambda p: (abs(gain[p] - med), p))
        picked.append((extra, f"class not yet covered ({top})"))
    return picked


def quote(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in text.strip().splitlines()) or "> (empty)"


def build() -> tuple[str, dict]:
    rows = {m: cb.held("scen", t) for m, t in MODELS.items()}
    missing = [MODELS[m] for m, r in rows.items() if r is None]
    if missing:
        sys.exit(f"held-out files missing: {missing}")
    mean = {m: means(r) for m, r in rows.items()}
    shared = sorted(set.intersection(*(set(v) for v in mean.values())))
    gain = {p: mean[TRAINED][p] - mean[REF][p] for p in shared}
    check = ca.pair("scen", MODELS[REF], MODELS[TRAINED])["diff_mean"]
    if abs(st.mean(gain[p] for p in sorted(set(mean[TRAINED]) & set(mean[REF]))) - check) > 1e-9:
        sys.exit(f"per-prompt gains do not reproduce the readout's mean ({check:+.4f})")
    prompts = usable_prompts()
    cls = {p: prompts[p]["class"] for p in shared}
    picked = select(gain, cls)
    first = {m: {r["prompt_id"]: r for r in rs if r["sample"] == 0} for m, rs in rows.items()}
    for p, _ in picked:
        absent = [m for m in MODELS if p not in first[m]]
        if absent:
            sys.exit(f"{p}: no answer sample 0 for {absent}")
    commit = subprocess.run(["git", "-C", str(paths.ROOT), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    out = ["---", "type: examples", "status: in-progress", "tags: [examples, part-d, held-out, length]", "---", "",
           "# Part D2 (light): base vs GRPO-DFM264 vs the length-aware model on our 40", "",
           f"Generated {date.today().isoformat()} by `experiments/grpo/examples_viewer.py` (code {commit}) from "
           + ", ".join(f"`heldout-scen-{t}.jsonl`" for t in MODELS.values()) + ".", "",
           "**Selection, fixed in code before reading:** GRPO-DFM264's gain over base per prompt (pplx, mean of the "
           "scored answers, seed 42): 3 largest losses, 3 at the median, 3 largest gains, plus 1 prompt from the "
           "largest class not yet covered. Answer shown: sample 0 of each model. Scores: pplx, \"dfm-scen\".", "",
           f"Mean gain over the {len(gain)} prompts: {st.mean(gain.values()):+.3f} (the readout's seed-42 figure). "
           "**Not for the human-study raters.**", ""]
    for i, (p, role) in enumerate(picked, 1):
        msgs = prompts[p]["prompt"]
        user = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        out += [f"## {i}. {p} ({cls[p]}): {role}, gain {gain[p]:+.3f}", "", "**Prompt**", "", quote(user), ""]
        for m in MODELS:
            r = first[m][p]
            score = "not scored (truncated)" if r.get("reward") is None else f"score {r['reward']:.3f}"
            out += [f"**{m}**: {r['n_tokens']} tokens, {score} (prompt mean {mean[m][p]:.3f})", "",
                    quote(r["content"]), ""]
        out += ["*Notes:*", "", ""]
    return "\n".join(out), {"picked": picked, "gain_mean": st.mean(gain.values()), "check": check}


def selftest() -> None:
    gain = {f"P{i:02d}": g for i, g in enumerate([-0.3, -0.2, -0.1, 0.0, 0.01, 0.02, 0.03, 0.1, 0.2, 0.3, 0.05, 0.04])}
    cls = {p: "A" for p in gain}
    cls.update({"P09": "B", "P03": "D", "P10": "D", "P11": "C"})
    got = select(gain, cls)
    roles = {p: r for p, r in got}
    assert [p for p, r in got if r == "largest loss"] == ["P00", "P01", "P02"]
    assert [p for p, r in got if r == "largest gain"] == ["P07", "P08", "P09"]
    assert [p for p, r in got if r == "median"] == ["P04", "P05", "P06"]   # positions 4-6 of 12 sorted
    # uncovered: D (P03 0.00, P10 0.05; median 0.025, tie -> lower id) beats C (one prompt)
    assert len(got) == 10 and roles.get("P03", "") == "class not yet covered (D)"
    assert select(gain, cls) == got
    assert quote("a\n\nb") == "> a\n>\n> b"
    print("selftest OK: losses, median, gains, uncovered class, deterministic, quoting")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="d2-light.md", help="file name under vault/05-Writing/examples/")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    text, info = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / a.out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR / a.out}: {len(info['picked'])} prompts; mean gain {info['gain_mean']:+.4f} "
          f"(readout {info['check']:+.4f})")
    for p, role in info["picked"]:
        print(f"  {p:28s} {role}")


if __name__ == "__main__":
    main()
