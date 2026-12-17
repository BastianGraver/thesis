"""Appendix figure: GRPO-DFM264's training reward per generation round, raw and relative to base, and answer length.

Reads data/grpo/reward-curve.json (experiments/grpo/reward_curve.py; decisions-log 2026-11-17) and writes
paper/figures/training-reward.pdf. Three stacked panels sharing the round axis: mean of the seeds stored in the
curve (42-46) with a min-max band. Plots stored values only; --check prints the numbers the log entry quotes.

    /Users/bastiangraver/venvs/thesis/bin/python -I experiments/paper-numbers/plot_training_reward.py
    /Users/bastiangraver/venvs/thesis/bin/python -I experiments/paper-numbers/plot_training_reward.py --check
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lib import paths  # noqa: E402

CURVE = paths.DATA / "grpo" / "reward-curve.json"
OUT = paths.ROOT.parent / "paper" / "figures" / "training-reward.pdf"
INK, BAND, GRID = "#2b4a6f", "#c9d6e6", "#d9d9d9"

PANELS = [("raw", "Reward"), ("adj", "Reward\nminus base"), ("length", "Tokens")]


def check(d: dict) -> None:
    g = d["GRPO-264"]
    print("seeds in curve:", g["curve"]["seeds"])
    for run, s in g["per_seed_summary"].items():
        t = s["adj_trend"]
        print(f"{run}: adj first10 {s['adj_first10']:+.3f} last10 {s['adj_last10']:+.3f} "
              f"trend {t['over_run']:+.3f} (SE {t['se']:.3f}) corr raw~base {s['corr_raw_base_level']:.2f}")


def plot(d: dict) -> None:
    c = d["GRPO-264"]["curve"]
    x = c["round"]
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 1, figsize=(3.2, 3.6), sharex=True, constrained_layout=True)
    for ax, (key, label) in zip(axes, PANELS):
        s = c[key]
        ax.fill_between(x, s["min"], s["max"], color=BAND, linewidth=0)
        ax.plot(x, s["mean"], color=INK, linewidth=1.2)
        if key == "adj":
            ax.axhline(0, color="#7f7f7f", linewidth=0.6, linestyle="--")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, linewidth=0.4)
        ax.tick_params(length=2)
    axes[-1].set_xlabel("Generation round")
    axes[-1].set_xlim(x[0], x[-1])
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print("wrote", OUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    d = json.loads(CURVE.read_text())
    assert len(d["GRPO-264"]["curve"]["round"]) == 30
    check(d)
    if not args.check:
        plot(d)


if __name__ == "__main__":
    main()
