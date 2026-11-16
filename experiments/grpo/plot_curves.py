"""Figures for the training-reward question and the length readout, as PNGs in code/plots/ (drafts, not the thesis style).

Reads data/grpo/reward-curve.json (reward_curve.py), data/ablations/readout-<date>.json (compare_ablations.py --out)
and data/sft/weight-delta/*.json (weight_delta.py). A figure whose data is not there yet is skipped and named.
Plan: decisions-log 2026-11-16. Needs the "plots" extra (matplotlib).

    python experiments/grpo/plot_curves.py
    python experiments/grpo/plot_curves.py --readout data/ablations/readout-20261116.json
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lib import paths  # noqa: E402

# Okabe-Ito, colour-blind safe; one colour per run or method, the same in every figure
C = {"GRPO-264": "#0072B2", "run 2a": "#D55E00", "SFT-264": "#009E73", "DPO-264": "#CC79A7",
     "length-only": "#E69F00", "base": "#999999"}
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "legend.frameon": False})
# reported names (decisions-log 2026-11-16); data keys stay as reward_curve.py / compare_ablations.py write them
NAME = {"GRPO-264": "GRPO-DFM264", "run 2a": "GRPO-DA112", "SFT-264": "SFT-DFM264", "DPO-264": "DPO-DFM264",
        "length-only": "GRPO-DFM264\nlength-only"}
SETS = {"scen": "our 40 held-out (Danish)", "dfmtest": "DFM test split (English)"}


def band(ax, x, s, colour, label, dots=True):
    """Mean per round as dots, the 5-round moving average as a line, min-max over seeds as a band."""
    ax.fill_between(x, s["min"], s["max"], color=colour, alpha=0.15, linewidth=0)
    if dots:
        ax.plot(x, s["mean"], "o", ms=2.5, color=colour, alpha=0.6)
    ax.plot(x, s["moving5"], "-", lw=1.8, color=colour, label=label)


def fig_raw(rc, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for run in ("GRPO-264", "run 2a"):
        c = rc[run]["curve"]
        band(ax, c["round"], c["raw"], C[run], f"{NAME[run]} ({len(c['seeds'])} seeds)")
    ax.set(xlabel="generation round (8 prompts x 5 answers; 2 updates each)", ylabel="training reward (judge score)",
           title="Raw training reward per round", ylim=(0.6, 1.0))
    ax.legend(loc="lower right")
    ax.text(0.01, 0.02, "dots: mean over seeds per round; line: 5-round moving average; band: min-max over seeds",
            transform=ax.transAxes, fontsize=7, color="#555")
    fig.tight_layout(); fig.savefig(out / "1-reward-raw.png"); plt.close(fig)


def fig_adj(rc, out):
    runs = [r for r in ("GRPO-264", "run 2a") if "adj" in rc[r]["curve"]]
    fig, axes = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 3.4), squeeze=False)
    for ax, run in zip(axes[0], runs):
        c = rc[run]["curve"]
        band(ax, c["round"], c["adj"], C[run], "all groups")
        if "adj_live" in c:
            band(ax, c["round"], c["adj_live"], "#333333", "groups with signal only", dots=False)
        ax.axhline(0, color="#777", lw=0.8)
        ax.set(xlabel="generation round", ylabel="reward minus base score on the same prompt",
               title=f"{NAME[run]}: reward relative to base ({len(c['seeds'])} seeds)")
        ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out / "2-reward-relative-to-base.png"); plt.close(fig)
    return [r for r in ("GRPO-264", "run 2a") if r not in runs]


def fig_dead_length(rc, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.8, 3.2))
    for run in ("GRPO-264", "run 2a"):
        c = rc[run]["curve"]
        band(a1, c["round"], c["dead_share"], C[run], NAME[run], dots=False)
        band(a2, c["round"], c["length"], C[run], NAME[run], dots=False)
    a1.set(xlabel="generation round", ylabel="share of groups", title="Groups with no signal (spread < 0.05)", ylim=(0, 1))
    a2.set(xlabel="generation round", ylabel="tokens", title="Mean answer length in training")
    a1.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(out / "3-dead-groups-and-length.png"); plt.close(fig)


def fig_scatter(rc, out):
    pts = [p for p in rc["run 2a"]["groups"] if p["base_level"] is not None]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    live = [p for p in pts if not p["dead"]]
    dead = [p for p in pts if p["dead"]]
    ax.scatter([p["base_level"] for p in live], [p["spread"] for p in live], s=7, alpha=0.45, color=C["run 2a"],
               label=f"groups with signal ({len(live)})", linewidths=0)
    ax.scatter([p["base_level"] for p in dead], [p["spread"] for p in dead], s=7, alpha=0.45, color="#555",
               label=f"no signal, spread < 0.05 ({len(dead)})", linewidths=0)
    ax.axhline(0.05, color="#777", lw=0.8, ls="--")
    ax.set(xlabel="base Mimir's mean score on the prompt", ylabel="spread of the 5 answers (max - min)",
           title="GRPO-DA112, every group of 3 seeds: easy prompts give no signal")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out / "4-scatter-base-level-vs-spread.png"); plt.close(fig)


def fig_heldout(rc, out):
    h = rc["heldout"]["GRPO-264"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2))
    for ax, (s, label) in zip(axes, SETS.items()):
        ck = [int(c) for c in h[s]]
        for seed in (42, 43, 44):
            xs = [c for c in ck if str(seed) in h[s][str(c)]["per_seed"]]
            ax.plot(xs, [h[s][str(c)]["per_seed"][str(seed)] for c in xs], "o-", ms=3, lw=0.8, color=C["GRPO-264"],
                    alpha=0.35)
        xs = [c for c in ck if h[s][str(c)]["mean"] is not None]
        ax.plot(xs, [h[s][str(c)]["mean"] for c in xs], "o-", ms=5, lw=2, color=C["GRPO-264"],
                label="retrained run, mean over seeds")
        orig = rc["heldout"].get("GRPO-264 original", {}).get(s, {}).get("40")
        if orig and orig["mean"] is not None:
            ax.plot([40], [orig["mean"]], "D", ms=7, mfc="white", mec=C["GRPO-264"], mew=1.5,
                    label=f"original run, checkpoint 40 ({len(orig['per_seed'])} seeds)")
        ax.set(xlabel="training step (0 = base)", ylabel="held-out judge score", title=label, xticks=ck)
    miss = [c for c in [int(c) for c in h["scen"]] if h["scen"][str(c)]["missing"]]
    axes[0].legend(loc="upper left")
    fig.suptitle("GRPO-DFM264: held-out judge score per checkpoint (thin lines: seeds 42-44 of the retrained run)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if miss:
        fig.text(0.01, 0.01, "not there yet: " + ", ".join(f"step {c} ({len(h['scen'][str(c)]['missing'])} of 3 seeds)"
                                                             for c in miss), fontsize=7, color="#555")
    fig.savefig(out / "5-heldout-per-checkpoint.png"); plt.close(fig)


def fig_weights(out):
    w = paths.DATA / "sft" / "weight-delta"
    models = {"SFT-264": [f"sft264-s{s}" for s in (42, 43, 44)], "DPO-264": [f"dpo264-s{s}" for s in (42, 43, 44)],
              "GRPO-264": [f"grpo264-s{s}" for s in (42, 43, 44)]}
    got = {}
    for m, files in models.items():
        vals = [json.loads((w / f"{f}.json").read_text())["pairs"][0]["groups"] for f in files if (w / f"{f}.json").exists()]
        if vals:
            got[m] = {g: sum(v[g]["relative_change"] for v in vals) / len(vals) for g in ("H", "L", "embed/head")}
            got[m]["n"] = len(vals)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    groups, width = ("H", "L", "embed/head"), 0.8 / max(len(got), 1)
    for i, (m, v) in enumerate(got.items()):
        ax.bar([j + i * width for j in range(3)], [v[g] * 1e3 for g in groups], width, color=C[m], label=f"{NAME[m]} ({v['n']} seeds)")
    ax.set_xticks([j + width * (len(got) - 1) / 2 for j in range(3)], ["H module", "L module", "embeddings / head"])
    ax.set(ylabel="relative change ||delta|| / ||theta|| (x 1e-3)", title="Weight change against base, per module")
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(out / "6-weight-change-per-module.png"); plt.close(fig)
    return [m for m in models if m not in got]


def fig_gain(readout, out):
    d = json.loads(readout.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (s, label) in zip(axes, SETS.items()):
        rows = [(m, d["seeds5"][s]["vs base"][m]) for m in ("SFT-264", "DPO-264", "GRPO-264")]
        rows.append(("length-only", d["length_only_seeds"][s]["vs_base"]))
        for i, (m, r) in enumerate(rows):
            for j, (k, alpha) in enumerate((("raw", 1.0), ("equal_length", 0.45))):
                v = r[k]
                x = i + (j - 0.5) * 0.36
                ax.bar(x, v["mean"], 0.34, color=C[m], alpha=alpha)
                ax.errorbar(x, v["mean"], yerr=[[v["mean"] - v["ci95"][0]], [v["ci95"][1] - v["mean"]]], fmt="none",
                            ecolor="#333", lw=0.8, capsize=2)
        ax.axhline(0, color="#777", lw=0.8)
        ax.set_xticks(range(len(rows)), [f"{NAME[m]}\n({r['raw']['n']} seeds)" for m, r in rows], fontsize=7.5)
        ax.set(title=label)
    axes[0].set_ylabel("gain over base (judge score)")
    fig.suptitle("Gain over base: raw (solid) and at equal answer length (light), 95 % t-interval over seeds", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "7-gain-raw-vs-equal-length.png"); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", type=Path, default=paths.DATA / "grpo" / "reward-curve.json")
    ap.add_argument("--readout", type=Path, default=paths.DATA / "ablations" / "readout-20261116.json")
    ap.add_argument("--out", type=Path, default=paths.PLOTS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rc = json.loads(args.curves.read_text())
    fig_raw(rc, args.out)
    waiting = fig_adj(rc, args.out)
    fig_dead_length(rc, args.out)
    fig_scatter(rc, args.out)
    fig_heldout(rc, args.out)
    waiting += [f"weights {m}" for m in fig_weights(args.out)]
    fig_gain(args.readout, args.out)
    print(f"wrote {sorted(p.name for p in args.out.glob('*.png'))} to {args.out}")
    print("not there yet: " + (", ".join(waiting) or "nothing"))


if __name__ == "__main__":
    main()
