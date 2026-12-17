"""Appendix figure: GRPO-DFM264's charter score on DA per DFM charter article, base and after training (dumbbell).

Reads data/per-question/readout-runs12.json (experiments/grpo/compare_runs12.py per-question; decisions-log
2026-12-02), unit "article", set "scen" (DA), judge pplx-decider, 3 seeds. Writes paper/figures/articles.pdf.
After training = base + mean raw gain. Right of each row: raw / equal-length gain, * where the t interval over
seeds excludes 0. Articles asked on fewer than per_question.MIN_PROMPTS prompts are not compared and are printed.

    /Users/bastiangraver/venvs/thesis/bin/python -I experiments/paper-numbers/plot_articles.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lib import paths  # noqa: E402

READOUT = paths.DATA / "per-question" / "readout-runs12.json"
QUESTIONS = paths.ROOT / "experiments" / "meta-prompt" / "questions" / "dfm-charter-a1.json"
OUT = paths.ROOT.parent / "paper" / "figures" / "articles.pdf"
MODEL = "GRPO-DFM264"
INK, BASE, LINE, GRID = "#2b4a6f", "#9a9a9a", "#b9c6d6", "#d9d9d9"


def gain(m: dict) -> str:
    sig = "*" if m["ci95"][0] > 0 or m["ci95"][1] < 0 else ""
    return f"{m['mean']:+.3f}{sig}".replace("-", "−")


def sentence_case(title: str) -> str:
    """The charter's title case as the paper's sentence case; all-caps words (AI) stay."""
    first, *rest = title.split()
    return " ".join([first] + [w if w.isupper() else w.lower() for w in rest])


def rows() -> tuple[list, list]:
    arts = json.loads(READOUT.read_text())["units"]["scen"]["article"]
    titles = {k: v["title"] for k, v in json.loads(QUESTIONS.read_text())["sections"].items()}
    shown, skipped = [], []
    for key in sorted(arts, key=lambda k: int(k[1:]) if k[1:].isdigit() else 999):
        g = arts[key][MODEL]
        n = g["per_seed"]["42"]["prompts"]
        if not g["raw"].get("n"):
            skipped.append((key, n))
            continue
        bases = {s["base_mean"] for s in g["per_seed"].values()}
        assert len(bases) == 1, (key, bases)            # one base model, same for every seed
        base = bases.pop()
        label = "General checks" if key == "C" else f"{key[1:]} {sentence_case(titles[key])}"
        shown.append((label, n, base, base + g["raw"]["mean"], gain(g["raw"]), gain(g["equal_length"])))
    return shown, skipped


def plot(shown: list) -> None:
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    fig, ax = plt.subplots(figsize=(6.3, 0.28 * len(shown) + 0.7))
    fig.subplots_adjust(left=0.40, right=0.76, top=0.86, bottom=0.2)
    ys = list(range(len(shown)))[::-1]
    for y, (label, n, base, after, raw, eq) in zip(ys, shown):
        ax.plot([base, after], [y, y], color=LINE, linewidth=2.5, solid_capstyle="round", zorder=1)
        ax.scatter([base], [y], s=22, color=BASE, zorder=2, linewidths=0)
        ax.scatter([after], [y], s=22, color=INK, zorder=3, linewidths=0)
        ax.text(1.02, y, f"{raw} / {eq}", transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.set_yticks(ys, [f"{r[0]} ({r[1]})" for r in shown])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.4, 0.95)
    ax.set_xlabel("Charter score on DA (training judge)")
    ax.grid(axis="x", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.text(1.02, len(shown) - 0.35, "gain: raw / eq. length", transform=ax.get_yaxis_transform(), fontsize=8, color="#555555")
    ax.scatter([], [], s=22, color=BASE, label="base")
    ax.scatter([], [], s=22, color=INK, label="GRPO-DFM264")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handletextpad=0.2,
              columnspacing=1.0)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT)
    print("wrote", OUT)


def main() -> None:
    shown, skipped = rows()
    for r in shown:
        print(f"{r[0]:45s} n={r[1]:2d} base {r[2]:.3f} after {r[3]:.3f} raw {r[4]} eq {r[5]}")
    print("not compared (prompts):", ", ".join(f"{k} ({n})" for k, n in skipped))
    plot(shown)


if __name__ == "__main__":
    main()
