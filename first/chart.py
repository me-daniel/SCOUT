"""Draw the README chart from the scores that first.evaluate logged in data/.

python -m first.chart
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("docs/top5.png")
SYSTEMS = {
    "BM25, translated query": "Keyword search\n(BM25, translated question)",
    "intfloat/multilingual-e5-base": "multilingual-e5-base",
    "BAAI/bge-m3": "SCOUT (bge-m3)",
}
LANGS = {"de": ("German passages", "#257de0"), "fr": ("French passages", "#f47230")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def top5(lang: str) -> list[float]:
    """Share of the test questions with a right passage in the top 5, in percent, per system."""
    rows = json.loads(Path(f"data/eval_{lang}.json").read_text(encoding="utf-8"))
    ranks = {r["system"]: r["ranks"] for r in rows if r["set"] == "questions"}
    return [100 * sum(x <= 5 for x in ranks[s]) / len(ranks[s]) for s in SYSTEMS]


def main() -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    # a white background of its own keeps it readable in GitHub's dark mode
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="white", layout="constrained")
    fig.get_layout_engine().set(w_pad=0.2, h_pad=0.2)
    for i, (lang, (label, color)) in enumerate(LANGS.items()):
        x = [n + (i - 0.5) * 0.3 for n in range(len(SYSTEMS))]
        bars = ax.bar(x, top5(lang), width=0.28, color=color, label=label, zorder=2)
        ax.bar_label(bars, fmt="%.0f%%", padding=3, color=INK)
    ax.set_xticks(range(len(SYSTEMS)), SYSTEMS.values())
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(25))
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.spines[:].set_visible(False)
    ax.set_title("Right paragraph in the top 5", loc="left", fontsize=14, weight="bold", pad=32)
    ax.text(0, 1.06, "Share of 68 English test questions", transform=ax.transAxes, color=MUTED)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncols=2, frameon=False)
    fig.savefig(OUT, dpi=200)


if __name__ == "__main__":
    main()
