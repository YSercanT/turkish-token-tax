"""Draw the figures in results/figures/ from results/results.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = RESULTS / "figures"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GROUP_COLORS = {
    "Turkish-only": BLUE,
    "Turkish-aware": ORANGE,
    "Multilingual LLMs": AQUA,
    "English- or Chinese-focused": YELLOW,
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
})


def titles(fig, title, subtitle):
    fig.text(0.02, 0.975, title, fontsize=14, fontweight="bold", va="top")
    fig.text(0.02, 0.915, subtitle, fontsize=10, color=MUTED, va="top")


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=200, facecolor="white")
    plt.close(fig)


def token_ratio(results):
    # Phi-4 uses GPT-4's tokenizer (identical totals), so the two share one bar.
    rows = [dict(r) for r in results["tokenizers"] if r["tokenizer"] != "Phi-4"]
    for r in rows:
        if r["tokenizer"] == "GPT-4":
            r["tokenizer"] = "GPT-4, Phi-4"

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.subplots_adjust(left=0.15, right=0.96, top=0.8, bottom=0.1)
    y = range(len(rows))
    ax.barh(y, [r["token_ratio"] for r in rows], height=0.62,
            color=[GROUP_COLORS[r["group"]] for r in rows])
    for i, r in enumerate(rows):
        ax.text(r["token_ratio"] + 0.025, i, f"{r['token_ratio']:.2f}×", va="center", color=INK,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
    ax.axvline(1, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=3)
    ax.text(1.02, -0.75, "1.00× = same as English", color=MUTED, fontsize=9, va="center")
    ax.set_yticks(list(y), [r["tokenizer"] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.4, -1.1)
    ax.set_xlim(0, 2.45)
    ax.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5×", "1×", "1.5×", "2×"])
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Turkish tokens / English tokens")
    fig.legend(handles=[Patch(color=c, label=g) for g, c in GROUP_COLORS.items()], ncols=4,
               loc="upper left", bbox_to_anchor=(0.012, 0.885), frameon=False,
               handlelength=1, handleheight=1, columnspacing=1.6, fontsize=9)
    titles(fig, "The same text takes up to 2.2× as many tokens in Turkish",
           f"Token ratio on {results['sentence_pairs']:,} parallel sentences (FLORES-200)")
    save(fig, "token_ratio")


def vocabulary(results):
    rows = results["tokenizers"]
    rho = results["spearman_vs_tr_tokens"]
    panels = [
        ("vocab_size", "Total vocabulary size", "Vocabulary size: no clear relation"),
        ("distinct_tokens_tr", "Different tokens used on the Turkish text",
         "Different Turkish tokens: almost perfect order"),
    ]
    labels = {
        "vocab_size": {"TURNA": (9, -8), "Mistral 7B": (9, -3), "GPT-4o": (-4, 9), "Gemma 3": (14, 8)},
        "distinct_tokens_tr": {"TURNA": (4, -17), "Mistral 7B": (9, -3), "GPT-4o": (-4, -17),
                               "Gemma 3": (14, 8)},
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.12, wspace=0.08)
    for ax, (key, xlabel, heading) in zip(axes, panels):
        ax.scatter([r[key] for r in rows], [r["tr_tokens"] for r in rows], s=75, color=BLUE,
                   edgecolor="white", linewidth=1.5, zorder=3, clip_on=False)
        for r in rows:
            if r["tokenizer"] in labels[key]:
                dx, dy = labels[key][r["tokenizer"]]
                ax.annotate(r["tokenizer"].replace("TURNA", "TURNA, BERTurk"), (r[key], r["tr_tokens"]), (dx, dy),
                            textcoords="offset points", fontsize=9,
                            ha="left" if dx == 9 else "center")
        ax.set_title(f"{heading} (ρ = {rho[key]:+.2f})".replace("-", "−"), loc="left", fontsize=10.5)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, 1.15 * max(r[key] for r in rows))
        ax.set_ylim(0, 72_000)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}K" if v else "0")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:g}K" if v else "0")
        ax.grid(True)
    axes[0].set_ylabel("Tokens needed for the Turkish text")
    titles(fig, "Turkish cost tracks the number of Turkish tokens, not vocabulary size",
           "Each dot is a tokenizer. GPT-4 and Phi-4 overlap. ρ is the Spearman rank correlation.")
    save(fig, "vocabulary")


def word_length(results):
    data = results["split_rate_by_word_length"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.72, bottom=0.12, wspace=0.08)
    width = 0.36
    for ax, (label, pair) in zip(axes, data["pairs"].items()):
        for offset, lang, color in [(-width / 2 - 0.01, "tr", BLUE), (width / 2 + 0.01, "en", ORANGE)]:
            xs = [i + offset for i in range(len(data["bins"]))]
            ax.bar(xs, pair[lang], width=width, color=color)
            for x, v in zip(xs, pair[lang]):
                ax.text(x, v + 0.006, f"{v:.0%}", ha="center", fontsize=9)
        ax.set_title(label, loc="left", fontsize=10.5)
        ax.set_xticks(range(len(data["bins"])), data["bins"])
        ax.set_xlabel("Word length (letters)")
        ax.set_ylim(0, 0.4)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(axis="y")
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Words split into 3+ tokens")
    fig.legend(handles=[Patch(color=BLUE, label="Turkish words, Turkish tokenizer"),
                        Patch(color=ORANGE, label="English words, English tokenizer")], ncols=2,
               loc="upper left", bbox_to_anchor=(0.012, 0.875), frameon=False,
               handlelength=1, handleheight=1, fontsize=9)
    titles(fig, "At the same length, Turkish and English words are split about equally often",
           "Each language uses a tokenizer trained for it, matched on algorithm and vocabulary size")
    save(fig, "word_length")


def main():
    results = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(exist_ok=True)
    token_ratio(results)
    vocabulary(results)
    word_length(results)
    print(f"Wrote 3 figures to {FIGURES}")


if __name__ == "__main__":
    main()
