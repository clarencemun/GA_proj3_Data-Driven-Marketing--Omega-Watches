"""Static report figures (matplotlib)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .clean import ROOT, WINDOW_START

FIG_DIR = ROOT / "reports" / "figures"

COLORS = {"omega": "#257de0", "cartier": "#f47230"}
NAMES = {"omega": "Omega", "cartier": "Cartier"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)


def _legend(fig) -> None:
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=COLORS[b], label=NAMES[b]) for b in COLORS]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0), handletextpad=0.2)


def _dumbbell(ax, labels, omega, cartier, xlabel: str) -> None:
    """Two dots per row (one per brand) joined by a thin neutral line."""
    y = range(len(labels))
    ax.hlines(y, [min(a, b) for a, b in zip(omega, cartier)], [max(a, b) for a, b in zip(omega, cartier)],
              color=AXIS, lw=2, zorder=2)
    for brand, vals in (("cartier", cartier), ("omega", omega)):
        ax.scatter(vals, y, s=70, color=COLORS[brand], edgecolor="white", linewidth=2, zorder=3)
    ax.set_yticks(list(y), labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.margins(y=0.04)


def posts_by_year(by_year: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(WINDOW_START - 0.5, by_year["year"].max() + 0.5, color="#f3f3f3", zorder=0)
    ax.text(WINDOW_START - 0.7, by_year[["omega", "cartier"]].max().max() * 0.6, "comparison window\n(shaded)",
            color=INK2, fontsize=9, va="center", ha="right")
    for brand in ("omega", "cartier"):
        ax.plot(by_year["year"], by_year[brand], color=COLORS[brand], lw=2, marker="o", ms=4)
    # direct labels where the two lines are far apart
    peak = by_year.loc[by_year["omega"].idxmax()]
    ax.annotate("Omega", (peak["year"], peak["omega"]), xytext=(-8, 0), textcoords="offset points",
                ha="right", va="center")
    mid = by_year[by_year["year"] == 2016].iloc[0]
    ax.annotate("Cartier", (mid["year"], mid["cartier"]), xytext=(0, 8), textcoords="offset points",
                ha="center", va="bottom")
    ax.set_title("The Omega scrape is concentrated in 2022-23; Cartier's is spread out")
    ax.set_ylabel("clean posts per year")
    ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.grid(axis="x", visible=False)
    ax.set_xticks(range(int(by_year["year"].min()), int(by_year["year"].max()) + 1, 2))
    ax.set_ylim(bottom=0)
    _save(fig, "posts_by_year")


def classifier_ablation(ab: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = list(range(len(ab)))[::-1]
    ax.hlines(y, 0.5, ab["balanced_accuracy"], color=AXIS, lw=2, zorder=2)
    ax.scatter(ab["balanced_accuracy"], y, s=80, color=INK2, edgecolor="white", linewidth=2, zorder=3)
    for yi, v in zip(y, ab["balanced_accuracy"]):
        ax.text(v + 0.008, yi, f"{v:.0%}", va="center")
    ax.axvline(0.5, color=INK2, lw=1.5, ls=(0, (6, 4)))
    ax.text(0.503, len(ab) - 0.45, "coin flip 50%", color=INK2, fontsize=9, va="bottom")
    ax.set_yticks(y, ab["step"])
    ax.set_xlim(0.48, 0.92)
    ax.set_ylim(-0.6, len(ab) - 0.1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("balanced accuracy, 5-fold cross-validation")
    ax.set_title("Telling the two forums apart gets harder as shortcuts are removed")
    ax.grid(axis="y", visible=False)
    _save(fig, "classifier_ablation")


def distinctive_terms(terms: pd.DataFrame, n: int = 14) -> None:
    uni = terms[~terms["term"].str.contains(" ")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, part, title in (
        (axes[0], uni.head(n).iloc[::-1], "Words Omega owners use more"),
        (axes[1], uni.tail(n), "Words Cartier owners use more"),
    ):
        _dumbbell(ax, part["term"], part["omega_pct"], part["cartier_pct"], "% of the brand's posts using the word")
        ax.set_title(title, fontsize=11)
    _legend(fig)
    fig.suptitle("Most distinctive vocabulary, brand and model names removed", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, "distinctive_terms")


def model_share(models: pd.DataFrame, n: int = 6) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, brand in zip(axes, ("omega", "cartier")):
        part = models[models["brand"] == brand].head(n).iloc[::-1]
        bars = ax.barh(part["model"], part["pct_posts"], height=0.55, color=COLORS[brand])
        ax.bar_label(bars, fmt="%.0f%%", padding=4)
        ax.set_title(f"{NAMES[brand]} forum", fontsize=11)
        ax.set_xlabel("% of posts mentioning the model")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Two models carry most of the conversation for each brand", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "model_share")


def topic_prevalence(prev: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [t.replace(", ", " · ", 3).split(",")[0] for t in prev["top_terms"]]
    _dumbbell(ax, labels, prev["omega"], prev["cartier"], "% of the brand's posts where this is the main theme")
    ax.set_title("What each community talks about (themes found by NMF)")
    _legend(fig)
    _save(fig, "topic_prevalence")


def aspect_sentiment(aspects: pd.DataFrame) -> None:
    wide = aspects.pivot(index="aspect", columns="brand")
    order = wide[("mention_pct", "omega")].sort_values().index
    wide = wide.loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

    _dumbbell(axes[0], list(order), wide[("mention_pct", "omega")], wide[("mention_pct", "cartier")],
              "% of the brand's posts mentioning the aspect")
    axes[0].set_title("How often it comes up", fontsize=11)

    ax = axes[1]
    for offset, brand in ((0.13, "omega"), (-0.13, "cartier")):
        mean = wide[("mean_score", brand)]
        y = [i + offset for i in range(len(order))]
        ax.hlines(y, wide[("ci_low", brand)], wide[("ci_high", brand)], color=COLORS[brand], lw=2, zorder=2)
        ax.scatter(mean, y, s=70, color=COLORS[brand], edgecolor="white", linewidth=2, zorder=3)
    ax.set_xlabel("mean sentence sentiment (VADER, -1 to +1), 95% interval")
    ax.set_title("How people feel when it does", fontsize=11)
    ax.grid(axis="y", visible=False)
    _legend(fig)
    fig.suptitle("Product aspects: share of conversation and sentiment", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, "aspect_sentiment")


def make_all(by_year, ablation, terms, models, prevalence, aspects) -> None:
    posts_by_year(by_year)
    classifier_ablation(ablation)
    distinctive_terms(terms)
    model_share(models)
    topic_prevalence(prevalence)
    aspect_sentiment(aspects)
