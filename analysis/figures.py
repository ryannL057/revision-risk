"""The README figure and redrawn versions of Figures 1 to 3 in the paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.text import Text

from .cohorts import CHOICES, COHORTS, EXAMPLE, OURO_NEW, QUESTION
from .results import EXPONENTS, FRACTIONS, main_comparison

INK, MUTED, RULE = "#191919", "#666666", "#e2e2e2"
BLUE, ORANGE, PURPLE, GREEN, PINK = "#257de0", "#f47230", "#6a4ce2", "#008a17", "#ee7fac"
COHORT_COLORS = {"huginn": PURPLE, "ouro": GREEN, "ouro-new-questions": PINK}
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#f2f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
AGREE = LinearSegmentedColormap.from_list("agree", ["#eef0f2", "#fbd9c5"])
STYLE = {
    "font.family": "STIXGeneral",  # a Times typeface that comes with Matplotlib
    "font.size": 11, "axes.titlesize": 11.5, "axes.titlelocation": "left",
    "figure.titlesize": 13, "figure.titleweight": "bold",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": RULE, "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.framealpha": 1, "legend.edgecolor": "white", "legend.fancybox": False,
    "savefig.dpi": 200, "pdf.fonttype": 42,
    "figure.constrained_layout.h_pad": 0.08, "figure.constrained_layout.w_pad": 0.08,
}


def draw(found: dict, folder: Path) -> None:
    """Write every figure as PNG and PDF, given the results of each cohort."""
    figures = {"overview": overview, "figure-1": figure_1, "figure-2": figure_2,
               "figure-3": figure_3}
    with plt.rc_context(STYLE):
        for name, figure in figures.items():
            fig = figure(found)
            for text in fig.findobj(Text):
                if "\n" in text.get_text():
                    text.set_linespacing(1.15)  # Matplotlib 3.11 spaces this font too widely
            fig.savefig(folder / f"{name}.png")
            fig.savefig(folder / f"{name}.pdf")
            plt.close(fig)


def overview(found: dict):
    """One question at every pass of Ouro, next to the risks over all 600 new questions."""
    fig = plt.figure(figsize=(9, 3.9), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=(1.25, 1), wspace=0.03)

    left.suptitle(QUESTION, x=0.01, ha="left")
    colors = {"boredom": INK, "inspiration": PURPLE}
    leads = {"token": "boredom is far ahead", "byte": "inspiration is barely ahead"}
    axes = left.subplots(1, 2)
    for ax, (rule, lead) in zip(axes, leads.items()):
        ax.axvspan(1.8, 2.2, color=RULE, lw=0)
        for choice, line in zip(CHOICES, OURO_NEW.rules[rule][EXAMPLE].T):
            ax.plot(range(1, 5), line, "o-", color=colors.get(choice, "#c4c4c4"), lw=2, ms=6,
                    mec="white", mew=1.2, zorder=3 if choice in colors else 2)
            if choice in colors:
                ax.text(4.2, line[-1], choice, va="center")
        for number, name in ((2, "early"), (4, "last")):
            ax.annotate(name, (number, 0), (0, -25), xycoords=ax.get_xaxis_transform(),
                        textcoords="offset points", ha="center", color=MUTED)
        ax.set(title=f"{rule.capitalize()} score:\n{lead}", xlim=(0.7, 6.3), xticks=range(1, 5))
        ax.set_xlabel("Pass", labelpad=14)
    axes[0].set_ylabel("Log-likelihood / length")

    right.suptitle("Ouro's early answers that change later\n(half of 600 questions answered early)",
                   x=0.01, ha="left")
    crossing(right.subplots(), main_comparison(OURO_NEW), values=True)
    return fig


def figure_1(found: dict):
    """Agreement of the revision labels, and risks for the byte/token crossing."""
    fig = plt.figure(figsize=(9, 5.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.15, 1), hspace=0.04)
    top.suptitle("a  Questions whose answer is revised", x=0.01, ha="left")
    for ax, (key, cohort) in zip(top.subplots(1, 3, sharey=True), COHORTS.items()):
        labels = found[key]["figure 1"]
        counts = [[labels["neither"], labels["sum only"]], [labels["byte only"], labels["both"]]]
        ax.imshow([[0, 1], [1, 0]], cmap=AGREE, aspect=0.6)
        for (row, column), count in np.ndenumerate(counts):
            ax.text(column, row, count, ha="center", va="center", size=12)
        ax.set(title=cohort.name, xticks=(0, 1), yticks=(0, 1),
               xticklabels=("no", "yes"), yticklabels=("no", "yes"),
               xlabel=f"Revised under the sum\nκ = {labels['kappa']:.3f}")
        ax.spines[:].set_visible(False)
    top.axes[0].set_ylabel("Revised under the byte score")
    bottom.suptitle("b  Revision risk when half of the questions are answered early", x=0.01,
                    ha="left")
    for ax, (key, cohort) in zip(bottom.subplots(1, 3), COHORTS.items()):
        risks = {pair: risk for pair, risk in main_comparison(cohort).items()
                 if "chance" not in pair}
        crossing(ax, risks, names=key == "huginn")
        ax.set_title(cohort.name)
    return fig


def figure_2(found: dict):
    """Risk by the length exponent of the answers and the length exponent of the margins."""
    fig = plt.figure(figsize=(9, 7.3), layout="constrained")
    for sub, unit, letter in zip(fig.subfigures(2, 1, hspace=0.04), ("token", "byte"), "ab"):
        sub.suptitle(f"{letter}  From sum (0) to {unit} score (1)", x=0.01, ha="left")
        axes = sub.subplots(1, 3, sharey=True)
        for ax, (key, cohort) in zip(axes, COHORTS.items()):
            risk = np.array(found[key]["figure 2"][unit]["risk"])
            image = ax.imshow(risk, origin="lower", extent=(-0.05, 1.05, -0.05, 1.05),
                              cmap=BLUES, vmin=0, vmax=35, aspect="auto")
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1.2, ls=(0, (5, 3.5)))
            # A dot marks the lowest risk in each row, at the smallest exponent if several tie.
            lowest = np.argmax(risk <= risk.min(axis=1, keepdims=True) + 1e-9, axis=1)
            ax.plot(EXPONENTS[lowest], EXPONENTS, "o", color=INK, ms=5, mec="white", mew=1)
            ax.set(title=cohort.name, xlabel="Selection exponent", xticks=(0, 0.5, 1),
                   yticks=(0, 0.5, 1))
            ax.spines[:].set_visible(False)
        axes[0].set_ylabel("Answer exponent")
        bar = sub.colorbar(image, ax=axes, pad=0.015, aspect=28)
        bar.set_label("Revision risk (%)")
        bar.outline.set_visible(False)
    return fig


def figure_3(found: dict):
    """Risk against the fraction of questions released."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    sweep = found["ouro-new-questions"]["rescaling"]["sweep"]
    for key, label, color, dash in (
            ("base", "token score (base)", ORANGE, "-"),
            ("Q", "rescaled per question (Q)", ORANGE, "--"),
            ("C", "rescaled per choice (C)", BLUE, "--"),
            ("QC", "byte score (QC)", BLUE, "-")):
        left.plot(FRACTIONS, sweep[key], dash, color=color, lw=2, label=label)
    left.set(title="a  Four ways to pick the questions (Ouro, new questions)",
             ylabel="Revision risk (%)", ylim=(0, 32))
    left.legend(loc="lower right")
    for key, cohort in COHORTS.items():
        right.plot(FRACTIONS, found[key]["figure 3"]["margin leg"], color=COHORT_COLORS[key],
                   lw=2, label=cohort.name)
    right.set(title="b  Extra risk when the token score picks the questions",
              ylabel="Percentage points", ylim=(0, 22), yticks=range(0, 21, 5))
    right.legend(loc="upper right")
    for ax in (left, right):
        ax.set(xlabel="Fraction of questions answered early", xlim=(0, 1))
        ax.grid(axis="y")
    return fig


def crossing(ax, risks: dict, names: bool = True, values: bool = False) -> None:
    """Risks with 95% intervals, one row for each pair of scores.

    Blue rows use one score for both roles, orange rows two different scores.
    """
    def label(x, y, text, up=0, color=INK):
        """Text x points to the left of the axis and some points above y."""
        ax.annotate(text, (0, y), (-x, up), xycoords=ax.get_yaxis_transform(),
                    textcoords="offset points", ha="center", va="center", color=color)

    if names:
        for up, left, right in ((25, "answers", "questions"), (12, "from", "picked by")):
            label(100, -0.6, left, up, MUTED)
            label(34, -0.6, right, up, MUTED)
    for i, ((answers, questions), (risk, low, high)) in enumerate(risks.items()):
        y = i + 0.4 * (i // 2)  # a gap after every second row
        color = MUTED if questions == "chance" else BLUE if answers == questions else ORANGE
        ax.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(risk, y, "o", color=color, ms=8, mec="white", mew=1.4)
        if names:
            label(100, y, answers)
            label(34, y, questions)
        if values:
            ax.text(35.5, y, f"{risk:.2f}", va="center")
    ax.set(xlabel="Revision risk (%), 95% intervals", xlim=(0, 35), ylim=(y + 0.6, -0.6),
           xticks=range(0, 31, 10), yticks=[])
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
