"""Plot the leave-one-storm-out ranges and storm-normalized P of the rolling evaluation.

From the project root, after `python -m storm_join.rolling_robustness`, run:
  uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 \
      python -m storm_join.plot_rolling_robustness
"""

import json

from .plot_results import BACKGROUND, GRID, INK, MUTED, PLOTS, RESULTS, heading, plt, style_axis
from .plot_results import MaxNLocator, np
from .plot_rolling import GROUPS, LABELS


REPORT = RESULTS / "rolling_robustness.json"
OUTPUT = PLOTS / "14_rolling_robustness.png"
RANGE = "#8fa3bf"
SCALE = "#087c73"


def robustness_chart(report):
    """Primary setting: pooled P with its leave-one-out range, and P normalized by each storm's scale."""
    primary = report["settings"]["primary"]
    loo = primary["leave_one_out"]["policies"]
    scaled = primary["normalized"]["by_storm_scale"]["policies"]
    record = primary["normalized"]["against_covariate_free"]["all"]
    entries = []
    for group, names in GROUPS:
        present = [name for name in names if name in loo]
        if present:
            entries += [("group", group)] + [("policy", name) for name in present]
    height = 2.5 + 0.40 * len(entries)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, height), sharey=True,
                                      gridspec_kw={"width_ratios": (1.15, 1)})
    fig.subplots_adjust(left=0.205, right=0.86, top=1 - 1.6 / height, bottom=0.62 / height, wspace=0.08)
    heading(fig, "How much rests on a few storms",
            f"Rolling-origin test · {primary['test_storms']} storms · fleet 25% of the decision-time forecast · "
            f"{primary['storms_for_half_the_gap']} storms hold half the gap")
    positions = np.arange(len(entries))
    for ax in (left, right):
        ax.set_facecolor(BACKGROUND)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.grid(axis="x", color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        style_axis(ax)
    for position, (kind, name) in zip(positions, entries):
        if kind == "group":
            if position:
                for ax in (left, right):
                    ax.axhline(position - 0.5, color=GRID, linewidth=1)
            continue
        values = loo[name]
        left.plot([values["min"], values["max"]], [position, position], color=RANGE, linewidth=6,
                  solid_capstyle="round")
        left.plot(values["full"], position, "o", markersize=8, color=INK, markeredgecolor=BACKGROUND,
                  markeredgewidth=2)
        interval = scaled[name]["interval"]
        if interval:
            right.plot(interval, [position, position], color=MUTED, linewidth=2, solid_capstyle="round")
        right.plot(scaled[name]["value"], position, "o", markersize=8, color=SCALE, markeredgecolor=BACKGROUND,
                   markeredgewidth=2)
        wins = record[name]
        right.annotate(f"{wins['wins']}–{wins['ties']}–{wins['losses']}", (1.02, position),
                       xycoords=("axes fraction", "data"), va="center", fontsize=9, color=MUTED)
    left.set_yticks(positions, [name if kind == "group" else LABELS.get(name, name) for kind, name in entries])
    for tick, (kind, _) in zip(left.get_yticklabels(), entries):
        tick.set_fontweight("bold" if kind == "group" else "normal")
        tick.set_color(INK if kind == "group" else MUTED)
    left.set_ylim(len(entries) - 0.5, -0.5)
    left.tick_params(axis="y", length=0, pad=10)
    left.set_title("Pooled P and its range with any one storm left out", loc="left", fontsize=11, color=INK)
    right.set_title("P with each storm scaled by its fleet or demand", loc="left", fontsize=11, color=INK)
    right.annotate("W–T–L vs\ncovariate-free", (1.02, -0.95), xycoords=("axes fraction", "data"), va="center",
                   fontsize=8.5, color=MUTED)
    left.set_xlabel("Coefficient P", color=MUTED, fontsize=10)
    right.set_xlabel("Coefficient P, storm-normalized, with 95% interval", color=MUTED, fontsize=10)
    fig.text(0.055, 0.22 / height, "Bars: smallest to largest P with one storm dropped from scoring. Dots: P on all "
             "storms. Right: each storm's losses divided by the larger of its fleet and its realized demand.",
             fontsize=9, color=MUTED)
    return fig


def main():
    report = json.loads(REPORT.read_text())
    figure = robustness_chart(report)
    PLOTS.mkdir(exist_ok=True)
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
