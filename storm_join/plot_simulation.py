"""Plot the simulation study's charts 15-18 (storm_join/simulation_plan.md, Outputs).

Every chart reads only simulation_summary.json, which storm_join/simulation_report.py writes:
- 15_sim_cvar_ceiling.png: the CVaR ceiling Gamma and its mean cost 1 - P*_mean(CV*) by cell and fleet (Q1);
- 16_sim_policies.png: P*_mean and P*_tail by policy and cell at the 25% and 100% fleets;
- 17_sim_gendfl.png: the Gen-DFL arms against likelihood, Ban-Rudin and the scenario plans (Q3), or a placeholder
  while the summary has no fixed-layout runs;
- 18_sim_inference.png: B0's realized-label P and its storm-bootstrap interval against the population P (the
  inference check).
The numbers are simulated under the declared mechanism, so every subtitle says the reading is methodological only.

From the project root, after `python -m storm_join.simulation_report`, run:
  uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 \
      python -m storm_join.plot_simulation
--summary reads another summary and --output-dir writes the four PNGs elsewhere.
"""

import argparse
import json
import textwrap
from pathlib import Path

from .plot_results import BACKGROUND, GRID, HIGHLIGHT, INK, MUTED, PLOTS, RESULTS, plt, style_axis
from .plot_results import Line2D, MaxNLocator, np
from .plot_rolling import GROUPS, LABELS
from .plot_rolling_robustness import RANGE, SCALE


SUMMARY = RESULTS / "simulation" / "simulation_summary.json"
CHARTS = ("15_sim_cvar_ceiling", "16_sim_policies", "17_sim_gendfl", "18_sim_inference")
DELTA, FLAT_SHARE = 0.05, 0.005  # the plan's values, used only when a summary lacks its "rules" block
BAND = "#e4e9f2"  # the delta band
FAINT = "#98a4b6"  # rows that did not run
DASH = (0, (4, 3))
P_MEAN, P_TAIL = "P*ₘₑₐₙ", "P*ₜₐᵢₗ"
TITLE_TOP, SUBTITLE_TOP, SUBTITLE_LINE = 0.33, 0.81, 0.21  # inches from the top edge
NOTE_BOTTOM, NOTE_LINE, NOTE_CHARACTERS_PER_INCH = 0.2, 0.19, 14.0  # 9-point footnotes, 1.5 line spacing
FOCUS = 0.5  # chart 17 shows differences within +-0.5; larger ones sit at the edge with their value
MECHANISM = "Simulated under the declared mechanism · methodological only, not estimates of real quantities"
CELLS = {"B0": "Base case", "F-": "Forecast noise ×0.5", "F+": "Forecast noise ×2", "T0": "Gaussian, no surges",
         "TC": "Surprise surges", "TS": "Storm-wide surges", "R-": "Correlation ρ/4", "R+": "Correlation (1 + ρ)/2",
         "N-": "Half the training storms", "N+": "Twin training storms", "S": "Shifted 2021–2025 seasons",
         "I0": "In-family generator"}
NAMES = {**LABELS, "gen_mle_el": "G0, expected loss", "gen_mle_cvar_90": "G0, CVaR 90%",
         "EL*": "EL*, expected-loss optimum", "CV*": "CV*, CVaR 90% optimum", "quantile_fleet": "Fleet-weighted quantile"}
SHORT = {"quantile": "Quantile regression", "storm_scenarios": "Storm scenarios"}
POLICY_GROUPS = (*GROUPS, ("Generator, maximum likelihood", ("gen_mle_el", "gen_mle_cvar_90")),
                 ("Planned on the true law", ("EL*", "CV*")))
# Q3's comparisons in a fixed-layout cell record (simulation_report.q3): key, the B arm of a Ban-Rudin pair, label,
# and the statistic its verdict reads (G1's is Delta P*_mean, every other Delta P*_tail).
COMPARISONS = (
    ("primary", None, "G2-s vs G0", "tail"),
    ("ban_rudin", "quantile", "G2-s vs Ban–Rudin quantile", "tail"),
    ("ban_rudin", "quantile_fleet", "G2-s vs fleet-consistent quantile", "tail"),
    ("distill", None, "G2-s vs scenario CVaR 90%", "tail"),
    ("primary_vs_start", None, "G2-s vs its 80% start", "tail"),
    ("g0_vs_better_ban_rudin", None, "G0 vs the better Ban–Rudin", "tail"),
    ("g2r", None, "G2-r vs G0", "tail"),
    ("g1", None, "G1 vs G0, mean", "mean"),
    ("perfect_proxy", None, "G2-p vs G0q, best case", "tail"),
)
# Verdict names (simulation_report.Q3_NAMES and the mean-only rule): marker, face and edge. The direction of the
# triangle follows the axis: right where the first (decision-focused) arm gains, left where it harms.
VERDICTS = {
    "adds value": (">", SCALE, SCALE), "trades": (">", BACKGROUND, SCALE),
    "tail gain, mean cost unresolved": (">", BACKGROUND, SCALE), "no value": ("o", INK, INK),
    "harms": ("<", HIGHLIGHT, HIGHLIGHT), "unresolved": ("o", BACKGROUND, INK), "flat": ("D", BACKGROUND, MUTED),
    "undefined": ("o", BACKGROUND, MUTED),
}
VERDICT_KEY = (("adds value", "adds value"), ("trades", "trades, or tail gain with the mean cost unresolved"),
               ("no value", "no value"), ("harms", "harms"), ("unresolved", "unresolved"), ("flat", "flat"))


# ---------------------------------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------------------------------

def rules(summary):
    """The summary's practical-significance threshold delta and its flat share (the plan's 0.05 and 0.5%)."""
    found = summary.get("rules") or {}
    return found.get("delta", DELTA), found.get("flat_share", FLAT_SHARE)


def cell_name(cell):
    """A cell's name as the plan writes it (F− rather than F-)."""
    return cell.replace("-", "−")


def listing(items):
    """'a', 'a and b' or 'a, b and c'."""
    items = [str(item) for item in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def design_line(layout, cells):
    """The subtitle's design clause from {cell: (fleet labels, replications)}: the layout, then each set of cells that
    share their fleets and replications."""
    groups = {}
    for cell, (fleets, replications) in cells.items():
        groups.setdefault((tuple(fleets), replications), []).append(cell)
    shared = len({fleets for fleets, _ in groups}) == 1
    parts = [f"{layout.capitalize()} layout"]
    if shared:
        parts.append(f"fleets {listing(next(iter(groups))[0])} of the forecast")
    for (fleets, replications), names in groups.items():
        if len(names) > 3 and len(names) == len(cells) - 1 and "B0" in cells:
            who = f"the other {len(names)} cells"
        else:
            who = listing(cell_name(name) for name in names)
        count = f"{replications} replication{'s' if replications != 1 else ''}{' each' if len(names) > 1 else ''}"
        parts.append(f"{who}: {count}" if shared else f"{who} at {listing(fleets)}, {count}")
    return " · ".join(parts)


def stack(sizes, gap):
    """Row positions for consecutive groups of ``sizes`` rows with ``gap`` between groups, and each group's center."""
    positions, centers, start = [], [], 0.0
    for size in sizes:
        rows = [start + k for k in range(size)]
        positions += rows
        centers.append((rows[0] + rows[-1]) / 2)
        start = rows[-1] + 1 + gap
    return positions, centers


def entries(names, present):
    """Group headings and rows for the named groups, keeping only the rows in ``present``."""
    out = []
    for group, members in names:
        shown = [name for name in members if name in present]
        if shown:
            out += [("group", group)] + [("row", name) for name in shown]
    return out


def estimate(ax, position, item, hollow=False, size=8, color=INK, line=MUTED, linewidth=2):
    """A point estimate and its widened 95% interval at one row; the dot is hollow for a flat cell."""
    if not item or item.get("value") is None:
        return
    if item.get("interval"):
        ax.plot(item["interval"], [position, position], color=line, linewidth=linewidth, solid_capstyle="round",
                zorder=2)
    ax.plot(item["value"], position, "o", markersize=size, color=color, zorder=3,
            markerfacecolor=BACKGROUND if hollow else color, markeredgecolor=color if hollow else BACKGROUND,
            markeredgewidth=1.6 if hollow else 2)


def extent(items, floor=None, ceiling=None, pad=0.04):
    """x-limits covering every estimate and interval, widened to include ``floor`` and ``ceiling``."""
    values = []
    for item in items:
        if item and item.get("value") is not None:
            values.append(item["value"])
            values += list(item.get("interval") or [])
    values += [v for v in (floor, ceiling) if v is not None]
    low, high = min(values), max(values)
    margin = pad * (high - low or 1)
    return low - margin, high + margin


def group_labels(ax, rows):
    """Bold headings for group rows, muted names for the others (charts 11 and 14)."""
    for tick, (kind, _) in zip(ax.get_yticklabels(), rows):
        tick.set_fontweight("bold" if kind == "group" else "normal")
        tick.set_color(INK if kind == "group" else MUTED)


def title_block(fig, title, subtitle):
    """plot_results.heading's title and subtitle, placed at fixed distances from the top edge (where heading puts them
    on a 6-inch chart), so a tall chart opens no gap between them; returns the inches from the top edge to the bottom
    of the subtitle."""
    height = fig.get_figheight()
    fig.patch.set_facecolor(BACKGROUND)
    fig.text(0.055, 1 - TITLE_TOP / height, title, color=INK, fontsize=23, fontweight="bold", va="top")
    fig.text(0.055, 1 - SUBTITLE_TOP / height, subtitle, color=MUTED, fontsize=11, va="top")
    return SUBTITLE_TOP + SUBTITLE_LINE * (subtitle.count("\n") + 1)


def wrapped(paragraphs, width_inches):
    """The footnote's paragraphs wrapped to the figure's width (9-point text, from 0.055 of the width to the edge)."""
    columns = int(NOTE_CHARACTERS_PER_INCH * width_inches * (1 - 0.055 - 0.02))
    return [line for paragraph in paragraphs for line in textwrap.wrap(paragraph, columns)]


def notes_height(lines, bottom=NOTE_BOTTOM):
    """Inches the wrapped footnote takes from the bottom edge."""
    return bottom + NOTE_LINE * len(lines)


def footnote(fig, height, lines, bottom=NOTE_BOTTOM):
    """Muted notes along the bottom edge, ``bottom`` inches above it (``lines`` already wrapped)."""
    fig.text(0.055, bottom / height, "\n".join(lines), fontsize=9, color=MUTED, va="bottom", linespacing=1.5)


def placeholder(title, subtitle, message, detail):
    """A chart-sized notice where the summary cannot fill a chart yet."""
    fig = plt.figure(figsize=(12.4, 4.6))
    title_block(fig, title, subtitle)
    fig.text(0.5, 0.42, message, ha="center", va="center", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.5, 0.29, detail, ha="center", va="center", fontsize=10.5, color=MUTED, linespacing=1.5)
    fig.patches.append(plt.Rectangle((0.055, 0.12), 0.89, 0.46, transform=fig.transFigure, facecolor="none",
                                     edgecolor=GRID, linewidth=1.2, linestyle=DASH))
    return fig


# ---------------------------------------------------------------------------------------------------------------
# Chart 15: the CVaR ceiling
# ---------------------------------------------------------------------------------------------------------------

def ceiling_chart(summary):
    """Q1's CVaR ceiling Gamma = 1 - P*_tail(EL*) and its mean cost 1 - P*_mean(CV*) by rolling cell and fleet, with
    widened 95% intervals, the delta band, each ceiling's category beside the absolute ceiling, and flat cells hollow."""
    delta, flat_share = rules(summary)
    records = [record for record in summary["q1"]["cells"] if record.get("ceiling")]
    if not records:
        return placeholder("The CVaR ceiling and its mean cost", MECHANISM, "No rolling-layout ceilings yet",
                           "The summary's Q1 block has no cell with every reference.")
    cells = list(dict.fromkeys(record["cell"] for record in records))
    rows = [record for cell in cells for record in records if record["cell"] == cell]
    positions, centers = stack([sum(record["cell"] == cell for record in records) for cell in cells], 0.75)
    notes = wrapped([
        "Γ: the share of the achievable conditional-tail gain that EL*, the expected-loss plan on the true law, leaves "
        "to CVaR planning. Mean cost: the share of the achievable mean gain that CV*, the CVaR 90% plan on the true "
        "law, gives up. Room: Γ ≥ δ and its interval above 0; no room: the interval below δ. Absolute: "
        "(C_EL* − C_CV*) / C_U.",
        f"Hollow: flat, where the covariate-free plan comes within {100 * flat_share:g}% of CV* (or of EL* on the "
        "mean), so no category is issued; a flat ceiling counts as no room.",
    ], 12.4)
    top, bottom = 1.8, notes_height(notes) + 0.75
    height = top + bottom + 0.245 * (positions[-1] + 2.3)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, height), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.965, top=1 - top / height, bottom=bottom / height, wspace=0.42)
    design = {cell: ([r["fleet"] for r in rows if r["cell"] == cell],
                     max(r.get("replications") or 0 for r in rows if r["cell"] == cell)) for cell in cells}
    title_block(fig, "The CVaR ceiling and its mean cost", design_line(summary["q1"].get("layout", "rolling"), design)
                + "\n" + MECHANISM)
    panels = ((left, "ceiling", "flat_tail", f"Ceiling Γ = 1 − {P_TAIL}(EL*)",
               "Share of the achievable tail gain, widened 95% interval"),
              (right, "ceiling_mean_cost", "flat_mean", f"Its mean cost 1 − {P_MEAN}(CV*)",
               "Share of the achievable mean gain, widened 95% interval"))
    for ax, key, flat, title, label in panels:
        ax.set_facecolor(BACKGROUND)
        ax.axvspan(-delta, delta, color=BAND, linewidth=0, zorder=0)
        ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
        for position, record in zip(positions, rows):
            estimate(ax, position, record[key], hollow=bool(record.get(flat)))
        ax.set_xlim(extent([record[key] for record in rows], floor=0, ceiling=2 * delta, pad=0.06))
        ax.annotate(f"δ = {delta:g}", (delta, -1.05), xytext=(4, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=8.5, color=MUTED)
        for start, end in zip(centers, centers[1:]):
            ax.axhline((start + end) / 2 + _half_gap(positions, start, end), color=GRID, linewidth=1)
        ax.grid(axis="x", color=GRID)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        style_axis(ax)
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
        ax.set_xlabel(label, color=MUTED, fontsize=10)
    left.set_yticks(positions, [record["fleet"] for record in rows])
    left.set_ylim(positions[-1] + 0.7, -1.6)
    left.tick_params(axis="y", length=0, pad=8)
    for tick in left.get_yticklabels():
        tick.set_color(MUTED)
    for cell, center in zip(cells, centers):
        left.annotate(cell_name(cell), (0, center), xycoords=("axes fraction", "data"), xytext=(-46, 2),
                      textcoords="offset points", ha="right", va="bottom", fontsize=10, fontweight="bold", color=INK)
        left.annotate(CELLS.get(cell, ""), (0, center), xycoords=("axes fraction", "data"), xytext=(-46, -1),
                      textcoords="offset points", ha="right", va="top", fontsize=8.5, color=MUTED)
    left.annotate("Category · absolute", (1.04, -1.05), xycoords=("axes fraction", "data"), va="center", fontsize=8.5,
                  color=MUTED)
    for position, record in zip(positions, rows):
        absolute = (record.get("absolute_ceiling") or {}).get("value")
        text = record["ceiling"].get("category", "")
        if absolute is not None:
            text += f" · {100 * absolute:.2f}%"
        left.annotate(text, (1.04, position), xycoords=("axes fraction", "data"), va="center", fontsize=9,
                      color=INK if record["ceiling"].get("category") == "room" else MUTED)
    footnote(fig, height, notes)
    return fig


def _half_gap(positions, start, end):
    """The offset from the midpoint of two group centers to the midpoint of the gap between the groups."""
    before = max(p for p in positions if p <= (start + end) / 2 + 1e-9 and p >= start - 1e-9)
    after = min(p for p in positions if p > before)
    return (before + after) / 2 - (start + end) / 2


# ---------------------------------------------------------------------------------------------------------------
# Chart 16: the policies
# ---------------------------------------------------------------------------------------------------------------

def policies_chart(summary, fleets=("25%", "100%")):
    """P*_mean and P*_tail by policy at the 25% and 100% fleets: B0's estimate and widened 95% interval, and the range of
    the other rolling cells' estimates (flat cells left out), against the covariate-free anchor (0), the truth-planned
    optimum (1) and the band within delta of it."""
    delta, _ = rules(summary)
    layout = summary["q1"].get("layout", "rolling")
    tables = {key: table for key, table in summary["policies"].items() if key.startswith(f"{layout} ")}
    cells = list(dict.fromkeys(key.split(" ")[1] for key in tables))
    fleets = [fleet for fleet in fleets if f"{layout} B0 {fleet}" in tables]
    if not fleets:
        return placeholder("Share of the achievable gain, by policy", MECHANISM, "No B0 policy table yet",
                           "The summary has no rolling B0 table at the 25% or 100% fleet.")
    flats = {(r["cell"], r["fleet"]): r for r in summary["q1"]["cells"]}
    rows = entries(POLICY_GROUPS, tables[f"{layout} B0 {fleets[0]}"])
    positions = np.arange(len(rows))
    others = len([cell for cell in cells if cell != "B0"])
    base_runs = max([table.get("unconditional", {}).get("replications") or 0 for key, table in tables.items()
                     if key.split(" ")[1] == "B0"] or [0])
    notes = wrapped([
        f"Dot and line: B0 with its widened 95% interval ({base_runs} replications). Bar: lowest to highest estimate over "
        f"the other {others} cells; flat cells, where no category is issued, are left out. Shaded: within δ = {delta:g} "
        "of the optimum.",
        f"{P_MEAN} = (E_U − E_m) / (E_U − E_EL*) on mean loss; {P_TAIL} = (C_U − C_m) / (C_U − C_CV*) on the conditional "
        "CVaR 90%, so EL* and CV* score 1 on their own index.",
    ], 13.0)
    foot = notes_height(notes)
    top, bottom = 2.1, foot + 0.95
    height = top + bottom + 0.34 * len(rows) - 0.5
    columns = [(fleet, metric) for fleet in fleets for metric in ("p_star_mean", "p_star_tail")]
    ratios = [1, 1, 0.16, 1, 1][:len(columns) + (len(columns) > 2)]
    fig = plt.figure(figsize=(13.0, height))
    grid = fig.add_gridspec(1, len(ratios), width_ratios=ratios, left=0.2, right=0.975, top=1 - top / height,
                            bottom=bottom / height, wspace=0.07)
    slots = [0, 1, 3, 4][:len(columns)]
    axes = []
    for slot in slots:
        axes.append(fig.add_subplot(grid[0, slot], sharey=axes[0] if axes else None))
    design = {}
    for cell in cells:
        counts = [table.get("unconditional", {}).get("replications") or 0 for key, table in tables.items()
                  if key.split(" ")[1] == cell and key.split(" ")[2] in fleets]
        shown = [fleet for fleet in fleets if f"{layout} {cell} {fleet}" in tables]
        if shown:
            design[cell] = (shown, max(counts or [0]))
    title_block(fig, "Share of the achievable gain, by policy and cell", design_line(layout, design) + "\n" + MECHANISM)
    values = []
    for (fleet, metric), ax in zip(columns, axes):
        flat_key = "flat_tail" if metric == "p_star_tail" else "flat_mean"
        base = tables[f"{layout} B0 {fleet}"]
        others = [cell for cell in cells if cell != "B0" and f"{layout} {cell} {fleet}" in tables
                  and not flats.get((cell, fleet), {}).get(flat_key)]
        ax.set_facecolor(BACKGROUND)
        ax.axvspan(1 - delta, 1, color=BAND, linewidth=0, zorder=0)
        ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
        ax.axvline(1, color=MUTED, linewidth=1, linestyle=DASH, zorder=1)
        for position, (kind, name) in zip(positions, rows):
            if kind == "group":
                if position:
                    ax.axhline(position - 0.5, color=GRID, linewidth=1)
                continue
            spread = [tables[f"{layout} {cell} {fleet}"].get(name, {}).get(metric, {}).get("value") for cell in others]
            spread = [value for value in spread if value is not None]
            if spread:
                ax.plot([min(spread), max(spread)], [position, position], color=RANGE, linewidth=6, alpha=0.75,
                        solid_capstyle="round", zorder=1.5)
                values += [{"value": value} for value in spread]
            item = base.get(name, {}).get(metric)
            estimate(ax, position, item, hollow=bool(flats.get(("B0", fleet), {}).get(flat_key)), size=7.5)
            values.append(item)
        ax.grid(axis="x", color=GRID)
        style_axis(ax)
        ax.set_title(P_MEAN if metric == "p_star_mean" else P_TAIL, loc="left", fontsize=11, color=INK, pad=8)
    low, high = extent(values, floor=-0.05, ceiling=1.05, pad=0.02)
    for (fleet, metric), ax in zip(columns, axes):
        ax.set_xlim(max(low, -1.0), min(high, 2.0))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.annotate("covariate-free", (0, 0), xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=8, color=MUTED)
        ax.annotate("EL*" if metric == "p_star_mean" else "CV*", (1, 0), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8, color=MUTED)
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    axes[0].set_yticks(positions, [name if kind == "group" else NAMES.get(name, name) for kind, name in rows])
    group_labels(axes[0], rows)
    axes[0].set_ylim(len(rows) - 0.5, -0.5)
    axes[0].tick_params(axis="y", length=0, pad=10)
    for index, fleet in enumerate(fleets):
        pair = axes[2 * index:2 * index + 2]
        x0, x1 = pair[0].get_position().x0, pair[-1].get_position().x1
        fig.text((x0 + x1) / 2, 1 - 1.62 / height, f"Fleet {fleet} of the forecast", ha="center", va="bottom",
                 fontsize=12, fontweight="bold", color=INK)
    fig.text(0.6, (foot + 0.3) / height, "Share of the achievable gain: 0 for the covariate-free plan, 1 for the plan "
             "optimal on the true law", ha="center", fontsize=10, color=MUTED)
    footnote(fig, height, notes)
    return fig


# ---------------------------------------------------------------------------------------------------------------
# Chart 17: the Gen-DFL arms
# ---------------------------------------------------------------------------------------------------------------

def comparison(record, key, b):
    """One Q3 comparison of a cell record, or None where it does not run there."""
    found = record.get(key)
    if key == "ban_rudin":
        found = next((item for item in found or [] if item.get("b") == b), None)
    return found


def verdict_mark(ax, position, item, verdict, low, high, size=7.5):
    """A paired difference's interval and its verdict marker (VERDICTS), clipped to [low, high]: an estimate beyond
    the range sits at the edge, labeled with its value."""
    marker, face, edge = VERDICTS.get(verdict, VERDICTS["undefined"])
    if item.get("interval"):
        start, end = max(item["interval"][0], low), min(item["interval"][1], high)
        if start < end:
            ax.plot([start, end], [position, position], color=MUTED, linewidth=1.8, solid_capstyle="round", zorder=2)
    value = item["value"]
    shown = min(max(value, low), high)
    ax.plot(shown, position, marker, markersize=size + (1 if marker in "<>" else 0), markerfacecolor=face,
            markeredgecolor=edge, markeredgewidth=1.5, zorder=3, clip_on=False)
    if shown != value:
        inward = 1 if value < low else -1
        ax.annotate(f"{value:+.2f}", (shown, position), xytext=(9 * inward, 0), textcoords="offset points",
                    ha="left" if inward > 0 else "right", va="center", fontsize=7.5, color=edge, zorder=4,
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": BACKGROUND, "edgecolor": "none"})


def gendfl_chart(summary):
    """Q3 on the fixed layout: the paired differences of the Gen-DFL arms against likelihood (G0), Ban-Rudin and the
    scenario plans, by cell and fleet, with widened 95% intervals, the delta band, each verdict, Holm's rejections and
    the fixed-layout ceiling; a placeholder while the summary has no fixed-layout runs."""
    delta, _ = rules(summary)
    q3 = summary.get("q3") or {}
    title = "Decision-focused generators against the alternatives"
    if not q3.get("cells"):
        status = q3.get("status") or "the summary has no fixed-layout cell"
        return placeholder(title, "Fixed layout · cells B0, TC, F+ and I0 · fleets 25%, 50% and 100% of the forecast\n"
                           + MECHANISM, "Fixed-layout runs not yet available",
                           f"The summary's Q3 block reads: {status}.\nThis chart fills in once the fixed-layout "
                           "aggregates are summarized.")
    records = q3["cells"]
    cells = list(dict.fromkeys(record["cell"] for record in records))
    fleets = [fleet for fleet in ("25%", "50%", "100%") if any(r["fleet"] == fleet for r in records)]
    rows = []
    for cell in cells:
        rows.append(("group", cell))
        rows += [("row", (cell, index)) for index in range(len(COMPARISONS))]
    positions = np.arange(len(rows), dtype=float)
    overall = q3.get("overall") or {}
    answer = overall.get("answer")
    if answer and overall.get("qualifying"):
        answer += f" (in {listing(overall['qualifying'])})"
    notes = wrapped([
        "G0: maximum likelihood; G2-s: Gen-DFL's contrastive CVaR loss with the storm-scenario proxy; G2-r: the paper's "
        "printed regret surrogate; G1: fine-tuning on the realized task loss; G2-p vs G0q: the perfect-proxy pair. "
        "Ban–Rudin: linear quantile regression at the critical fractile, and its fleet-consistent form. Shaded: within "
        f"δ = {delta:g}. Differences beyond ±{FOCUS:g} sit at the edge with their value. Holm: the primary comparison "
        "is rejected by Holm's procedure over B0, TC and F+ at 50% and 100%, in either direction.",
        *([f"Q3 answer: {answer}."] if answer else []),
    ], 12.4)
    foot = notes_height(notes)
    top, bottom = 1.8, foot + 1.4
    height = top + bottom + 0.205 * (len(rows) + 1.1)
    fig, axes = plt.subplots(1, len(fleets), figsize=(12.4, height), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.215, right=0.975, top=1 - top / height, bottom=bottom / height, wspace=0.08)
    design = {}
    for cell in cells:
        shown = [r for r in records if r["cell"] == cell]
        runs = [(r.get("fixed_ceiling") or {}).get("replications") or (r.get("primary") or {}).get("replications") or 0
                for r in shown]
        design[cell] = ([r["fleet"] for r in shown], max(runs or [0]))
    title_block(fig, title, design_line("fixed", design) + "\n" + MECHANISM)
    by_key = {(r["cell"], r["fleet"]): r for r in records}
    marks, holm_rows, items = [], [], []
    for ax, fleet in zip(axes, fleets):
        ax.set_facecolor(BACKGROUND)
        ax.axvspan(-delta, delta, color=BAND, linewidth=0, zorder=0)
        ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
        for position, (kind, value) in zip(positions, rows):
            if kind == "group":
                if position:
                    ax.axhline(position - 0.5, color=GRID, linewidth=1)
                record = by_key.get((value, fleet))
                ceiling = ((record or {}).get("fixed_ceiling") or {}).get("ceiling", {}).get("category")
                text = f"ceiling: {ceiling}" if ceiling else "not run"
                ax.annotate(text, (0.02, position), xycoords=("axes fraction", "data"), va="center", fontsize=8.5,
                            color=MUTED)
                continue
            cell, index = value
            key, b, _, statistic = COMPARISONS[index]
            found = comparison(by_key.get((cell, fleet)) or {}, key, b)
            item = (found or {}).get(statistic) or {}
            if item.get("value") is None:
                note = (found or {}).get("verdict") if found else None
                ax.annotate(note if note and note != "not run" else "not run", (0.02, position),
                            xycoords=("axes fraction", "data"), va="center", fontsize=7.5, color=FAINT)
                continue
            marks.append((ax, position, item, found.get("verdict")))
            items.append(item)
            if key == "primary" and (found.get("holm") or {}).get("rejected"):
                holm_rows.append((ax, position, item))
        ax.grid(axis="x", color=GRID)
        style_axis(ax)
        ax.set_title(f"Fleet {fleet} of the forecast", loc="left", fontsize=11, color=INK, pad=10)
    low, high = extent(items, floor=-2 * delta, ceiling=2 * delta, pad=0.08)
    low, high = max(low, -FOCUS), min(high, FOCUS)
    axes[0].set_xlim(low, high)
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax, position, item, verdict in marks:
        verdict_mark(ax, position, item, verdict, low, high)
    for ax, position, item in holm_rows:
        start, end = item.get("interval") or [item["value"]] * 2
        # The label starts beyond the interval and the shaded band, so it never crosses the zero line.
        if high - min(max(end, delta), high) > 0.3 * (high - low):
            ax.annotate("Holm: rejected", (min(max(end, delta), high), position), xytext=(6, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=7.5, color=MUTED)
        else:
            ax.annotate("Holm: rejected", (max(min(start, -delta), low), position), xytext=(-6, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=7.5, color=MUTED)
    for ax in axes:
        ax.annotate(f"δ = {delta:g}", (delta, -0.95), xytext=(3, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=8, color=MUTED)
    labels = [f"{cell_name(value)} · {CELLS.get(value, '')}" if kind == "group" else COMPARISONS[value[1]][2]
              for kind, value in rows]
    axes[0].set_yticks(positions, labels)
    group_labels(axes[0], rows)
    axes[0].set_ylim(len(rows) - 0.4, -1.5)
    axes[0].tick_params(axis="y", length=0, pad=10)
    fig.supxlabel(f"Paired difference, first arm minus second: Δ{P_TAIL} (Δ{P_MEAN} for G1), widened 95% interval",
                  x=0.595, y=(foot + 0.85) / height, fontsize=10, color=MUTED)
    handles = []
    for verdict, label in VERDICT_KEY:
        marker, face, edge = VERDICTS[verdict]
        handles.append(Line2D([], [], marker=marker, linestyle="none", markersize=8, markerfacecolor=face,
                              markeredgecolor=edge, markeredgewidth=1.5, label=label))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.05, (foot + 0.3) / height), ncol=6,
               frameon=False, fontsize=9, labelcolor=INK, handletextpad=0.4, columnspacing=1.6, borderaxespad=0)
    footnote(fig, height, notes)
    return fig


# ---------------------------------------------------------------------------------------------------------------
# Chart 18: the inference check
# ---------------------------------------------------------------------------------------------------------------

def caterpillar(ax, items, target_key, pooled=None):
    """Each replication's realized-label value and storm-bootstrap interval against its population target, ordered by
    the target; intervals that miss the target are drawn in the highlight color. Returns (covered, total)."""
    items = sorted(items, key=lambda item: item[target_key])
    covered = 0
    for x, item in enumerate(items, start=1):
        low, high = item["interval"]
        hit = low <= item[target_key] <= high
        covered += hit
        ax.plot([x, x], [low, high], color=MUTED if hit else HIGHLIGHT, linewidth=1.8, solid_capstyle="round",
                zorder=2)
        ax.plot(x, item["realized"], "o", markersize=4.5, color=INK, markeredgecolor=BACKGROUND, markeredgewidth=0.8,
                zorder=3)
        ax.plot(x, item[target_key], "_", markersize=9, markeredgewidth=2.2, color=SCALE, zorder=4)
    if pooled is not None:
        ax.axhline(pooled, color=SCALE, linewidth=1.1, linestyle=DASH, zorder=1)
    ax.set_xlim(0, len(items) + 1)
    ax.set_xticks([1, len(items)], ["lowest", "highest"])
    return covered, len(items)


def inference_chart(summary):
    """The inference check on B0: realized-label P with its storm-bootstrap interval against the same-storm population
    P_PF, per replication, for the paired policies and their difference; and every policy's coverage of the same-storm
    target, of B0's pooled P_PF and over the pseudo-realizations, against the nominal 95%."""
    check = summary.get("inference_check") or {}
    title = "Realized-label P against population P"
    policies = check.get("policies") or {}
    pair = (check.get("paired_difference") or {}).get("pair", "quantile-storm_scenarios").split("-")
    if not policies or not all(policies.get(name, {}).get("per_replication") for name in pair):
        return placeholder(title, MECHANISM, "Inference check not yet available",
                           f"The summary's inference check reads: {check.get('status', 'no per-replication rows')}.")
    base = next((r for r in summary["q1"]["cells"] if r["cell"] == "B0" and r["setting"] == "primary"), {})
    storms = (base.get("descriptives") or {}).get("storms_per_replication")
    replications = check.get("replications") or len(policies[pair[0]]["per_replication"])
    subtitle = (f"Rolling layout · cell B0 at the {base.get('fleet', '25%')} fleet (the real run's primary setting) · "
                f"{replications} replications" + (f" of {storms:.0f} test storms" if storms else "") + "\n" + MECHANISM)
    notes = wrapped(["Realized-label P: the real evaluation's statistic, recomputed from one realized loss per storm with "
                     "its 2,000-draw storm bootstrap. Population P_PF: the same plans scored on the true law. "
                     "Descriptive; no decision rule."], 13.0)
    foot = notes_height(notes)
    height = 11.6 + max(0.0, foot - 0.4)
    fig = plt.figure(figsize=(13.0, height))
    title_block(fig, title, subtitle)
    top = fig.add_gridspec(1, 3, left=0.075, right=0.975, top=1 - 2.05 / height, bottom=1 - 5.05 / height,
                           wspace=0.2)
    shown = entries(GROUPS, policies)
    lower = fig.add_gridspec(1, 3, left=0.2, right=0.975, top=1 - 6.35 / height, bottom=(foot + 1.1) / height,
                             wspace=0.1)
    p_axes = [fig.add_subplot(top[0, 0])]
    p_axes.append(fig.add_subplot(top[0, 1], sharey=p_axes[0]))
    difference_ax = fig.add_subplot(top[0, 2])
    for ax, name in zip(p_axes, pair):
        record = policies[name]
        covered, total = caterpillar(ax, record["per_replication"], "same_storm_p_pf", record.get("pooled_p_pf"))
        pooled = record.get("coverage_pooled") or {}
        ax.set_title(f"{NAMES.get(name, name)}\n", loc="left", fontsize=11, color=INK, pad=4)
        ax.text(0, 1.03, f"{covered} of {total} intervals cover the same-storm P"
                + (f" · {pooled['covered']} of {total} B0's pooled P" if pooled else ""), transform=ax.transAxes,
                fontsize=8.5, color=MUTED)
    difference = check.get("paired_difference")
    if difference and difference.get("per_replication"):
        covered, total = caterpillar(difference_ax, difference["per_replication"], "population")
        difference_ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
        signs = difference.get("excludes_zero") or {}
        positive, negative = signs.get("population_positive", {}), signs.get("population_negative", {})
        difference_ax.set_title(f"{SHORT.get(pair[0], pair[0])} − {SHORT.get(pair[1], pair[1]).lower()}\n\n",
                                loc="left", fontsize=11, color=INK, pad=4)
        detail = (f"{covered} of {total} cover · excluding 0: {positive.get('excluding_zero', 0)} of "
                  f"{positive.get('replications', 0)} with a positive population difference, "
                  f"{negative.get('excluding_zero', 0)} of {negative.get('replications', 0)} with a negative one")
        difference_ax.text(0, 1.03, "\n".join(textwrap.wrap(detail, 62)), transform=difference_ax.transAxes,
                           fontsize=8.5, color=MUTED, va="bottom", linespacing=1.3)
    for ax in (*p_axes, difference_ax):
        ax.set_facecolor(BACKGROUND)
        ax.grid(axis="y", color=GRID)
        style_axis(ax)
        ax.set_xlabel("B0 replications, by population value", color=MUTED, fontsize=9.5)
    p_axes[0].set_ylabel("Coefficient P", color=MUTED, fontsize=10)
    p_axes[1].tick_params(axis="y", labelleft=False)
    difference_ax.set_ylabel("Difference in P", color=MUTED, fontsize=10)
    handles = [Line2D([], [], color=MUTED, linewidth=1.8, marker="o", markersize=4.5, markerfacecolor=INK,
                      markeredgecolor=BACKGROUND, label="Realized-label P and its 95% storm-bootstrap interval"),
               Line2D([], [], color=HIGHLIGHT, linewidth=1.8, label="Interval misses the population value"),
               Line2D([], [], color=SCALE, marker="_", markersize=9, markeredgewidth=2.2, linestyle="none",
                      label="Population P of the same storms (P_PF)"),
               Line2D([], [], color=SCALE, linewidth=1.1, linestyle=DASH, label="B0's pooled P_PF")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.07, 1 - 5.75 / height), ncol=4, frameon=False,
               fontsize=9, labelcolor=INK, borderaxespad=0)
    coverage_axes = [fig.add_subplot(lower[0, 0])]
    coverage_axes += [fig.add_subplot(lower[0, k], sharey=coverage_axes[0]) for k in (1, 2)]
    panels = (("coverage_same_storm", "Same-storm target (a)"), ("coverage_pooled", "B0's pooled target (b)"),
              ("pseudo_realizations", "Pseudo-realizations, target (a)"))
    positions = np.arange(len(shown))
    nominal, values = 0.95, []
    for ax, (key, label) in zip(coverage_axes, panels):
        ax.set_facecolor(BACKGROUND)
        ax.axvline(nominal, color=MUTED, linewidth=1, linestyle=DASH, zorder=1)
        for position, (kind, name) in zip(positions, shown):
            if kind == "group":
                if position:
                    ax.axhline(position - 0.5, color=GRID, linewidth=1)
                continue
            found = policies[name].get(key) or {}
            item = found.get("share") if key == "pseudo_realizations" else (
                {"value": found.get("share"), "interval": found.get("clopper_pearson")} if found else None)
            estimate(ax, position, item, size=7)
            values.append(item)
        ax.grid(axis="x", color=GRID)
        style_axis(ax)
        ax.set_title(label, loc="left", fontsize=11, color=INK, pad=8)
    low, high = extent(values, floor=0.85, ceiling=1.0, pad=0.04)
    for ax in coverage_axes:
        ax.set_xlim(max(low, 0), min(high, 1.02))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.annotate("nominal 95%", (nominal, 0), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=8, color=MUTED)
    for ax in coverage_axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    coverage_axes[0].set_yticks(positions, [name if kind == "group" else NAMES.get(name, name) for kind, name in shown])
    group_labels(coverage_axes[0], shown)
    coverage_axes[0].set_ylim(len(shown) - 0.5, -0.5)
    coverage_axes[0].tick_params(axis="y", length=0, pad=10)
    fig.text(0.055, 1 - 6.02 / height, "Coverage of the realized-label 95% intervals, by policy", fontsize=12,
             fontweight="bold", color=INK, va="bottom")
    fig.supxlabel("Share of intervals covering the target, with 95% interval (Clopper–Pearson over replications; "
                  "replication bootstrap for pseudo-realizations)", x=0.59, y=(foot + 0.35) / height, fontsize=10,
                  color=MUTED)
    footnote(fig, height, notes)
    return fig


# ---------------------------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    """Render charts 15-18 from the summary into the output folder."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, default=SUMMARY, help="default: %(default)s")
    parser.add_argument("--output-dir", type=Path, default=PLOTS, help="default: %(default)s")
    args = parser.parse_args(argv)
    summary = json.loads(args.summary.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, chart in zip(CHARTS, (ceiling_chart, policies_chart, gendfl_chart, inference_chart)):
        figure = chart(summary)
        path = args.output_dir / f"{name}.png"
        figure.savefig(path, dpi=200, facecolor=BACKGROUND)
        plt.close(figure)
        print(path)


if __name__ == "__main__":
    main()
