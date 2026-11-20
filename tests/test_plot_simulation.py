"""Charts 15-18 of the simulation study render from a summary (storm_join/plot_simulation.py): with and without the
fixed layout, from summaries the report builds on small synthetic aggregates."""

import pytest

from storm_join import simulation_report as report

from test_simulation_report import LEVELS, rolling_block, synthetic_rows, write_folder

pytest.importorskip("matplotlib")
from storm_join import plot_simulation as plot  # noqa: E402
from storm_join.plot_results import plt  # noqa: E402

FIXED_FLEETS = ["primary", "fleet_50pct", "fleet_100pct"]
GENERATORS = {"gen_mle80_el": (0.86, 0.945), "gen_mle80_cvar_90": (0.87, 0.925),
              "gendfl_scen_el": (0.86, 0.94), "gendfl_scen_cvar_90": (0.865, 0.915),
              "gendfl_regret_el": (0.9, 0.97), "gendfl_regret_cvar_90": (0.91, 0.96),
              "gen_task_el": (0.84, 0.95), "gen_task_cvar_90": (0.86, 0.93),
              "gen_mleq_el": (0.83, 0.94), "gen_mleq_cvar_90": (0.85, 0.915),
              "gendfl_true_el": (0.83, 0.935), "gendfl_true_cvar_90": (0.85, 0.91), "quantile_fleet": (0.86, 0.935)}
ARMS = ("g0", "g0_80", "g2s", "g2r", "g1", "g0q", "g2p", "quantile_fleet")


def fixed_block(cells, replications):
    proxy = ("B0", "TC", "F+")
    arm_fleets = {arm: {cell: (["fleet_50pct", "fleet_100pct"] if arm in ("g0q", "g2p") else list(FIXED_FLEETS))
                        for cell in cells if arm not in ("g0q", "g2p") or cell in proxy} for arm in ARMS}
    return {"harness": "fixed", "layout": "fixed", "pilot": False, "arms": list(ARMS), "arm_fleets": arm_fleets,
            "g2s_25pct": True, "betas": {"g1": 10.0, "g2s": 10.0, "g2r": 10.0, "g2p": 10.0},
            "cells": {cell: {"fleets": list(FIXED_FLEETS), "replications": replications} for cell in cells}}


@pytest.fixture(scope="module")
def summaries(tmp_path_factory):
    rolling_cells = {"B0": (["primary", "fleet_10pct", "fleet_50pct", "fleet_100pct"], 6),
                     "TC": (["primary", "fleet_100pct"], 5), "S": (["primary", "fleet_100pct"], 5)}
    rows = synthetic_rows("rolling", "B0", rolling_cells["B0"][0], ("main", "seasons_2021_2025", "n_minus_kept"), 6,
                          "", seed=11)
    rows += synthetic_rows("rolling", "TC", rolling_cells["TC"][0], ("main",), 5, "", seed=12)
    rows += synthetic_rows("rolling", "S", rolling_cells["S"][0], ("main",), 5, "", seed=13)
    only_rolling = tmp_path_factory.mktemp("rolling_only")
    write_folder(only_rolling, [dict(row) for row in rows], rolling_block(rolling_cells))
    both = tmp_path_factory.mktemp("both_layouts")
    levels = {**LEVELS, **GENERATORS}
    fixed_rows = []
    for seed, cell in enumerate(("B0", "TC", "I0"), start=20):
        fixed_rows += synthetic_rows("fixed", cell, FIXED_FLEETS, ("main",), 5, "", seed=seed, levels=levels)
    blocks = {**rolling_block(rolling_cells), "fixed": fixed_block(("B0", "TC", "I0"), 5)}
    write_folder(both, [dict(row) for row in rows] + fixed_rows, blocks)
    return {name: report.build(report.load(folder), allow_uncommitted=True)
            for name, folder in (("rolling", only_rolling), ("both", both))}


CHARTS = (plot.ceiling_chart, plot.policies_chart, plot.gendfl_chart, plot.inference_chart)


@pytest.mark.parametrize("which", ["rolling", "both"])
def test_every_chart_renders(summaries, tmp_path, which):
    for name, chart in zip(plot.CHARTS, CHARTS):
        figure = chart(summaries[which])
        path = tmp_path / f"{name}.png"
        figure.savefig(path, dpi=60, facecolor=plot.BACKGROUND)
        plt.close(figure)
        assert path.stat().st_size > 5_000


def test_gendfl_chart_has_the_fixed_layout_or_a_placeholder(summaries):
    assert not summaries["rolling"]["q3"].get("cells")
    figure = plot.gendfl_chart(summaries["rolling"])
    texts = " ".join(text.get_text() for text in figure.texts)
    assert "not yet available" in texts
    plt.close(figure)
    assert summaries["both"]["q3"]["cells"]
    figure = plot.gendfl_chart(summaries["both"])
    labels = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]
    assert "G2-s vs G0" in labels and any(label.startswith("I0") for label in labels)
    assert len(figure.axes) == 3  # one panel per fixed-layout fleet
    plt.close(figure)


def test_footnotes_wrap_to_the_figure():
    lines = plot.wrapped(["word " * 200], 12.4)
    assert len(lines) > 1 and max(len(line) for line in lines) <= int(14.0 * 12.4)
