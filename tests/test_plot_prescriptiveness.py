"""Charts 08 and 09 name the forecast design behind their models."""

import pytest

from storm_join import regression

pytest.importorskip("matplotlib")
from storm_join import plot_prescriptiveness as plot  # noqa: E402
from storm_join.plot_results import plt  # noqa: E402

BASE = list(regression.FEATURE_NAMES)
C3 = regression.CANDIDATES[regression.ADOPTED_CANDIDATE]
SPLITS = {"validation": {"years": [2021, 2022]}, "test": {"years": [2023, 2025]}}
SCORES = {"validation_prescriptiveness": 0.1, "test_prescriptiveness": -0.02}
SPO_SUBTITLE = "Common quarter-crew grid · settings fixed in advance · held-out test"


def backtest_summary(**changes):
    """A backtest summary on the adopted design, as allocation_backtest records it."""
    design = regression.adopted_design_record(
        feature_names={"linear": BASE + list(C3.linear), "neighbor": BASE + list(C3.neighbor)},
        forecast_policies={"knn": "neighbor", "tree": "neighbor", "rf": "neighbor", "ridge": "linear"})
    design.update(changes)
    models = {name: dict(SCORES) for name in ("knn", "tree", "rf", "ridge", "size_only")}
    return {"splits": SPLITS, "models": models, "design": design}


def spo_summary(features=BASE):
    """An SPO+ grid summary, which records its linear model's features and no design block."""
    models = {name: dict(SCORES) for name in ("knn", "tree", "rf", "ridge", "least_squares", "spo_plus", "size_only")}
    return {"splits": SPLITS, "models": models, "linear_model": {"feature_names": list(features)},
            "plot_subtitle": SPO_SUBTITLE}


def chart_text(summary):
    """The figure's free text (title, subtitle, footnote) and its legend labels."""
    figure = plot.prescriptiveness_chart(summary)
    try:
        return ([text.get_text() for text in figure.texts],
                [text.get_text() for text in figure.axes[0].get_legend().get_texts()])
    finally:
        plt.close(figure)


def test_the_backtest_chart_names_the_adopted_design_and_does_not_call_its_test_held_out():
    tag, notes, test_label = plot.forecast_design(backtest_summary())
    assert (tag, test_label) == ("Adopted C3 design", "Test")
    assert notes == [
        "kNN, CART and random forest inputs in the adopted C3 design: the 11 base features, parametric peak wind "
        "and log routine outage q90.",
        "Ridge inputs in the adopted C3 design: the 11 base features, parametric wind excess² and log routine "
        "outage q90.",
        "The 2023–2025 test storms also entered the rule that adopted this design, so they are not an untouched "
        "holdout.",
    ]
    texts, legend = chart_text(backtest_summary())
    assert "Adopted C3 design · Expected-loss allocation for neighbor models · Point-forecast allocation for Ridge" in texts
    assert legend == ["Validation · 2021–2022", "Test · 2023–2025"]
    assert not any("Held-out" in text or "held-out" in text for text in texts + legend)


def test_the_spo_plus_chart_names_the_11_base_features_and_keeps_its_held_out_test():
    assert plot.forecast_design(spo_summary())[0::2] == ("11 base features", "Held-out test")
    texts, legend = chart_text(spo_summary())
    assert f"11 base features · {SPO_SUBTITLE}" in texts
    assert legend == ["Validation · 2021–2022", "Held-out test · 2023–2025"]
    footnote = next(text for text in texts if text.startswith("* SPO+"))
    assert footnote.splitlines()[1] == "Every forecast model here uses the 11 base features, not the adopted C3 design."


def test_a_design_the_chart_cannot_name_is_refused():
    for changes in ({"name": regression.ORIGINAL}, {"candidate": "C2"}):
        with pytest.raises(ValueError):
            plot.forecast_design(backtest_summary(**changes))
    mismatched = backtest_summary()
    mismatched["design"]["feature_names"]["neighbor"] = BASE + list(C3.linear)
    with pytest.raises(ValueError):
        plot.forecast_design(mismatched)
    with pytest.raises(ValueError):
        plot.forecast_design(spo_summary(BASE + ["pw_sq"]))
    with pytest.raises(ValueError):
        plot.forecast_design(spo_summary(BASE[1:]))
