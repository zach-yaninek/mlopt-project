"""Charts 08, 09 and 10 name the forecast design behind their models."""

import pytest

from storm_join import regression

pytest.importorskip("matplotlib")
from storm_join import plot_prescriptiveness as plot  # noqa: E402
from storm_join import plot_spo_training_comparison as training  # noqa: E402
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
    # A charted model whose family's features are missing, a model with no footnote name (the continuous
    # experiment's 'mse' on chart 08 or 09), and a linear model whose features disagree with the design.
    no_linear = backtest_summary()
    del no_linear["design"]["feature_names"]["linear"]
    with pytest.raises(ValueError, match="no linear features"):
        plot.forecast_design(no_linear)
    with pytest.raises(ValueError, match="No footnote name"):
        plot.forecast_design(continuous_summary(adopted=True))
    disagreeing = spo_design_summary()
    disagreeing["linear_model"]["feature_names"] = BASE
    with pytest.raises(ValueError, match="not the design's linear features"):
        plot.forecast_design(disagreeing)


def spo_design_summary():
    """An SPO+ grid summary on the adopted design, as spo_plus records it."""
    summary = spo_summary(BASE + list(C3.linear))
    summary["plot_subtitle"] = "Common quarter-crew grid · settings fixed in advance"
    summary["design"] = regression.adopted_design_record(
        feature_names={"linear": BASE + list(C3.linear), "neighbor": BASE + list(C3.neighbor)},
        forecast_policies={"knn": "neighbor", "tree": "neighbor", "rf": "neighbor", "ridge": "linear",
                           "least_squares": "linear", "spo_plus": "linear"})
    return summary


def test_the_spo_plus_chart_on_the_adopted_design_names_both_model_families():
    tag, notes, test_label = plot.forecast_design(spo_design_summary())
    assert (tag, test_label) == ("Adopted C3 design", "Test")
    assert notes[1] == ("Ridge, least squares and SPO+ inputs in the adopted C3 design: the 11 base features, "
                        "parametric wind excess² and log routine outage q90.")
    texts, legend = chart_text(spo_design_summary())
    assert "Adopted C3 design · Common quarter-crew grid · settings fixed in advance" in texts
    assert legend == ["Validation · 2021–2022", "Test · 2023–2025"]


def continuous_summary(adopted):
    """A continuous SPO+ summary whose P values agree with its losses and benchmarks."""
    models = {name: {"validation_prescriptiveness": 0.2, "test_prescriptiveness": 0.1,
                     "validation_mean_realized_storm_loss": 80.0, "test_mean_realized_storm_loss": 90.0}
              for name in ("mse", "spo_plus")}
    summary = {"splits": SPLITS, "models": models,
               "benchmarks": {split: {"unconditional_loss": 100.0, "oracle_loss": 0.0} for split in SPLITS},
               "linear_model": {"feature_names": BASE + (list(C3.linear) if adopted else [])}}
    if adopted:
        summary["design"] = regression.adopted_design_record(feature_names={"linear": BASE + list(C3.linear)},
                                                             forecast_policies={"mse": "linear", "spo_plus": "linear"})
    return summary


@pytest.mark.parametrize("adopted", [True, False])
def test_the_training_comparison_names_its_design(adopted):
    figure = training.training_comparison_chart(continuous_summary(adopted))
    try:
        texts = [text.get_text() for text in figure.texts]
        rows = [label.get_text() for label in figure.axes[0].get_yticklabels()]
    finally:
        plt.close(figure)
    tag = "Adopted C3 design" if adopted else "11 base features"
    assert f"{tag} · Same linear model architecture · Same continuous crew allocation problem" in texts
    assert rows == ["Validation\n2021–2022", ("Test" if adopted else "Held-out test") + "\n2023–2025"]
    footnote = texts[-1].splitlines()
    if adopted:
        assert footnote[0] == ("Squared error and SPO+ inputs in the adopted C3 design: the 11 base features, "
                               "parametric wind excess² and log routine outage q90.")
        assert footnote[1].startswith("The 2023–2025 test storms also entered the rule that adopted this design")
    else:
        assert footnote[0] == "Every forecast model here uses the 11 base features, not the adopted C3 design."
    assert footnote[-1].startswith("Both policies are scored on the same counties.")
