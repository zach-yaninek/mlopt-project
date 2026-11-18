# Fleet sizing from the adopted forecast

Fixed on 18 November 2026, before any run sized fleets from the adopted design. Any later change to this plan is a deviation and is reported as one.

## Question

In the rolling evaluation every storm's fleet is a share (25% in the primary setting; 10%, 50% and 100% in the fleet-size settings) of the 11-feature Ridge's forecast of the storm's total excess demand. The pre-registered candidate evaluation adopted C3 for the forecasts behind the policies but left fleet sizing on the 11-feature Ridge, because the fleet defines the decision problem (`forecast_candidates_plan.md`: "sizing fleets from a new forecast is a different problem and needs its own evaluation"). This plan is that evaluation. It asks whether sizing fleets from the adopted design's Ridge, the C3 linear design behind the rolling `ridge` plan (`candidate_fraction` in `rolling_forecasts.csv`), would serve storms better.

## Why P cannot answer it

P = (U − L)/(U − O) is measured within one decision problem: the covariate-free loss U and the perfect-foresight loss O both depend on the fleets. Two sizing rules define two problems, so their P values cannot be compared. This evaluation compares realized losses directly, storm by storm, on the same scored counties.

## What is known before the runs

From `results/candidates/report.json` (C3, rolling point forecasts): both Ridges overforecast storm totals on average, and C3 by less. Over 2018–2025 the mean log ratio of the forecast storm total to the realized total is 0.57 for C3 against 0.88 for the 11-feature Ridge, and the mean absolute log error is 1.30 against 1.54 (change −0.24 [−0.39, −0.10]). Over 2023–2025 the two are level (−0.03 [−0.15, 0.08]). A fleet of 25% of C3's forecast would therefore hold fewer crews than the current rule. When fleets bind, fewer crews mean more shortage, so comparing the losses of rules with different crew totals mixes how many crews there are with where they go.

## Design

Two variants of the rolling evaluation. Each is identical to the main run (adopted design, test seasons 2018–2025, policies, grids, selection rules, solver settings) except for how fleets are sized:

- `equal_crews` (the test): each storm's fleet is f × k × (C3 forecast of the storm's total demand). One scale k serves the whole period: k = (sum of the 11-feature Ridge's forecast totals) / (sum of C3's forecast totals) over the full rosters of all 52 test storms of 2018–2025, computed from the main run's `rolling_forecasts.csv` before the variant runs. It uses forecasts only, no outcomes. The variant's total crews over the period then equal the current rule's in every forecast-scaled setting, so only the split of crews across storms differs. k uses all seasons' forecasts at once, so it is an evaluation device, not a rule a planner could apply in season.
- `as_is` (secondary): each storm's fleet is f × (C3 forecast total), k = 1. It is reported with its change in total crews; its loss differences mix crew totals with crew placement.

Settings: the six forecast-scaled settings (`primary`, `fleet_10pct`, `fleet_50pct`, `fleet_100pct`, `ratio_2`, `ratio_9`). The three fixed-fleet settings do not depend on the forecast and are not rerun. Hyperparameters are selected as in the main run: on the previous season, under the variant's own primary-setting fleets.

## Metrics

For each variant and setting, over the scored test storms (51 for 2018–2025; also 36 for 2018–2022 and 15 for 2023–2025), each paired with the main run storm by storm, using 2,000 storm resamples (seed 0) and 95% percentile intervals:

1. Total crews: the sum of the fleets, variant against main run.
2. Perfect foresight's mean storm loss, variant minus main run. Perfect foresight sends a storm's crews to its scored counties up to their demand, so its loss is the shortage cost of the storm's demand above its fleet. With equal total crews this measures how well the fleets follow storm demand, whatever the allocation policy.
3. Each policy's mean realized storm loss, variant minus main run.
4. Storm-total forecast accuracy of both forecasts on the scored counties: mean absolute log error and mean log ratio against realized demand, and the Spearman correlation across storms between forecast and realized totals, each with the paired interval of C3 minus the 11-feature Ridge.
5. The number of storms whose fleet binds (realized demand above the fleet) under each sizing.

## Decision rule

At the primary setting of `equal_crews` over 2018–2025, C3 sizing is called better if perfect foresight's mean loss is lower with C3 fleets, with a paired 95% interval entirely below zero, and the mean losses of quantile regression, Ridge, random forest and storm scenarios are each lower in point estimate. It is called worse if perfect foresight's interval lies entirely above zero. Otherwise the evaluation finds no difference that can be told apart from zero. The other settings, the 2018–2022 and 2023–2025 periods and the `as_is` variant are reported as context and do not enter the call.

The result is reported either way. This work does not change the main pipeline's fleet sizing, which stays the problem definition until the project decides otherwise. C3 was adopted with these storms in view, so any advantage it shows here is optimistic; the 2023–2025 storms are reported separately for that reason.

## Outputs

- `results/fleet_sizing/equal_crews/` and `results/fleet_sizing/as_is/`: the rolling outputs of each variant. The main pipeline never reads them, and their summaries record the fleet sizing.
- `results/fleet_sizing/fleet_sizing.json`: k, every metric above, the decision, and provenance.
- A subsection of notebook 04 and a paragraph of `storm_join/README.md` report the result.
