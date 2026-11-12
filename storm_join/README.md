# Historical county–storm join and regression baselines

Run from the project root with Python 3.13. The build streams the annual EAGLE-I files in place. The two model commands fit and evaluate their respective baselines on the resulting table.

```bash
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.build
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.regression
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.neighbor_prediction
```

## Decision and outcome

- Screen the 2015–2025 Atlantic A-decks for the contiguous U.S. The decision is the first routine NHC advisory whose 34-knot footprint covers at least 5% of a county at a forecast snapshot within 45 hours of issue. Routine issues use the nominal synoptic time plus three hours. If a special advisory superseded a routine forecast, use the original `OFCO` record. [NHC ATCF archive](https://ftp.nhc.noaa.gov/atcf/archive/) · [NHC advisory timing and horizons](https://www.nhc.noaa.gov/verification/verify2.shtml)
- At that decision, keep counties with at least 5% overlap at a 34-knot forecast snapshot through 69 hours. Construct wind footprints from quadrant radii. The 34- and 50-knot features use nominal forecast hours 12, 24, 36, 48, and 72. The 64-knot features use nominal hours 12, 24, and 36. Each area share is the maximum at a single snapshot. First overlap is the earliest qualifying snapshot time relative to issue. Maximum overlapping forecast wind is the storm's forecast maximum sustained wind at a qualifying snapshot. It represents storm intensity. The 34-knot availability count counts archived positive-radius snapshots at the common forecast horizons.
- Use 2021 county cartographic boundaries, with their generalized shoreline and legacy Connecticut FIPS. Overlap shares are approximate. The population feature uses the fixed 2010 Census count and the population–overlap interaction assumes uniform population within a county. [Census boundaries](https://www.census.gov/geographies/mapping-files/2021/geo/carto-boundary-file.html) · [Census population field documentation](https://www2.census.gov/programs-surveys/popest/technical-documentation/file-layouts/2010-2019/co-est2019-alldata.pdf)
- The target is the maximum reported EAGLE-I customer count in the 96 hours starting at issue. Counts reflect all outages reported in that window. Absent observations and blank counts remain unavailable. A recorded zero is a valid observation. Identical duplicates count once and conflicting counts invalidate the slot. [EAGLE-I release](https://doi.org/10.6084/m9.figshare.24237376)
- The landfall audit uses the first HURDAT2 landfall position within 15 km of a contiguous U.S. county. The tolerance allows for rounded coordinates and generalized boundaries. Keep offshore storms with forecast exposure. Flag decisions at or after a nearby landfall and label windows that overlap another selected storm for the same county. [NHC HURDAT2](https://www.nhc.noaa.gov/data/#hurdat)

## Regularized regression

Ridge, Lasso, and Elastic Net predict peak customer counts on the original scale. All three use the same predictors and eligible rows. The fit excludes decisions flagged at or after landfall, overlapping county–storm outcome windows, missing targets or population, and rows with under 75% of quarter-hour intervals observed. This threshold makes results conditional on reporting coverage.

Storms from 2015–2020 are used for fitting and 2021–2022 for penalty selection by storm-balanced RMSE. Each final model is refit on 2015–2022 and evaluated on 2023–2025. Each storm gets equal total weight within a split. A constant forecast using the fitted storm-weighted mean is the comparison. Negative fitted values are clipped to zero.

## Lecture 10 neighbor weights

kNN, CART, and random forest use the same features, eligibility rules, and chronological splits as regularized regression. kNN uses Euclidean distance with feature scales fitted on the fitting rows. CART and random forest fit unweighted squared-error splits. A matching row gets equal weight within a neighborhood or leaf. Forest weights average the normalized leaf weights across 300 bootstrap trees, routing the full fitting set through each tree. The point forecast is the weighted average of observed outcomes. [Bertsimas and Kallus, §2.5](https://optimization-online.org/wp-content/uploads/2015/02/4773.pdf)

Hyperparameters are selected by storm-balanced validation RMSE. The weights define a separate empirical outage distribution for each query county–storm. Effective scenario count is calculated as the reciprocal of the sum of squared weights.

## Outputs

- `results/county_storm.csv` contains one row per qualifying county and storm, including forecast features and outcome diagnostics.
- `results/storm_screen.csv` records which archived storms triggered and why other storms did not.
- `results/regression_predictions.csv` contains validation and test predictions for each model and the constant forecast.
- `results/regression_metrics.json` contains eligibility counts, tuning results, fitted equations, and errors by model and storm.
- `results/neighbor_predictions.csv` contains the neighbor-weighted point forecasts on validation and test.
- `results/neighbor_weights.csv` contains nonzero weights and historical outage outcomes keyed by split, model, query county–storm, and scenario county–storm.
- `results/neighbor_metrics.json` contains tuning results, errors by model and storm, and effective scenario counts.
