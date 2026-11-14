# Historical county–storm join and regression baselines

Run from the project root with Python 3.13. The build reads compact, committed extracts under `storm_join/inputs`. The model commands fit and evaluate their baselines on the resulting table.

```bash
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.build
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.regression
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.neighbor_prediction
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.allocation_backtest
```

## Inputs and extracts

The raw EAGLE-I annual CSVs are several GB each. `extract_inputs.py` needs only the Python standard library. It streams the raw archives once and writes the files the build reads:

- `inputs/eaglei/eaglei_outages_YYYY.csv.gz` holds every quarter-hour record for each roster county, from 35 days before to 14 days after its decision.
- `inputs/eaglei/county_day_YYYY.csv.gz` gives nationwide record counts and daily maxima for every county and day with a record.
- `inputs/eaglei/aux/` holds small auxiliary files from the EAGLE-I release, such as modeled customer counts.
- `inputs/atcf/` holds the official-forecast lines of each A-deck.
- `inputs/eaglei/MANIFEST.json` records sources, parameters, row counts, and checksums.

```bash
python storm_join/extract_inputs.py --outage-dir outage_data --atcf-dir nhc_data/atcf
```

The extract follows the forecast rosters in `results/county_storm.csv`. Rosters depend only on the A-decks, so steps 1–3 below leave them unchanged. The build checks every requested county-day against the nationwide summary and stops if the extract does not cover the current roster.

## Decision and outcome

- Screen the 2015–2025 Atlantic A-decks for the contiguous U.S. The decision is the first routine NHC advisory whose 34-knot footprint covers at least 5% of a county at a forecast snapshot within 45 hours of issue. Routine issues use the nominal synoptic time plus three hours. If a special advisory superseded a routine forecast, use the original `OFCO` record. [NHC ATCF archive](https://ftp.nhc.noaa.gov/atcf/archive/) · [NHC advisory timing and horizons](https://www.nhc.noaa.gov/verification/verify2.shtml)
- At that decision, keep counties with at least 5% overlap at a 34-knot forecast snapshot through 69 hours.
- Wind features use footprints built from quadrant radii at nominal forecast hours 12, 24, 36, 48, and 72, for 34 and 50 knots. Each area share is the maximum at a single snapshot, and first overlap is the earliest qualifying snapshot relative to issue. Maximum overlapping forecast wind is the storm's forecast maximum sustained wind at a qualifying snapshot.
- Track features use only the frozen advisory. Official positions from forecast hour 3 (issue) to the last published hour are interpolated hourly. For each county they give the closest approach of the forecast center (zero once it is inside), the hours from issue to that approach, the forecast intensity then, and the forward speed of the official segment containing it. NHC published 120-hour tracks in every season.
- The 64-knot overlap is no longer a feature: radii out to 36 hours never reached a county at the decision, so it was zero in every row.
- Use 2021 county cartographic boundaries, with their generalized shoreline and legacy Connecticut FIPS. Overlap shares are approximate. [Census boundaries](https://www.census.gov/geographies/mapping-files/2021/geo/carto-boundary-file.html)
- Customers served are EAGLE-I modeled customer counts from the release's auxiliary file when present. Otherwise they are the largest `total_customers` the 2024–2025 files report. Any remaining county uses its 2010 Census population times the median customers-per-person ratio. `customers_source` records which applies. [Census population field documentation](https://www2.census.gov/programs-surveys/popest/technical-documentation/file-layouts/2010-2019/co-est2019-alldata.pdf)
- EAGLE-I writes a record when a county reports customers out: the 2015–2021 files contain no explicit zeros. An absent quarter-hour therefore counts as zero customers out for a county EAGLE-I tracks. A county is tracked if it has any EAGLE-I record in the 365 days before the decision date, which uses no information from the storm itself. Blank counts stay unknown, identical duplicates count once, and conflicting counts invalidate the slot. Untracked counties have no label. [EAGLE-I release](https://doi.org/10.6084/m9.figshare.24237376)
- Each outcome window starts at issue. It ends 72 hours after the county's last exposure to the HURDAT2 best track, and lasts at least 96 and at most 240 hours. Exposure means the interpolated 34-knot footprint covers part of the county or the center passes within 100 km. The best track only bounds the outcome. It is never a predictor.
- The pre-storm baseline is the median of the 7 days of slots nearest before issue within the prior 28 days, skipping time inside other selected storms' windows for the county. At least 2 days of slots are required. The target `peak_excess_customers_out` is the window's peak minus that baseline, floored at zero.
- The landfall audit uses the first HURDAT2 landfall position within 15 km of a contiguous U.S. county. The tolerance allows for rounded coordinates and generalized boundaries. Keep offshore storms with forecast exposure. Flag decisions at or after a nearby landfall and label windows that overlap another selected storm for the same county. [NHC HURDAT2](https://www.nhc.noaa.gov/data/#hurdat)

## Regularized regression

Ridge, Lasso, and Elastic Net predict the fraction of customers out: the excess peak divided by customers served, capped at one. Forecasts in customers multiply the predicted fraction by the county's customers served. All three use the same predictors and eligible rows.

The fit excludes:
- decisions flagged at or after landfall
- overlapping county–storm outcome windows
- untracked counties
- outcomes made unknown by blank or conflicting counts
- counties without two clean baseline days
- counties without customers served

Storms from 2015–2020 are used for fitting, and 2021–2022 for penalty selection by storm-balanced RMSE of the fraction. Each final model is refit on 2015–2022 and evaluated on 2023–2025. Each storm gets equal total weight within a split. The comparison is a constant forecast of the fitted storm-weighted mean fraction. Predicted fractions are clipped to [0, 1]. Errors are reported in customers and, under `fraction`, as fractions.

## Lecture 10 neighbor weights

kNN, CART, and random forest use the same features, eligibility rules, and chronological splits as regularized regression. kNN uses Euclidean distance with feature scales fitted on the fitting rows. CART and random forest fit unweighted squared-error splits on the fraction of customers out. A matching row gets equal weight within a neighborhood or leaf. Forest weights average the normalized leaf weights across 300 bootstrap trees, routing the full fitting set through each tree. [Bertsimas and Kallus, §2.5](https://optimization-online.org/wp-content/uploads/2015/02/4773.pdf)

Each scenario is a neighbor's fraction of customers out times the query county's customers served. The point forecast is the weighted average of those scenarios. Hyperparameters are selected by storm-balanced validation RMSE of the fraction. Effective scenario count is the reciprocal of the sum of squared weights.

## Crew allocation

The allocation backtest solves each storm's expected shortage and idle loss under the 25-crew fleet. The default solver is exact for this separable problem: it fills each county's most negative expected-loss slopes first. Among tied slopes, the county with the larger expected demand goes first. `--solver julia` solves the same LPs with JuMP and Gurobi. The unconditional benchmark applies the pooled storm-balanced distribution of fractions to every county, scaled by its customers served.

## Outputs

- `results/county_storm.csv` has one row per qualifying county and storm. It includes forecast features, outcome-window bounds and rules, the tracking flag, baseline, peak, excess peak, and outcome diagnostics.
- `results/storm_screen.csv` records which archived storms triggered and why other storms did not.
- `results/regression_predictions.csv` contains validation and test predictions for each model and the constant forecast, as fractions and in customers.
- `results/regression_metrics.json` contains eligibility counts, tuning results, fitted equations, and errors by model and storm.
- `results/neighbor_predictions.csv` contains the neighbor-weighted point forecasts on validation and test.
- `results/neighbor_weights.csv` contains nonzero weights, each scenario's fraction, and its outcome rescaled to the query county, keyed by split, model, query county–storm, and scenario county–storm.
- `results/neighbor_metrics.json` contains tuning results, errors by model and storm, and effective scenario counts.

## Tests

```bash
PYTHONPATH=. uv run --python 3.13 --with-requirements storm_join/requirements.txt --with scipy --with pytest python -m pytest tests -q
```

The SPO+ smoke tests also need `--with torch==2.9.1 --with pyepo==1.0.2 --with numba`.
