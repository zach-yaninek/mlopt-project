# Historical county–storm join and regression baselines

Run from the project root with Python 3.13. The build reads compact, committed extracts under `storm_join/inputs`. The model commands fit and evaluate their baselines on the resulting table.

```bash
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.build
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.regression
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.neighbor_prediction
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.allocation_backtest
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.rolling_evaluation
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_rolling
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.rolling_robustness --refit
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_rolling_robustness
```

The model commands above (`regression`, `neighbor_prediction`, `allocation_backtest`, `rolling_evaluation` and the refits of `rolling_robustness --refit`) use the adopted forecast design, candidate C3 of the [pre-registered evaluation](#pre-registered-forecast-candidates) (`ADOPTED_CANDIDATE` in `regression.py`): its linear and neighbor columns, read from the committed `results/candidate_features.csv`, enter every forecast behind the allocation policies, while every fleet is still sized by the 11-feature Ridge. They never read `results/candidates/`. `--original` runs the pre-adoption 11-feature design instead; it needs its own `--output-dir`, since `storm_join/results` holds the adopted design's outputs.

The other charts and the secondary SPO+ experiments follow. The continuous SPO+ experiment takes about an hour. The committed charts use the Inter font, which this environment's matplotlib configuration sets; elsewhere matplotlib falls back to its default font, so regenerated charts differ in typeface, not content.

```bash
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_results
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_feature_correlations
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_tree_diagnostics
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_allocation_example
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_prescriptiveness
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with torch==2.9.1 --with pyepo==1.0.2 --with numba python -m storm_join.spo_plus
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with torch==2.9.1 --with pyepo==1.0.2 --with numba python -m storm_join.spo_continuous
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_prescriptiveness --input storm_join/results/spo_plus_summary.json --output storm_join/results/plots/09_spo_plus_comparison.png
uv run --python 3.13 --with-requirements storm_join/requirements.txt --with matplotlib==3.10.7 python -m storm_join.plot_spo_training_comparison
```

## Inputs and extracts

The raw EAGLE-I annual CSVs are up to 1.5 GB each, too large for GitHub. `extract_inputs.py` needs only the Python standard library, on Python 3.9 or newer, and gives byte-identical output on every version from 3.9 to 3.14. It streams the raw archives once and writes the files the build reads:

- `inputs/eaglei/eaglei_outages_YYYY.csv.gz` holds every quarter-hour record in the YYYY file for each roster county, from 35 days before to 14 days after its decision. A record dated in the neighboring year stays with its file, and the build routes it by its own timestamp.
- `inputs/eaglei/county_day_YYYY.csv.gz` gives nationwide record counts and daily maxima for every county and day with a record.
- `inputs/eaglei/coverage_YYYY.csv.gz` counts records nationwide in each quarter hour. It shows collection gaps and where the data ends.
- `inputs/eaglei/aux/` holds small data files from the EAGLE-I release (CSV, text, JSON and R files), such as modeled customer counts. Other files in the outage folder are left out, and a general folder such as Downloads, Desktop or Documents is refused as `--outage-dir`, so personal files never reach a commit.
- `inputs/atcf/` holds the official-forecast lines of each A-deck. The build reads the raw A-decks in `nhc_data/atcf` when this folder is absent, so only `inputs/eaglei/` has to be committed once those are in the repository.
- `inputs/eaglei/MANIFEST.json` records sources, parameters, row counts, each file's time range, anomaly counts with examples, and checksums.

```bash
python3 storm_join/extract_inputs.py --outage-dir outage_data --atcf-dir nhc_data/atcf
```

On a Mac the command is `python3`; `python` does not exist. If macOS asks to install the command line developer tools, accept and rerun. To find the outage folder's path, type the command up to `--outage-dir ` and drag the folder from Finder into Terminal. Avoid a quoted `~`, which the shell does not expand; the extractor expands it anyway. A full extract streams about 12 GB, so prefix the command with `caffeinate -i` to keep the Mac awake. It warns when an annual file ends before its year does, which usually means a download was cut short.

A line whose FIPS code, field count, or timestamp cannot be parsed stops the extractor, because its records would otherwise read as zero customers out. `--max-malformed N` accepts a known number of junk lines. Counts that are not nonnegative integers and timestamps off the quarter-hour grid are reported and later treated as unknown.

The extract follows the forecast rosters in `results/roster.csv`, which the build writes before it reads any outage data, or in `results/county_storm.csv` before the first build. Rosters depend only on the A-decks. The build checks every requested county-day against the nationwide summary and stops if the extract does not cover the current roster.

## Decision and outcome

- Screen the 2015–2025 Atlantic A-decks for the contiguous U.S. The decision is the first routine NHC advisory whose 34-knot footprint covers at least 5% of a county at a forecast snapshot within 45 hours of issue. Routine issues use the nominal synoptic time plus three hours. If a special advisory superseded a routine forecast, use the original `OFCO` record. [NHC ATCF archive](https://ftp.nhc.noaa.gov/atcf/archive/) · [NHC advisory timing and horizons](https://www.nhc.noaa.gov/verification/verify2.shtml)
- At that decision, keep counties with at least 5% overlap at a 34-knot forecast snapshot through 69 hours.
- Wind features use footprints built from quadrant radii at nominal forecast hours 12, 24, 36, 48, and 72, for 34 and 50 knots. Each area share is the maximum at a single snapshot, and first overlap is the earliest qualifying snapshot relative to issue. Maximum overlapping forecast wind is the storm's forecast maximum sustained wind at a qualifying snapshot.
- Track features use only the frozen advisory. Official positions from forecast hour 3 (issue) to the last published hour are interpolated hourly. For each county they give the closest approach of the forecast center (zero once it is inside), the hours from issue to that approach, the forecast intensity then, and the forward speed of the official segment containing it. NHC published 120-hour tracks in every season. Many A-decks also hold official positions at 144 and 168 hours that NHC never published, so the track stops at forecast hour 120, 117 hours after issue.
- The 64-knot overlap is no longer a feature: radii out to 36 hours never reached a county at the decision, so it was zero in every row.
- Use 2021 county cartographic boundaries, with their generalized shoreline and legacy Connecticut FIPS. Overlap shares are approximate. [Census boundaries](https://www.census.gov/geographies/mapping-files/2021/geo/carto-boundary-file.html)
- Customers served come from three estimates of the same customers: the EAGLE-I modeled customer count in the release's auxiliary file (`MCC.csv` when several files qualify), the largest positive `total_customers` the 2024–2025 files report (the 2025 file has no such column), and the 2010 Census population times the median customers per person of the counties whose two counts agree within 25% (0.543 here). Each count has gross errors in both directions. The modeled count gives New Hanover, NC, 2,544 customers and Wake, NC, 46,622, and it falls below EAGLE-I's own 2024 total in more than half of all roster counties. The 2024 totals give Pender, NC, 281,637 customers for 52,217 residents and Horry, SC, 636,919, apparently crediting a multi-county utility's whole base to each county, while the 2024 total for Harris, TX, sits below its own Beryl peak. A county therefore takes the median of its three estimates, which no single gross error can move far. With one count besides the population estimate, the count stands unless it lies outside a factor of 3 of that estimate. The build stops if a file lists a county twice with different counts or the median ratio falls outside 0.2–1.2. `customers_source` records which estimate applies. Most of these counts were measured after the storms they serve, so for earlier seasons they stand in for the customer count a utility knows at the decision; they carry no outcome information. [Census population field documentation](https://www2.census.gov/programs-surveys/popest/technical-documentation/file-layouts/2010-2019/co-est2019-alldata.pdf)
- EAGLE-I writes a record when a county reports customers out: the 2015–2021 files contain no explicit zeros. An absent quarter-hour therefore counts as zero customers out for a county EAGLE-I tracks. A county is tracked if it has an EAGLE-I record in the 28 days before the decision date, which uses no information from the storm itself and drops counties whose coverage lapsed. `prior_record_days` counts record days over the previous 365 days, or since the data begin (`tracking_lookback_days`). Untracked counties have no label. [EAGLE-I release](https://doi.org/10.6084/m9.figshare.24237376)
- A quarter hour in which reporting collapsed nationwide, with no record anywhere or under a fifth of the median count over the previous 7 days, is a collection gap. The trailing reference keeps a collapse lasting days from setting its own baseline. Gaps, the time after the data end, blank or invalid counts, timestamps off the quarter-hour grid, and conflicting duplicates are unknown, not zero. Identical duplicates count once.
- A county's own feed can fail. A silence is a run of absent quarter hours, joined across collection gaps and counted from its start even if that was before the decision. `feed_gap` withholds the label when:
  - unknown slots exceed a quarter of the window (`unknown_share`);
  - no record reports a positive count but some counts are blank or conflicting (`unknown_counts_only`);
  - unknown slots run where they could hide much of the peak: for a day or more, for 12 hours or more next to a count of at least a tenth of the window's largest reported count, or for 6 hours or more next to a count above all of them (`unknown_run_during_outage`). A known stretch of up to 2 hours that is shorter than the unknown time on both sides does not split a run, and a run's length is the unknown time it holds, so one surviving count cannot reset a run while scattered blank slots stay apart;
  - the window has no records and its silence outlasts every quiet spell that ended in the 28 days before it (`no_window_records`);
  - a silence of at least 12 hours inside the window begins right after at least 1,000 customers out, or after at least 100 when the feed later returns and the silence outlasts every earlier quiet spell (`absent_run_after_outage`);
  - the window ends in a silence of at least 12 hours that outlasts every earlier quiet spell (`silent_until_window_end`).

  A run of 6 to 12 hours next to a count of at least half the window's largest keeps that largest count as a lower-bound label, flagged `peak_censored`; other runs that withhold nothing are ignored. The tiers come from placing virtual unobserved runs at every position of 807 clean windows and measuring how often the recorded peak stays exact, by run length and by border share, the larger neighboring count over the window's largest. `python -m storm_join.label_audit` reproduces the rates and writes `results/label_audit.json`. Each tier is quoted at its boundary, the longest runs that keep a label and the shortest that withhold one, and at the 6¼ hours of the Florence gap:
  - Ignored. A run of up to 11¾ hours bordered by counts under half the peak leaves the recorded peak exact in 90–97% of placements, and one of up to 23¾ hours bordered by counts under a tenth of it in 89–92%.
  - Lower bound. Next to counts of at least half the peak, 6¼ hours leaves the peak exact in 67–92% of placements, at 94–98% of the true peak on average; 11¾ hours leaves it exact in 53–85%, at 88–95% on average.
  - Withheld. Twelve hours next to counts of at least a tenth of the peak leaves it exact in only 53–91% of placements, and a day in 37–80%, or 89–92% between zeros and small counts, which still allows a whole outage to hide.

  The cut points sit on a continuous decline, so the rates just inside and just outside a boundary are close. The pooled rates lean on storms with many windows; weighting storms equally lowers the 6¼-hour lower-bound rates to 57–79%.

  A nationwide collection gap of 6¼ hours, from 21:45 UTC on 14 September 2018, falls during Florence's height and accounts for every lower-bound label: 35 Florence rows, holding 97.5% of the storm's largest reported counts. Withholding them would leave Florence represented only by its least-affected counties. On Florence's own observed slots, a hidden 6¼-hour stretch next to counts of at least half the peak leaves the recorded peak exact more often than in the clean sample (99.5%, 98.0% and 82.2% across the three near-peak bands, against 91.6%, 88.7% and 67.2%), so the clean-sample rates are conservative for these rows.

  The models use the lower bounds. As a sensitivity check, export `STORM_JOIN_EXCLUDE_CENSORED=1` before running the model commands (`regression`, `neighbor_prediction`, `allocation_backtest`, `rolling_evaluation`, `spo_plus` and `spo_continuous`) and pass each an `--output-dir`; they refuse to overwrite `storm_join/results`. The switch drops lower-bound rows from every fitting set (reason `censored_peak`) and never from scoring: the rolling evaluation still scores them when it tunes and tests, and the fixed split keeps them in its test seasons. The fixed split's 2021–2022 rows are also refit rows, so the switch would drop them there, but none is a lower bound. Each storm is therefore scored on the same counties and realized demand as in the main run. A fixed fleet is unchanged; a fleet scaled to the Ridge forecast follows the refit forecast. The saved run in `results/sensitivity_censored` repeats the rolling evaluation's primary setting only. The value is read once when Python starts, and a value left exported applies to every later run. The rolling summary records it under `eligibility`, and the split audits count `censored_peak` rows.

  Restoration brings counts down gradually, so a large count that vanishes at once means the feed stopped, and a county silent for longer than ever before has more likely lost its feed than all its outages. These rules also withhold some genuinely quiet windows; the build prints withheld rows by window rule. Utility-level gaps inside a county that keeps reporting cannot be detected in county totals.
- Each outcome window starts at issue. It ends 72 hours after the county's last exposure to the HURDAT2 best track, and lasts at least 96 and at most 240 hours. Exposure means the interpolated 34-knot footprint covers part of the county or the center passes within 100 km. The best track only bounds the outcome. It is never a predictor. Storms missing from HURDAT2, such as potential cyclones that never formed, use 96 hours (`no_best_track_96h`).
- Every 2015–2025 HURDAT2 storm is checked against every roster county. A row overlaps another storm, and is excluded, when another storm's roster window for the county shares time with its window, or when another storm's strong contact with the county, from first to 72 hours after last, does. Strong contact means the 34-knot footprint covers part of the county or the center passes within 100 km while the storm has at least 34 knots, so a weak remnant low passing nearby does not exclude a row. `overlapping_storms` names them.
- The background peak is what the county's ordinary outages reach over a period as long as the window. Each of the 28 days before issue gives a daily maximum; treating them as independent draws, the median of the largest of D draws is the 0.5^(1/D) quantile of the daily maxima, where D is the window length in days. Days skip time inside other storms' outcome windows and exposure periods, and the storm's own exposure before issue. Another storm's period runs from its first contact to 72 hours after its last, or to 14 days after when a hurricane's 34-knot footprint covered the county, since restoration can outlast three days. It continues until the county's largest daily count is back within its pre-storm range, at most the 0.9 quantile of its daily maxima over the 28 days before the storm's first contact, though never past 60 days after its last contact. Laura left more than 10,000 Calcasieu Parish customers out for over three weeks; its exclusion now ends on 29 September 2020, the first day the parish's largest count (1,819) was back within its August range (at most 1,962). With a fixed 14-day skip, Delta's background there was 78,377 customers and its excess only 7,289. At least 7 days with half their slots clean are required. A longer window therefore subtracts a higher background, so the excess does not grow with window length on quiet days. The target `peak_excess_customers_out` is the window's peak minus the background peak, floored at zero. Where utility reports overlap, EAGLE-I counts can exceed a county's customers, so every model and policy is scored on the excess capped at customers served, the count that a fraction capped at one implies. The 7-day median is kept as `baseline_median_customers_out` for reference.
- The landfall audit uses the first HURDAT2 landfall position within 15 km of a contiguous U.S. county. The tolerance allows for rounded coordinates and generalized boundaries. Keep offshore storms with forecast exposure. Flag decisions at or after a nearby landfall. [NHC HURDAT2](https://www.nhc.noaa.gov/data/#hurdat)

## Regularized regression

Ridge, Lasso, and Elastic Net predict the fraction of customers out: the excess peak divided by customers served, capped at one. Forecasts in customers multiply the predicted fraction by the county's customers served. All three use the same predictors and eligible rows.

The fit excludes, in this order:
- decisions flagged at or after landfall
- windows overlapping another storm for the county
- untracked counties
- feed gaps
- lower-bound (censored) peaks, from fitting only and only when `STORM_JOIN_EXCLUDE_CENSORED=1`
- outcomes made unknown otherwise
- counties without 7 clean background days
- counties without a positive count of customers served

Storms from 2015–2020 are used for fitting, and 2021–2022 for penalty selection by storm-balanced RMSE in customers out, the scale of the reported errors and of crew demand. The fraction-scale RMSE of every candidate is recorded alongside. Each final model is refit on 2015–2022 and evaluated on 2023–2025. Each storm gets equal total weight within a split. The comparison is a constant fraction, the fitted storm-weighted mean, times each county's customers served. Predicted fractions are clipped to [0, 1]. Errors are reported in customers and, under `fraction`, as fractions. `capped_fraction_rows` counts rows whose excess exceeds customers served.

## Lecture 10 neighbor weights

kNN, CART, and random forest use the same features, eligibility rules, and chronological splits as regularized regression. kNN uses Euclidean distance with feature scales fitted on the fitting rows. CART and random forest fit unweighted squared-error splits on the fraction of customers out. A matching row gets equal weight within a neighborhood or leaf. Forest weights average the normalized leaf weights across 300 bootstrap trees, routing the full fitting set through each tree. [Bertsimas and Kallus, §2.5](https://optimization-online.org/wp-content/uploads/2015/02/4773.pdf)

Each scenario is a neighbor's fraction of customers out times the query county's customers served. The point forecast is the weighted average of those scenarios. Hyperparameters are selected by storm-balanced validation RMSE in customers out. In every model, ties go to the first candidate in grid order; CART settings whose leaf-size limit does not bind grow the same tree on the selection fit, though not always on the refit. Effective scenario count is the reciprocal of the sum of squared weights.

## Crew allocation

The allocation backtest solves each storm's expected shortage and idle loss under the 25-crew fleet. The default solver is exact for this separable problem: it fills each county's most negative expected-loss slopes first, and segments with equal slopes share the remaining fleet in proportion to their lengths, so tied counties are treated alike regardless of roster order. `--solver julia` solves the same LPs with JuMP and Gurobi and may return a different optimal plan on tied problems.

The coefficient of prescriptiveness P is measured against the covariate-free policy of Bertsimas and Kallus: every county receives the same pooled, storm-balanced distribution of excess demand in crews. A size-only policy, which scales the pooled distribution of fractions out by each county's customers served, appears as a policy of its own, so its P shows what county size alone is worth and the forecast models' P above it shows what the forecasts add. Both SPO+ experiments use the same two benchmarks. The grid SPO+ model starts exactly at the covariate-free policy, so it scores P = 0 before training. The continuous models start from the same cost profile, but their oracle can split tied crews differently from the proportional benchmark, so their starting P is close to zero but not exact.

SPO+ is a secondary result. Both SPO+ experiments compare loss functions on the 11 base features, which adopting C3 does not change. For this 4:1 shortage-to-idle loss it is not Fisher-consistent: with unlimited data it takes a crew block when shortage is more likely than not, the median rule, rather than at the 80% critical fractile, and with a binding fleet its population minimizers tie likely-short counties. Squared error on the cost curves is consistent, so the grid experiment fits a storm-weighted least-squares model of the same 100 marginal costs on the same features (`least_squares`). Grid SPO+ settings are fixed in advance, Adam at 0.003 without an L2 penalty, and training stops when the best surrogate of the last 30 steps improves by under 0.1%. Validation losses at 50, 100, 200, and 400 steps are reported, not selected from. The continuous experiment uses learning rates of 1e-4 and 3e-4, matched to its 1/100 label scale, and selects only among checkpoints whose surrogate fell below its starting value. Both report P separately for storms where the fleet binds and where it is slack.

## Rolling-origin evaluation

`rolling_evaluation.py` answers the proposal's question, comparing expected-loss, tail-risk, and robust allocation, with a protocol fixed before results were seen.

- Each test season from 2018 to 2025 is scored once, with every model fitted on all earlier seasons. Hyperparameters are chosen on the season just before it, using models fitted on the seasons before that, under the primary setting. This scores 51 storms instead of the fixed split's 15.
- The primary setting sizes each storm's fleet at 25% of its decision-time demand forecast, the Ridge forecast of fractions out times customers served, with shortage cost 4, idle cost 1, and 1,000 customers per crew. One-at-a-time sensitivities use fleets of 10%, 50%, and 100% of the forecast, shortage-to-idle ratios of 2 and 9, and the fixed 25-crew fleet at 500, 1,000, and 2,000 customers per crew. With a fleet scaled to the forecast, customers per crew only rescales every loss, so it is varied with the fixed fleet alone. Each setting reports the unconditional-to-perfect-foresight gap and how scarce the fleet is.
- Joint scenarios come from whole historical storms (`joint_scenarios.py`). Each fitting storm is one scenario: a query county takes the fraction out of its nearest county in that storm, in forecast features standardized on the fitting rows, times its own customers served. Every earlier storm is kept, weighted by a Gaussian kernel in its mean matched distance; the bandwidth (equal weights, or 2, 1, or 0.5 times the median distance) is a hyperparameter, with ties going to the smoother choice. Keeping every storm gives CVaR enough scenarios to tell its levels apart; `rolling_storms.csv` records each storm's effective number of scenarios and largest scenario probability.
- Policies: the covariate-free unconditional policy (P = 0); county size only; the practitioner rule, which splits the fleet by customers served times forecast 34-knot overlap; the Ridge point forecast and linear quantile regression at the critical fractile, each scaled down in proportion when it exceeds the fleet (`baselines.py`); expected-loss allocation over kNN, CART, and random-forest neighbor weights and over the joint storm scenarios; minimum-CVaR allocation of the storm's total loss at 80%, 90%, and 95%; and the Bertsimas–Sim budgeted robust allocation around each county's scenario mean and 90th percentile, with its budget of uncertainty chosen on validation (`risk_allocation.py`).
- When the fleet is scarce, the CVaR and robust programs have many optimal plans, and the solver would return an arbitrary one. A risk plan is therefore replaced by the joint-scenario expected-loss plan whenever that plan is optimal for the risk objective too; the summary reports how often this happens per setting and policy.
- The primary setting also traces the mean–CVaR frontier at 90%, minimizing (1 − w)·mean + w·CVaR for w from 0 to 1, and solves whole-crew versions of the expected-loss and CVaR allocations, recording solver times. Whole-crew plans get the fleet rounded down, so they are compared with continuous plans at that same fleet, and the cost of rounding down is reported separately.
- Whole-crew expected-loss plans come from an exact greedy, and whole-crew robust plans from an exact search over the robust program's threshold, which is a finite set for whole crews. Whole-crew CVaR plans are mixed-integer programs solved by HiGHS to a 0.01% relative gap within 60 seconds per storm. At full CVaR weight a second program picks, among plans with the least CVaR, the one with the least expected loss. A solve stopped at the time limit returns its best plan, and the summary counts such storms.
- Losses count scored counties; crews sent to unscored counties are reported as a share. P uses each setting's mean storm losses. Intervals resample whole test storms, paired across policies. The tail metric is the mean loss of the costliest 20% of test storms, with paired intervals against the unconditional policy. With a scarce fleet much of that tail is shortage no plan avoids, so the same tail is also reported for regret, the loss above perfect foresight. Seasons that cannot be scored, for lack of storms or of an earlier season to choose settings on, are listed with the reason.

## Robustness of the rolling results

`rolling_robustness.py` asks how much the rolling results rest on a few storms, using the per-storm losses the rolling evaluation saved. It drops each scored storm from scoring in turn and recomputes every policy's P, in every setting. It then drops the storms with the largest shares of the covariate-free-to-perfect-foresight gap one at a time and together, with paired storm-resampled intervals. With `--refit` it reruns the rolling evaluation, primary setting only, on the table without each of the three largest, so later seasons' models never see them either; the runs are saved under `results/leave_out/<storm>/` and read back on later runs, which takes a few minutes each. The refits use the adopted design, or the original one with `--original`, and must match the design the main run records; a saved refit of another design is refused.

P pools absolute losses, so a storm counts by its size. The module also reports a storm-normalized P, P_w = Σ w_s (L0_s − L_s) / Σ w_s (L0_s − L*_s), with two weights: the reciprocal of each storm's covariate-free loss, and the reciprocal of its scale, the larger of its fleet and its realized demand. Any policy's loss is at most shortage times demand plus idle times fleet, so the scale bounds every normalized loss; the covariate-free loss does not, and a storm where that policy happened to lose almost nothing can dominate the first version. It adds the median of each storm's own P and every policy's wins, ties and losses against the covariate-free policy, split by whether the fleet binds.

## Pre-registered forecast candidates

`forecast_candidates_plan.md` renders `forecast_candidates_plan.json`, which fixed five forecast candidates, the evaluation protocol and the adoption rule before any candidate was scored on 2023–2025, the unseen holdout; its clarifications follow the plan. A later change is reported as a deviation.

- C1 (PW): the parametric peak county wind of the decision advisory, `pw_peak_kt`. Linear models (Ridge, Lasso, Elastic Net, the rolling `ridge` and `quantile` policies) get max(PW − 34, 0)² / 100 as a 12th column; kNN, CART, the random forest and the joint scenarios get PW itself.
- C2 (HX): the 0.9 quantile of the county's daily largest customers out, as a fraction of customers served, over the 365 days that end 4 days before the decision, entering every forecast model as log10(min(q, 1) + 10⁻⁴). A row without a valid day takes the storm-weighted median of the fitting rows; no 2015–2025 row needs it.
- C3: C1 and C2 together.
- C4 (LOG1P): Ridge on ln(1 + capped excess customers out), alpha 0.001, with a smearing back-transform, for the point rule (the rolling `ridge` policy) only.
- C5: C4 with the HX column.

Every fleet is still sized by the 11-feature Ridge, and the unconditional, size_only, practitioner and oracle policies never change. `candidate_features.py` computes PW and HX for every roster row from decision-time inputs only; its output, `results/candidate_features.csv`, is committed.

```bash
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.candidate_features
```

First rerun the original 11-feature models, with no candidate, into `results/candidates/baseline`; every candidate run is paired with this run, and the neighbor weights are skipped there. After adoption the model commands default to the C3 design, so these commands pass `--original` to rerun the design the candidates were compared against:

```bash
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.rolling_evaluation --original --output-dir storm_join/results/candidates/baseline
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.regression --original --output-dir storm_join/results/candidates/baseline
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.neighbor_prediction --original --output-dir storm_join/results/candidates/baseline --skip-weights
```

Then run each candidate; its outputs go to `results/candidates/<ID>`. A candidate is defined relative to the original design, so `--candidate` needs no `--original`. C4 and C5 change nothing in the neighbor models, so `neighbor_prediction` runs for C1–C3 only. A rolling run takes about 5 minutes and a fixed-split run 1–2 minutes.

```bash
for id in C1 C2 C3 C4 C5; do
  uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.rolling_evaluation --candidate $id
  uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.regression --candidate $id
done
for id in C1 C2 C3; do
  uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.neighbor_prediction --candidate $id
done
uv run --python 3.13 --with-requirements storm_join/requirements.txt python -m storm_join.candidate_report
```

- Candidate runs never write into `storm_join/results` itself, and a no-candidate run inside `results/candidates` must use `results/candidates/baseline` and the original design (`--original`); the adopted default is refused there. Runs under `results/candidates` skip the 51 MB `neighbor_weights.csv`.
- Every rolling run also writes `rolling_forecasts.csv`, each roster county's label and its forecasts (the Ridge that sizes the fleets, the forecast behind the `ridge` plan and the random forest's), and `rolling_reference_crews.csv`, the unconditional, size_only and practitioner crews of every setting.
- Before writing anything, a candidate's rolling run checks against the baseline (`--baseline-dir`, default `results/candidates/baseline`) that each storm's fleet, scored counties, realized demand and oracle loss, and the three reference plans county by county, are the same within 1e-9 in every setting.
- Candidate runs, and the no-candidate runs under `results/candidates`, record the commit and the SHA-256 of `county_storm.csv` and `candidate_features.csv` (`provenance` in the summary or metrics).
- `candidate_report.py` checks every run against the baseline and the inputs it reads, computes the protocol's paired statistics with 2,000 storm resamples per setting and period shared by every candidate, and applies the adoption rule mechanically: Paths A and B, guardrails G1–G3, Holm's 'confirmed' label across the five candidates, the 'forecast improvement, decision-neutral' label, and the combination of adopted candidates. A run whose recorded county table, or the features it read, differ from the files the report reads is refused; runs at another commit or with uncommitted code are listed as deviations, and missing fixed-split runs as warnings. A missing candidate is reported as missing, with a Holm p-value of 1. Where the plan left a choice open, the reading is saved under `interpretations` in `report.json`.

## Outputs

The outputs of `regression`, `neighbor_prediction`, `allocation_backtest`, `rolling_evaluation` and `rolling_robustness` in `storm_join/results` come from the adopted C3 design; the SPO+ outputs stay on the 11 base features. The JSON summaries of the first four, and of each refit in `leave_out/`, record the design under `design`: the candidate and its label ('adopted, not confirmed'), its linear and neighbor columns, the fill values and how many rows took them, and that every fleet is sized by the 11-feature Ridge. They also record `provenance`: the commit, any uncommitted `storm_join` files, and the SHA-256 of `county_storm.csv` and `candidate_features.csv`. `rolling_robustness.json` repeats the main run's `design`. A summary without `design` comes from the original design (`--original`) or predates the adoption.

- `results/roster.csv` lists each storm's decision and roster counties; the extractor reads it.
- `results/county_storm.csv` has one row per qualifying county and storm. It includes forecast features, outcome-window bounds and rules, overlapping storms, the tracking flags, feed-gap reason, the `peak_censored` flag (1 for a lower-bound peak, blank for untracked counties), background peak, peak, excess peak, and outcome diagnostics.
- `results/storm_screen.csv` records which archived storms triggered and why other storms did not.
- `results/regression_predictions.csv` contains validation and test predictions for each model and the constant fraction, as fractions and as excess customers out.
- `results/regression_metrics.json` contains eligibility counts, tuning results, fitted equations, and errors by model and storm, with the feature names of the linear design, `design` and `provenance`.
- `results/neighbor_predictions.csv` contains the neighbor-weighted point forecasts on validation and test.
- `results/neighbor_weights.csv` contains nonzero weights, each scenario's fraction, and its outcome rescaled to the query county, keyed by split, model, query county–storm, and scenario county–storm.
- `results/neighbor_metrics.json` contains tuning results, errors by model and storm, and effective scenario counts, with the feature names of the neighbor design, `design` and `provenance`.
- `results/expected_allocation_summary.json` holds the fixed-split backtest's assumptions, benchmarks and each policy's selected parameters and P, with `design` and `provenance`; `expected_allocation_validation.csv` scores every neighbor grid point on validation, `expected_allocation_storms.csv` every policy's loss by storm, and `expected_allocation_counties.csv` the test forecasts and crews by county.
- `results/rolling_summary.json` records the protocol, each season's selected hyperparameters, and per setting the mean loss, P, and tail loss of every policy with storm-resampled intervals, plus the frontier and whole-crew summaries, `design` and `provenance`. Each season's `ridge` alpha belongs to the 11-feature Ridge that sizes the fleets, and `ridge_candidate` to the adopted design's Ridge behind the `ridge` plan.
- `results/rolling_storms.csv` has each test storm's fleet, realized demand, oracle loss, and every policy's loss and unscored crew share, per setting; `rolling_counties.csv` has the primary setting's crews by county; `rolling_frontier.csv` and `rolling_integer.csv` hold the frontier points and whole-crew comparisons by storm; `rolling_forecasts.csv` has each roster county's label and forecasts (`current_fraction`, the 11-feature Ridge that sizes the fleets; `candidate_fraction`, the adopted Ridge behind the `ridge` plan; `rf_fraction`, the random forest's), and `rolling_reference_crews.csv` the unconditional, size_only and practitioner crews of every setting.
- `results/rolling_robustness.json` holds the main run's `design`, the gap ranking, the leave-one-out ranges and sign flips, the paired intervals with the largest storms dropped, the refits, and the storm-normalized P; `results/rolling_leave_one_out.csv` has every policy's P with each storm dropped, per setting. `results/leave_out/<storm>/` holds each refit's `rolling_summary.json`, with its design and the storm it leaves out, and `rolling_storms.csv`.
- `results/candidate_features.csv` holds each roster row's `pw_peak_kt`, `ha_q90_frac`, `ha_valid_days` and `ha_filled` for the pre-registered candidates.
- `results/candidates/baseline/` and `results/candidates/C1/` to `C5/` hold the no-candidate (original design) and candidate runs of the rolling evaluation and the fixed split, run at commit 995a391; `results/candidates/report.json` holds every statistic, test, decision and label, `candidates_decisions.csv` one row per candidate, and `candidates_policies.csv` one row per candidate, setting, policy and period.

## Tests

```bash
PYTHONPATH=. uv run --python 3.13 --with-requirements storm_join/requirements.txt --with pytest python -m pytest tests -q
```

The SPO+ smoke tests also need `--with torch==2.9.1 --with pyepo==1.0.2 --with numba`.
