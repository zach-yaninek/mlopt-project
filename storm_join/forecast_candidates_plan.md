# Pre-registered forecast candidates

Fixed on 17 November 2026, before any candidate was scored on the 2023-2025 seasons. The rolling evaluation's 2023-2025 storms (15 of 51) are the unseen holdout; 2015-2022 was used to design the candidates, so results pooled over 2018-2025 are optimistic and are reported with 2018-2022 and 2023-2025 separately.

Four independent investigations explored on 2015-2022 only: an error analysis of out-of-fold forecasts, advisory-derived features, county attributes and outage history, and alternative model forms. A synthesis step verified their claims with its own reruns and fixed the list below. Its exploratory scripts lived in a session scratch folder and are not part of the repository; the evidence figures quoted come from leave-one-storm-out (LOSO), leave-one-season-out (LOSeO) and forward-chaining cross-validation inside 2015-2022.

The exact plan is also stored verbatim as `forecast_candidates_plan.json`; this page renders it. Clarifications added before implementation began are listed at the end. Any later change is a deviation and is reported as one.

## Candidates

### C1. PW: parametric peak county wind from the decision advisory

Kind: feature.

**Definition.**

pw_peak_kt (kt), one value per roster county-storm row. Inputs: the decision advisory the build chose (decision_cycle_utc, decision_technique: OFCL, or OFCO when a special advisory replaced it), as returned by storm_join.forecasts.read_forecasts (positions and Vmax from TAU 3 to TAU 120, quadrant radii in nm), and the county polygon from storm_join.build.read_counties (EPSG:5070).
(1) Hourly grid. Sort track points by TAU and set h_k = TAU_k - 3. Project lon/lat to EPSG:5070 (always_xy). Use h = 0, 1, ..., h_last and interpolate x, y and Vmax linearly in h (numpy.interp). Back-project the hourly centres to lon/lat.
(2) d(h) = shapely distance from the hourly centre to the county polygon, in km (0 inside).
(3) Facing quadrant q(h): the WGS84 forward azimuth (pyproj Geod.inv) from the hourly centre to the county centroid (the polygon centroid in EPSG:5070, back-projected), mod 360. [0,90) is NE, [90,180) SE, [180,270) SW, [270,360) NW.
(4) Radii R_T,q(h) for T = 34, 50, 64:
- Knots are TAU 3 and every track TAU with 12 <= TAU <= H_T, where H_34 = H_50 = 72 and H_64 = 36 in every season. TAU 60 is a knot when the advisory has it, which happens from 2019 on. Radii beyond these horizons are ignored even where published.
- Knot value = published radius x 1.852 km, taken from forecast.initial_radii at TAU 3 and from forecast.snapshots at later TAUs. It is 0 when that TAU and threshold have no nonzero radii.
- Interpolate linearly in h between knots, hold the last knot value after it, and set R to 0 wherever Vmax(h) < T.
(5) Wind profile, using the facing-quadrant radii r64, r50, r34 at hour h:
- Rm = min(40 km, 0.6 x the smallest positive radius), or 40 km if no radius is positive.
- Anchors are (0, V) and (Rm, V), followed in order by (r64, 64), (r50, 50) and (r34, 34). Each is appended only if its radius exceeds the last anchor's radius and its speed is below the last anchor's speed.
- v(h) = piecewise-linear interpolation of the anchors at d(h) when d(h) <= r_L, the last anchor radius. Otherwise v(h) = v_L x (r_L / d(h))^0.5.
(6) pw_peak_kt = max over h of v(h).
Model inputs, appended as a 12th column and standardized as each model does now:
- Linear fraction models get pw_sq = max(pw_peak_kt - 34, 0)^2 / 100. These are Ridge, Lasso and Elastic Net in regression.py, the Ridge behind the rolling 'ridge' policy, and the linear quantile regression behind 'quantile'.
- Neighbor and scenario models get raw pw_peak_kt. These are kNN, CART and random forest (neighbor_prediction.py; the rolling knn, tree and rf policies) and the joint storm scenarios behind storm_scenarios, cvar_80, cvar_90, cvar_95 and robust.
Missing values cannot occur. A non-finite value raises an error and is never filled.
Unchanged: unconditional, size_only, practitioner (it keeps the snapshot max_34kt_overlap_share), oracle, and the 11-feature baseline Ridge that sizes every fleet.
Reference: column pw_peak_kt_fixedh of advisory/advisory_features.csv, produced by advisory/features.py (radii_series with FIXED_HORIZONS, parametric_wind with decay 0.5, facing_quadrant). The port must match it within 0.01 kt on all 1,663 rows.

**Decision-time check.**

Inputs are only the public decision advisory and fixed 2021 county geometry: no guidance, no later advisory, no best track, no outcome.
- Radii are used only at TAU 3 and at published TAUs up to 72 h (34/50 kt) and 36 h (64 kt). NHC published radii to these horizons in every season from 2015 to 2025, so the longer radii of 2024-2025 and the 48-72 h hurricane radii of 2018 on never enter.
- The track stops at TAU 120, as read_forecasts enforces. TAU-60 positions and radii exist only from 2019; the current track features already use the TAU-60 positions.
Required tests:
- pw is unchanged when radii are added at TAU 96/120 (34/50 kt) or at TAU 48 (64 kt), when non-OFCL aid lines are added, and when a later advisory is altered.
- pw <= the track's maximum Vmax.
- pw = Vmax(h) whenever the centre is inside the county.
The advisory angle's audit already passed these checks on all 1,663 rows. In that audit, 2.8% of rows peak in a quadrant whose 34-kt radius is zero.

**Implementation.**

- New storm_join/candidate_features.py with parametric_peak_wind(forecast, counties) -> {fips: pw_peak_kt}. It reuses the projection and hourly grid of tracks.forecast_track_features and ports radii_series (fixed horizons), parametric_wind and facing_quadrant from advisory/features.py.
- Its main() writes storm_join/results/candidate_features.csv, keyed by storm_id and fips_code, for all 1,663 roster rows. It reads only the key and decision columns of county_storm.csv.
- regression.features_for(row, extras) appends pw_sq for the linear models; the neighbor and scenario designs append pw_peak_kt.
- About 1 minute for 68 storms.

**Rationale and exploratory evidence (2015-2022 only).**

Mechanism: outage risk rises steeply with the sustained wind a county actually feels. The current features see only the storm's peak wind at five snapshot hours and coarse footprint shares, so a landfall between TAU 48 and 72, or the radial decay inside the 34-kt field, is invisible to them. pw interpolates the official track, intensity and all three radii hourly.
Verified by my reruns: 50 storms, storm-weighted, paired storm bootstrap; figures are LOSO / LOSeO / forward-chaining (2018-2022, each season fitted on earlier seasons).
- Ridge with inner-tuned alpha, plus pw_sq:
  - fraction MSE x0.875 [0.742, 0.982] / x0.892 [0.767, 0.995] / x0.886 [0.772, 0.987]
  - customer MSE x0.484 [0.308, 0.969] / x0.479 [0.311, 0.923] / x0.759 [0.587, 0.960]
  - storm-total MALE -0.065 [-0.138, +0.007] / -0.052 [-0.135, +0.028]
  - point-rule regret x0.980 [0.908, 1.094] / x0.979 / x1.001: no decision gain can be told apart from zero.
- Ridge with alpha 1: fraction MSE x0.898 [0.776, 0.990], MALE -0.040 [-0.070, -0.014].
- Random forest (project settings) plus raw pw:
  - fraction MSE x0.860 [0.741, 0.961] / x0.846 [0.718, 0.958]
  - MALE -0.099 [-0.194, -0.005] / -0.107
  - expected-loss regret x0.906 [0.803, 0.999] / x0.890 [0.789, 0.993] / x0.917 [0.832, 1.042]
  - forest point-rule regret x0.918 at the 50% fleet and x0.934 at the 100% fleet; both intervals exclude 1.
- kNN expected loss: k=10 x0.816 [0.643, 1.004]; k=25 x0.940 [0.870, 1.003], forward-chaining x0.945 [0.886, 1.001].
- CART (depth 3, leaf 10): x0.674 [0.528, 0.903].
- Joint scenarios: neutral at x0.99; forward-chaining x1.045 [0.939, 1.119].
Representation: raw pw beat pw_sq for kNN and scenarios, and pw_sq beat raw pw in Ridge (customer MSE x0.484 vs x0.622). This fixes the split representation above.
Replication: the errors angle's independent Rankine wind gives Ridge fraction MSE x0.892 [0.809, 0.984]. The advisory angle's three forests agree, and results are robust to decay 0.35/0.70 and to season-specific horizons.
Limits:
- The decision gains rest on Matthew, Florence and Zeta; dropping them gives forest x0.998.
- Ian 2022 is hurt (+142 crew-loss units in Ridge), because pw sharpens forecasts around a track that later shifted.

### C2. HX: 365-day 90th-percentile daily outage fraction (routine outage propensity)

Kind: feature.

**Definition.**

x_ha_q90 = log10(min(Q90, 1) + 1e-4), where Q90 = numpy.quantile(m_d / customers_served, 0.9) (linear interpolation) over the row's valid days.
- m_d is the county's largest reported customers out on UTC date d, from storm_join/inputs/eaglei/county_day_YYYY.csv.gz via outages.read_county_day_maxima (years 2014 through the decision season). A date without records counts as 0. A date whose records carry no valid count (None) is dropped.
- Valid days for decision date D (the UTC date of decision_issued_utc) satisfy S <= d <= D - 4 days, where S = max(D - 365 days, 2014-11-01, the county's first date with any record line in the county-day files before D).
- Drop nationwide collection-gap dates: dates whose nationwide record total, summed over the date's quarter hours in coverage_YYYY.csv.gz, is below 0.5 x the median of the positive totals of the previous 28 dates.
- Drop dates touched by the storm's own exposure before issue. These come from HURDAT2 fixes strictly before decision_issued_utc, through tracks.exposure_records, as county/features_county.py storm_periods computes own_first. In every 2015-2022 row these dates already lie inside the 3-day guard.
- Other storms' periods are not removed.
- customers_served is the table's column.
Missing values: if no valid day remains, or customers_served is not positive, fill with the storm-weighted median of x_ha_q90 over the fitting rows of the model being fit, and count the fills. No roster row needs this in 2015-2025 (0 of 1,663).
Model inputs: x_ha_q90 is appended to every forecast model (Ridge, Lasso, Elastic Net, linear quantile regression, kNN, CART, random forest, joint scenarios), so all ten forecast-using rolling policies change. Each model standardizes as it does now. The unchanged policies and fleet sizing are as in C1.
Reference: ha_q90_frac in county/county_features.csv (county/features_county.py history_features, prefix 'ha'). The port must match it to 1e-8 on all 1,663 rows.

**Decision-time check.**

Inputs:
- EAGLE-I county-day maxima and nationwide coverage counts dated D - 4 or earlier, i.e. strictly before the decision date with a 3-day guard;
- the fixed customers-served count;
- the storm's own pre-issue track, used only to remove its own exposure, as the rules require.
No other storm's best track enters. This is the HURDAT2-free variant of the county angle's hx_q90, and it gave the same result in every comparison: Ridge regret x0.959 [0.922, 0.994] against x0.959 [0.921, 0.992].
Required tests:
- An arbitrary outage injected on D - 3 through D, or later, leaves the value unchanged; one injected on D - 4 can change it.
- Dates before 2014-11-01 or before the county's first record never enter.
Audit: report the number of rows whose own pre-issue exposure starts before D - 3 (0 in 2015-2022).
The feature's levels are stable from 2016 to 2025 (seasonal median of the log10 value between -2.32 and -1.82), so 2023-2025 requires no extrapolation.

**Implementation.**

- candidate_features.daily_outage_q90(rows, eaglei_dir, best_tracks) ports county/features_county.py: county_days, nationwide_gap_days, storm_periods (own exposure only) and history_features (q90).
- It writes ha_q90_frac, ha_valid_days and ha_filled into candidate_features.csv.
- regression.features_for appends x_ha_q90, with the fit-time median fill.
- 1-2 minutes; the county-day read is cacheable.

**Rationale and exploratory evidence (2015-2022 only).**

Mechanism: counties whose ordinary days already put a larger share of customers out (vegetation, overhead and rural lines, small utilities) lose a larger share in a storm of given forecast strength, and the forecast features carry no fragility information. HX is partly also a reporting-coverage marker, which is consistent between feature and label because both come from EAGLE-I.
Verified decision gains, the most consistent of any candidate. Each is a regret ratio against the same model without HX, LOSO / LOSeO / forward-chaining:
- Ridge, inner-tuned: x0.959 [0.922, 0.994] / x0.957 [0.904, 1.001] / x0.983 [0.954, 1.004]
- Ridge, alpha 1: x0.981 [0.968, 0.995] / x0.981 [0.967, 0.997]
- log1p Ridge: x0.955 [0.921, 0.986] / x0.954 [0.919, 0.986] / x0.979 [0.938, 1.006]
- linear quantile regression: x0.964 [0.910, 0.997] / x0.955 [0.900, 0.991] / x0.955 [0.927, 0.992]
- joint-scenario expected loss: x0.940 [0.868, 1.006] / x0.938 [0.861, 1.009] / x0.887 [0.805, 1.000]
Other metrics:
- Within-storm TV distance -0.038 [-0.080, -0.003] (Ridge, LOSO).
- Forward-chaining P_w +0.030 [+0.007, +0.058].
- County squared errors are unchanged (fraction MSE x0.992 [0.958, 1.031]).
- The Ridge gain holds at the 50% fleet (x0.968 [0.932, 0.994]).
- Neighbor-weight plans do not benefit, and none of these changes can be told apart from zero: kNN k=10 x1.07, CART x1.05, random forest expected loss x1.024 / x0.975 / x0.969.
Limits:
- Zeta, Nicole and Matthew give 79% of the Ridge gain; dropping them gives x0.987 [0.959, 1.012]. Still, 28 storms improve and 13 worsen.
- The county angle screened about 34 feature sets, so part of the gain may be selection.

### C3. PW+HX: both features together

Kind: feature (combination of C1 and C2).

**Definition.**

C1 and C2 together, each computed exactly as defined there.
- Linear fraction models (Ridge, Lasso, Elastic Net, linear quantile regression) get [pw_sq, x_ha_q90] as columns 12-13.
- kNN, CART, random forest and joint scenarios get [pw_peak_kt, x_ha_q90].
Policies changed: all ten forecast-using rolling policies (ridge, quantile, knn, tree, rf, storm_scenarios, cvar_80, cvar_90, cvar_95, robust). The unchanged policies and baseline-Ridge fleet sizing are as in C1.
Missing values: as in C1 for pw (an error) and as in C2 for x_ha_q90 (the fit-time storm-weighted median).

**Decision-time check.**

The union of the C1 and C2 checks; no other input enters.

**Implementation.**

Both columns are read from candidate_features.csv. The registry entry has linear extras (pw_sq, ha_q90) and neighbor extras (pw, ha_q90).

**Rationale and exploratory evidence (2015-2022 only).**

The two features are complementary: PW improves where the wind is (county errors and storm totals), and HX improves how the fleet is split among similarly exposed counties.
Verified, LOSO / LOSeO / forward-chaining:
- Ridge against the current Ridge: regret x0.925 [0.821, 1.069] / x0.914 [0.807, 1.061] / x0.979 [0.908, 1.103]; fraction MSE x0.872 [0.748, 0.978]; customer MSE x0.469 [0.300, 0.937]; TV -0.057 [-0.098, -0.018]; forward-chaining P_w +0.069 [+0.035, +0.105].
- HX adds to PW in Ridge: x0.942 [0.900, 0.986] LOSO and x0.934 [0.879, 0.988] LOSeO against PW alone.
- Joint-scenario expected loss (raw pw plus HX): x0.906 [0.824, 0.978] / x0.896 [0.789, 0.982] / x0.918 [0.775, 0.988]. This is better than either feature alone (x0.99 with PW, x0.94 with HX).
- kNN, k=25: x0.915 / x0.908 [0.829, 0.984] / x0.926 [0.850, 1.001].
- CART: x0.726 [0.568, 0.939].
- Quantile regression: x0.944 / x0.888 / x0.927.
- Random forest, forward-chaining: x0.885 [0.697, 1.096].
Limits:
- The gains concentrate in Matthew, Florence, Zeta and Nicole.
- The pairing was formed after both single features had been screened.

### C4. LOG1P: Ridge on log(1 + excess customers) with a smearing back-transform, for the point-forecast policy

Kind: target/model change.

**Definition.**

Fitting rows are the same eligible rows Ridge fits on: the block's fitting rows in the rolling evaluation; 2015-2020 for the fixed split's validation report and 2015-2022 for its test.
- Target: t_j = ln(1 + e_j), where e_j = regression.capped_excess, in customers.
- Design: the 11 FEATURE_NAMES columns, standardized exactly as regression.prepare_fit does (storm-weighted mean and SD; unit scale for constant columns).
- Weights: w_j = regression.storm_weights, which sum to 1.
- Standardize the target by its storm-weighted mean t_bar and SD s_t, then fit sklearn Ridge(alpha=0.001, fit_intercept=False) to (Z, (t - t_bar)/s_t) with sample_weight=w.
- Coefficients b = coef x s_t; linear index eta = t_bar + Z b; residuals r_j = t_j - eta_j on the fitting rows.
- Forecast for roster county i with customers n_i: e_hat_i = sum_j w_j x min(max(exp(eta_i + r_j) - 1, 0), n_i), and the fraction p_i = e_hat_i / n_i.
- Alpha is fixed at 0.001, with no selection.
Policy: the rolling 'ridge' slot's plan becomes baselines.capped_dispatch(p_i x n_i / customers_per_crew) under the unchanged fleet from the baseline Ridge. Every other policy keeps the current features and models. In the fixed split the model is reported beside Ridge.

**Decision-time check.**

Uses the same 11 decision-time inputs as the current Ridge. Outcomes enter only as fitting labels and smearing residuals of fitting storms (earlier seasons in the rolling evaluation, the fitting seasons in the fixed split), never from the query storm. forecast_design's chronology check still applies. Test: changing a query storm's labels leaves its forecast unchanged.

**Implementation.**

- regression.Log1pRidge provides fit and predict_fraction, about 40 lines; the reference code is m_log1p_ridge/_transformed in models/cv_models.py.
- The rolling Season uses it as point_fraction for the 'ridge' slot, while budgets keep the baseline Ridge.
- regression.run(candidate='LOG1P') reports it in the fixed split.
- The smearing matrix is at most about 250 x 1,700 per storm, which is negligible.

**Rationale and exploratory evidence (2015-2022 only).**

Mechanism: outages are multiplicative (fraction x customers) and right-skewed. A log link lets benign counties fall toward zero, instead of the identity Ridge's floor of about 0.09. That improves within-storm shares and calibrates small storms' totals, which is what lets a point rule hold crews back.
Verified; my rerun reproduces the models angle exactly. Against the Ridge point rule, LOSO / LOSeO / forward-chaining:
- Pooled P +0.010 [-0.048, +0.094] / -0.002 [-0.064, +0.072] / -0.016 [-0.063, +0.066]. No pooled gain can be told apart from zero.
- Storm-normalized P_w +0.112 [+0.047, +0.174] / +0.101 [+0.008, +0.189] / +0.104 [+0.038, +0.184].
- TV -0.065 [-0.108, -0.029] / -0.044 [-0.081, -0.009] / -0.059 [-0.109, -0.010].
- Storm-total MALE -0.197 [-0.410, +0.014] / -0.113 / -0.109. Storms over-forecast more than 4x fall from 34% to 24%.
- Customer MSE x0.838 [0.427, 0.982]; fraction MSE x1.088 [0.955, 1.261], worse but not distinguishable from no change.
The mechanism shows at larger fleets: the share of the fleet sent in slack storms falls from 100% to 82% at the 50% fleet and to 56% at the 100% fleet. There, P_w gains +0.161 [+0.085, +0.239] and +0.181 [+0.053, +0.351], while pooled P stays flat (+0.026 and -0.016).
Limits:
- The P_w gain cannot be told apart from size-proportional allocation: models angle, +0.038 [-0.081, +0.153].
- Swing storms: Matthew -187, Ian +215 crew-loss units.

### C5. LOG1P+HX: log1p Ridge with the propensity feature, for the point-forecast policy

Kind: target/model change combined with a feature.

**Definition.**

C4 with x_ha_q90 appended as a 12th column, standardized like the others. x_ha_q90 follows the C2 definition, including its fit-time storm-weighted median fill. Alpha 0.001 and the same smearing mean.
Only the point forecast of the rolling 'ridge' policy changes (and the fixed split reports the model). All other policies and the baseline-Ridge fleet sizing are unchanged.

**Decision-time check.**

The union of the C2 and C4 checks.

**Implementation.**

Log1pRidge with extras ('ha_q90',), selected by the registry entry C5.

**Rationale and exploratory evidence (2015-2022 only).**

HX's within-storm gain carries over to the log1p model. Against LOG1P, LOSO / LOSeO / forward-chaining: x0.955 [0.921, 0.986] / x0.954 [0.919, 0.986] / x0.979 [0.938, 1.006].
Against the current Ridge:
- regret x0.930 [0.798, 1.124] / x0.959 [0.827, 1.149] / x1.006 [0.908, 1.161], none distinguishable from 1;
- P_w +0.121 [+0.045, +0.196] / +0.118 [+0.016, +0.214] / +0.115 [+0.052, +0.184];
- TV -0.079 [-0.123, -0.039];
- MALE -0.215 [-0.439, -0.008].
PW is deliberately left out of the log1p model. With PW its decisions became unstable: Ian 2022 +576 crew-loss units, and regret x1.018 [0.761, 1.377] against LOG1P. The exponential link amplifies a sharp wind feature when the track later shifts.

## Evaluation protocol

Frozen before any candidate touches 2023-2025. Any later change is reported as a deviation, and a bug fix reruns every candidate.

1. Baseline and fixed problem.
- First rerun the modified code with no candidate. It must reproduce, to floating-point tolerance, the committed rolling_storms.csv, the policy results in rolling_summary.json, regression_metrics.json and neighbor_metrics.json.
- In every candidate run and every setting, each storm's fleet comes from the current 11-feature Ridge exactly as now (alpha chosen on the previous season by validation RMSE in customers; Season.budgets), never from the candidate.
- Each run asserts, per storm and setting, that the fleet, scored counties, realized demand, oracle loss and the unconditional, size_only and practitioner plans equal the no-candidate run (|difference| <= 1e-9).
- Record the commit and the SHA-256 of county_storm.csv and candidate_features.csv. Candidate outputs go to storm_join/results/candidates/<ID>/, never into results/.

2. Rolling-origin runs. For each of C1-C5, run rolling_evaluation for test seasons 2018-2025.
- Models are fitted on all earlier seasons.
- Every hyperparameter is re-selected on the previous season under the primary setting, exactly as now: the candidate Ridge's alpha, the kNN, CART and RF grids, the joint-scenario bandwidth, the robust gamma and the quantile alpha. The log1p alpha stays fixed at 0.001.
- All 9 settings:
  - primary: fleet 25% of baseline-Ridge demand, 4:1 costs, 1,000 customers per crew;
  - fleets of 10%, 50% and 100%;
  - shortage-to-idle ratios of 2 and 9;
  - the fixed 25-crew fleet at 500, 1,000 and 2,000 customers per crew.
- Policies that use the forecasts:
  - C1-C3: ridge (point rule), quantile, knn, tree, rf, storm_scenarios, cvar_80, cvar_90, cvar_95 and robust all use the candidate design.
  - C4-C5: only the ridge slot changes.
- unconditional, size_only, practitioner and oracle are unchanged references.
- The primary-setting frontier and whole-crew analyses run and are reported, but are not used for adoption.

3. Paired decision statistics, for every candidate, setting, policy and period. Each candidate policy is paired by storm with the same policy from the no-candidate run, using 2,000 storm resamples (seed 0) within the period and percentile intervals. Report:
- pooled P and ΔP, and the regret ratio;
- the difference in tail regret (costliest 20% of storms);
- storm-normalized ΔP_w with w = 1/max(fleet, realized demand), as in rolling_robustness;
- ΔP with the three largest-gap storms (unconditional minus oracle loss) removed together;
- the leave-one-storm-out minimum and maximum of ΔP;
- storm wins, ties and losses;
- in slack storms (realized demand below the fleet), the share of the fleet sent and the idle crews;
- the share of point-rule crews sent to unscored counties and to scored counties that end under 1% out.
Periods: 2018-2022 (seen during design, 36 storms), 2023-2025 (unseen) and 2018-2025, each resampled separately. Also report the family-weighted composite Q from the adoption rule, with its own paired intervals.

4. Forecast metrics.
(a) Fixed split: fit 2015-2020, select 2021-2022, refit 2015-2022, test 2023-2025.
- C1-C3 rerun regression.py (Ridge, Lasso, Elastic Net on the linear design) and neighbor_prediction.py (kNN, CART, RF on the neighbor design). C4-C5 add the log1p model. The current models are reported alongside.
- Metrics:
  - storm-balanced RMSE in customers and in fractions, as now;
  - the storm-weighted MSE ratio against the current model, in customers and fractions, with intervals that resample the test storms;
  - storm totals over scored counties, in crews: MALE = mean |ln((T_hat+1)/(T+1))|, the mean ln ratio, the calibration slope of ln(T+1) on ln(T_hat+1), and the number of storms with T_hat+1 > 4(T+1);
  - within-storm Spearman (storms with at least 3 scored counties) and the total-variation distance between forecast and realized demand shares (storms with T > 0).
- The 2021-2022 validation is labeled seen and the 2023-2025 test unseen.
(b) Rolling: computed from a new rolling_forecasts.csv. The same metrics for each test season 2018-2025, for the candidate's point forecast (plus the RF point forecast for C1-C3) against the current one, all from models fitted on earlier seasons. Report per season (with intervals only for seasons with at least 5 storms) and per period with paired intervals.
(c) Diagnostic, reported only: rows with max_50kt_overlap_share = 0, max_overlapping_forecast_wind_kt <= 52.5 and at least half of customers out. Report their count, mean forecast fraction and the share of their demand covered by point-rule crews, current against candidate, by period.

5. Reporting.
- Every candidate, setting and policy is reported in full whatever the result, with each candidate's adoption outcome and any deviation.
- There is one primary quantity per candidate. Holm adjustment across the five candidates applies only to the 'confirmed' label; everything else is descriptive.

## Adoption rule

Fixed in advance and applied mechanically by candidate_report.py.

Definitions.
- For a policy and a set of storms: P = Σ(U - L)/Σ(U - O) and P_w = Σw(U - L)/Σw(U - O), with w = 1/max(fleet, realized demand), U the unconditional loss and O the oracle loss.
- Δ = candidate minus current, paired by storm.
- Primary quantity Q:
  - For C1-C3: the family-weighted mean over the ten forecast-using policies, with weight 1/4 for ridge, 1/4 for quantile, 1/12 each for knn, tree and rf, and 1/20 each for storm_scenarios, cvar_80, cvar_90, cvar_95 and robust.
  - For C4-C5: the ridge (point-rule) policy alone.
- ΔQ_P and ΔQ_Pw apply Q to P and to P_w. Everything is in the primary setting unless stated, with intervals from the protocol's bootstrap.

Path A (pooled benefit) requires all of:
- A1: the 10th percentile of ΔQ_P over 2018-2025 is above 0;
- A2: ΔQ_P over 2023-2025 is at least 0;
- A3: ΔQ_P over 2018-2025, with the three largest-gap storms removed, is at least 0;
- A4: ΔQ_Pw over 2018-2025 is at least 0.

Path B (storm-normalized benefit with pooled non-inferiority) requires all of:
- B1: the 2.5th percentile of ΔQ_Pw over 2018-2025 is above 0;
- B2: ΔQ_Pw over 2023-2025 is at least 0;
- B3: the 2.5th percentile of ΔQ_P over 2018-2025 is above -0.02.

Guardrails, all required:
- G1: in the primary setting over 2018-2025, no policy family the candidate changes has a 95% interval for ΔP entirely below 0. The families are ridge; quantile; the mean of knn, tree and rf; and the mean of storm_scenarios, cvar_80, cvar_90, cvar_95 and robust.
- G2: in none of the other eight settings does ΔQ_P over 2018-2025 have a 95% interval entirely below 0.
- G3: over the rolling 2018-2025 scored storms, the candidate's point forecast has neither a storm-balanced customer-MSE ratio whose 95% interval lies entirely above 1, nor a storm-total MALE change whose 95% interval lies entirely above 0.

Decision.
- ADOPT if Path A or Path B holds and G1-G3 all hold.
- Label 'confirmed' if the adopting path's statistic over 2018-2025 (ΔQ_P for A, ΔQ_Pw for B) has a two-sided bootstrap p-value (twice the smaller share of draws on either side of 0) that survives Holm at 0.05 across the five candidates. Otherwise label 'adopted, not confirmed'.
- A candidate that is not adopted is labeled 'forecast improvement, decision-neutral' if all of these hold:
  - on the fixed-split 2023-2025 test and on the rolling 2023-2025 storms, its storm-weighted fraction-MSE and customer-MSE ratios are below 1 and its MALE change is negative (point estimates);
  - B3 holds.
  Such a candidate may replace the reference forecast reported by regression.py and neighbor_prediction.py, but not the forecasts used by the policies.
- Every other candidate is 'not adopted'.

Combining adopted candidates.
- Feature policies: among adopted C1-C3, take the one with the largest ΔQ_P over 2018-2025. C3 is chosen only if it beats every adopted single feature by at least 0.005.
- Point rule: if C4 or C5 is adopted and its ridge-policy ΔP exceeds the ridge-policy ΔP of the feature candidate chosen above (0 if none), it replaces the point forecast. C5 is chosen over C4 only if it is at least 0.005 better.
- Fleet sizing always stays on the baseline 11-feature Ridge.
- No threshold, weight or definition may change after 2023-2025 results are seen.

## Clarifications fixed before implementation

1. Output locations. No-candidate runs of the modified code (rolling evaluation, regression.py, neighbor_prediction.py) write to storm_join/results/candidates/baseline/. Candidate runs write to storm_join/results/candidates/<ID>/ for ID in C1..C5. The report reads those folders and writes storm_join/results/candidates/report.json plus CSV tables in storm_join/results/candidates/.
2. neighbor_prediction.run gains write_weights=True (CLI --skip-weights). Runs under results/candidates/ skip neighbor_weights.csv (51 MB).
3. Every rolling run, baseline included, also writes rolling_forecasts.csv: one row per test-season roster county with season, storm_id, fips_code, scored (1/0), customers_served, observed_excess_customers_out (the capped excess; empty when unscored), current_fraction (the base 11-feature Ridge fraction that sizes fleets), candidate_fraction (the fraction behind the 'ridge' policy's plan; equal to current_fraction in the baseline run), and rf_fraction (the random-forest scenario-weight mean fraction, weights @ fit_fraction, with the season's chosen rf parameters under the run's neighbor design).
4. Bootstrap. For each (setting, period), one index matrix numpy.random.default_rng(0).integers(0, n, size=(2000, n)) over that period's scored storms, in rolling_storms.csv order. It is shared by every candidate, policy and statistic (common random numbers). Intervals are the 2.5th and 97.5th percentiles of finite draws; A1 uses the 10th percentile, and B1 and B3 the 2.5th. A draw whose denominator (sum of U - O, or its weighted sum) is at most 1e-9 is dropped.
5. Holm family: exactly five p-values, one per candidate. Each is the p-value of ΔQ_P over 2018-2025, except that a candidate adopted by Path B only uses ΔQ_Pw. p = min(1, 2 · min(share of draws ≤ 0, share of draws ≥ 0)). Holm at 0.05.
6. Storm-balanced MSE: each storm's mean squared error over its scored counties, averaged over storms with equal weight, in customers and in fractions. The ratio is candidate / current, with storm-resampled intervals: clarification 4's draws on rolling storms; on the fixed-split test storms, a default_rng(0) matrix over those storms.
7. Storm totals for MALE. T = sum of capped excess / 1000 over a storm's scored counties. T_hat = sum of fraction × customers_served / 1000 over the same counties. MALE = mean over storms of |ln((T_hat + 1)/(T + 1))|; the change is candidate minus current.
8. P_w weights are w = 1/max(fleet, realized demand), and 0 when both are 0, as rolling_robustness.py does.
9. Drop-top-3 storms: the three largest (unconditional_loss − oracle_loss) storms of the primary setting over 2018-2025. They are the same in every run, because those columns are asserted equal.
10. Binding storms have realized demand > fleet; slack storms are the rest.
11. Crew-level diagnostics (fleet share sent in slack storms, idle crews, crews to unscored counties or to counties that end under 1% out, and the protocol's diagnostic 4c) come from rolling_counties.csv, which holds the primary setting only, so they are reported for the primary setting.

## Clarifications fixed during implementation, before any candidate was scored

Added on 17 November 2026, after the code was written and reviewed and before any candidate was run on the real data. Under the rule above they are departures from the text as first committed (commit 658783d). None changes a candidate, a threshold or a statistic: each settles a reading the text left open, or records a check or an output that the code review added.

12. Point rule of the combination. An adopted log1p candidate (C4 or C5) qualifies when its ridge-policy ΔP (primary setting, 2018-2025) is strictly above the ridge-policy ΔP of the feature candidate chosen above (0 if none). A qualifying candidate replaces the point forecast. When C4 and C5 both qualify, C5 replaces it only if its ridge ΔP is at least 0.005 above C4's; otherwise C4 does. An adopted candidate that does not qualify never blocks one that does. The first implementation applied the 0.005 margin before the qualifying test; the review caught this before any run.
13. Feature rule of the combination. C3 is chosen when its ΔQ_P beats every adopted single-feature candidate's by at least 0.005, which includes the case where C3 is the only one adopted. Otherwise the adopted single-feature candidate with the largest ΔQ_P is chosen; an exact tie goes to the lower ID.
14. Reference plans. Every rolling run also writes rolling_reference_crews.csv: the unconditional, size_only and practitioner crews of every setting, keyed by setting, season, storm and county. A candidate's rolling run compares them with the no-candidate run's county by county in all nine settings, within 1e-9, on top of the per-storm checks, so protocol item 1 is checked on the plans themselves and not only on their losses.
15. Fixed-split outputs. A folder's fixed-split predictions and metrics must come from that folder's own run: the metrics name the candidate and its design's features, and the regression predictions hold the log1p column for C4-C5 and only for them. Any other pairing stops the report. C1-C3 are expected to have both fixed-split runs and C4-C5 the regression run; a missing one gives a warning. A candidate that is not adopted, meets every other decision-neutral condition, and lacks the fixed-split runs needed for the rest is labeled 'not adopted, decision-neutral label undetermined'. With complete runs this label cannot occur.
16. Provenance. The no-candidate runs under results/candidates also record the commit and the SHA-256 of county_storm.csv and candidate_features.csv. The report refuses a run whose recorded county table differs from the file it reads, or whose features differ when the run read them. It lists as deviations a run made at another commit than the no-candidate rolling run, uncommitted code under storm_join (results excluded), and a no-candidate output without a record.
17. Other readings where the text left a choice open are fixed in storm_join/candidate_report.py and saved under interpretations in report.json. Those that bear on a decision: U and O come from the no-candidate run, checked equal to each candidate run's within 1e-9. 'Entirely below 0' means an upper bound below 0, and 'entirely above 1 (0)' a lower bound above 1 (0), so an interval that ends exactly at the boundary passes. A guardrail statistic without finite draws fails, and so does a path test on an undefined statistic. In the Holm family a missing candidate, or an undefined p-value, counts as p = 1. G3 pairs the candidate run's candidate_fraction with the no-candidate run's current_fraction. The reported regret ratio is sum(L_candidate - O) / sum(L_no-candidate - O) per draw, and tail regret is the CVaR at 0.8 of per-storm regret with equal storm weights; neither enters the rule.

## Implementation plan

Files and functions. county_storm.csv and the current outputs are not modified.

1. storm_join/candidate_features.py (new)
- parametric_peak_wind(forecast, counties) -> {fips: pw_peak_kt}.
- daily_outage_q90(rows, eaglei_dir, best_tracks) -> {(storm_id, fips): ha_q90_frac}.
- main() writes storm_join/results/candidate_features.csv for all roster rows, with columns storm_id, fips_code, pw_peak_kt, ha_q90_frac, ha_valid_days and ha_filled. It reads only the key and decision columns of county_storm.csv.

2. storm_join/regression.py
- EXTRA_TRANSFORMS for pw_sq, pw and ha_q90.
- A CANDIDATES registry of ID -> (linear extras, neighbor extras, point model):
  - C1: pw_sq | pw | ridge
  - C2: ha_q90 | ha_q90 | ridge
  - C3: pw_sq, ha_q90 | pw, ha_q90 | ridge
  - C4: none | none | log1p
  - C5: none | none | log1p with ha_q90
- attach_candidate_features(rows, path), which checks that keys match one to one.
- features_for(row, extras=()) appends the extras after the 11 columns; FEATURE_NAMES is unchanged.
- The fit-time median fill for ha_q90.
- A Log1pRidge class.
- run(input_path, output_dir, candidate=None).
- guard_output_dir also refuses results/ whenever a candidate is set.

3. storm_join/neighbor_prediction.py
- run(..., candidate=None), building designs with the neighbor extras.

4. storm_join/allocation_backtest.py
- forecast_design(fit_rows, rosters, extras=()), returning the base design by default.

5. storm_join/rolling_evaluation.py
- Block holds the base (11-column), linear and neighbor designs.
- Season keeps two point forecasts:
  - budget_fraction: the base Ridge with choices['ridge'], used by budgets();
  - point_fraction: the candidate Ridge with choices['ridge_candidate'], or Log1pRidge, used by the 'ridge' plan.
- quantile uses the linear design; feature_views and scenarios use the neighbor design.
- select() chooses the candidate alpha and every grid under base budgets.
- run(..., candidate=None), with a CLI of --candidate ID --output-dir results/candidates/ID.
- A new rolling_forecasts.csv with season, storm, county, scored flag, observed value, current and candidate point forecasts, and the RF point forecast.

6. storm_join/candidate_report.py (new)
- Reads the no-candidate rerun and each candidate's outputs.
- Computes every protocol statistic and applies the adoption rule.
- Writes results/candidates/report.json and the report tables, and prints the decision per candidate.

7. README
- A section on the pre-registered forecast candidates.

Tests (tests/test_candidates.py, plus conftest fixtures):
1. Profile anchors: a synthetic stationary advisory with radii r64 < r50 < r34 gives 64, 50 and 34 kt at those distances, Vmax inside Rm, and 0.5-power decay beyond r34.
2. Decision-time perturbations of pw:
   - radii at TAU 96/120, a 64-kt radius at TAU 48, or non-OFCL lines leave pw unchanged;
   - pw <= the track's maximum Vmax;
   - radii are zeroed wherever Vmax < T.
3. The port matches stored prototype values for AL142018, AL052019 and AL092022 within 0.01 kt.
4. q90 window, on a synthetic county-day series:
   - outages on D-3..D are ignored and an outage on D-4 is counted;
   - gap days and unknown days are dropped, and days without records count as zero;
   - the window starts at the first record and at 2014-11-01;
   - the median fill applies only when no valid day remains.
5. Log1pRidge:
   - zero residuals give expm1(eta), and forecasts are capped at customers served;
   - it equals sklearn Ridge on the standardized target with storm weights.
6. Rolling, using the synthetic county_storm_csv fixture and synthetic candidate features:
   - fleets equal the no-candidate run in all 9 settings;
   - for C4/C5 only ridge_loss differs;
   - unconditional, size_only, practitioner and oracle are identical;
   - the no-candidate run reproduces the pre-change output.
7. Report:
   - identical inputs give ΔQ = 0 and 'not adopted', while a synthetic uniform improvement is adopted by Path A;
   - the composite weights sum to 1;
   - drop-top-3 removes the three largest U-O storms;
   - the Holm ordering is correct.
8. Output guards refuse to write candidate runs into storm_join/results.

Compute (4 cores):
- candidate_features: 2-3 minutes (pw about 1 minute; the county-day read 1-2 minutes, cacheable).
- Fixed split: under 10 seconds for regression and 1-2 minutes for neighbor_prediction per feature candidate.
- Rolling evaluation: about 5 minutes per run. The current run took 275 s for all 9 settings, including the frontier and the whole-crew MIPs with a 60 s limit per storm. The no-candidate rerun plus five candidates therefore takes about 30-35 minutes.
- Report bootstrap: about 2 minutes, vectorized over 2,000 draws x 9 settings x 11 policies x 3 periods x 5 candidates.
- Tests: about 2 minutes.
- Total: under an hour.

Verification scripts and outputs from this step are in <session scratch>/forecast_design/select:
- scripts: harness.py, run_cv.py, run_nb.py, run_fc.py, summarize.py, summarize_nb.py, per_storm.py, quick.py, quick2.py, quick3.py;
- outputs: summary_storm_f25.txt, summary_season_f25.txt, summary_nb_storm.txt, summary_nb_season.txt, summary_forward_chaining.txt, summary_fleets.txt, summary_ha_q90.txt.

## Caveats

- 2018-2022 outcomes were used to design and select these candidates; they cover 36 of the 51 rolling storms. Pooled 2018-2025 results are therefore optimistic. The unseen 2023-2025 period has about 15 storms, too few to detect gains of the size seen in CV (2-5% of regret). Most comparisons are likely to be indistinguishable from zero.
- Few storms dominate. In 2015-2022, Irma, Ian and Matthew hold two-thirds of the covariate-free-to-oracle gap, and the CV gains of PW and HX rest mostly on Matthew, Florence, Zeta and Nicole. In 2023-2025 a handful of storms will dominate pooled P.
- The 2023-2025 failure mode, heavy loss in counties whose forecasts looked weak (Beryl's Harris County, Helene's inland counties), comes from intensity or track error that no decision-time feature here can see. 2015-2022 has only 13 such rows, 9 of them in Michael, so no candidate was validated on this failure mode.
- At the primary 25% fleet the point rules send 95-100% of the fleet even in slack storms. Better storm totals (LOG1P) therefore show up mainly in P_w and in the 50% and 100% fleet settings, not in pooled P.
- My verification harness only approximates the rolling evaluation. Ridge alpha came from inner leave-one-season-out; the forest, kNN k and CART settings were fixed; joint scenarios used bandwidth None or 1 with expected loss only; CVaR and robust plans were not run. Treat its effect sizes as indicative.
- The four investigations ran hundreds of comparisons, so any single interval that excludes zero is hypothesis-level. That is why the adoption rule demands consistency across pooled and storm-normalized P, seen and unseen seasons, and drop-top-3, rather than one significant result.
- HX may partly measure EAGLE-I reporting coverage rather than grid fragility. Coverage rose sharply from 2015 to 2018. The feature's levels are stable from 2016 on, but a further coverage change after 2022 would shift it. HX uses HURDAT2 only to drop the storm's own pre-issue days, which fall inside the 3-day guard in every 2015-2022 row.
- PW's profile constants (the Rm rule, 0.5 decay, the anchor rule) are heuristic, and TAU-60 radii enter only from 2019. PW sharpens allocations around the decision track, so it is penalized when the track shifts after issue (Ian 2022).
- LOG1P's smearing assumes one residual distribution for all counties and storms, and its fraction MSE is slightly worse than Ridge's. Its alpha is fixed at 0.001, the value inner CV chose in almost every fold in the models angle.
- Rolling Ridge alpha selection by customer RMSE can favor customer-scale fit over decisions; the errors angle found lower penalties improved customer MSE but worsened regret. Candidate Ridges inherit this selection rule unchanged.
- Adoption never changes fleet sizing. The baseline 11-feature Ridge remains the problem definition; sizing fleets from a new forecast is a different problem and needs its own evaluation.
- The fixed split's 15 test storms could not distinguish any model's squared error from a constant fraction. Its metrics are reported for completeness, not as a gate.

## Considered and rejected

- Hourly official wind swath (errors angle). Rejected: inconsistent across models in my verification. Inner-tuned Ridge regret x1.010 [0.940, 1.147], with customer MSE x1.136 [0.895, 1.380]; alpha-1 Ridge x0.969 [0.915, 1.060]; log1p x0.969 [0.911, 1.048]. Only the forest expected-loss plan gains (x0.903 [0.802, 1.023] LOSO, x0.871 [0.773, 0.974] LOSeO), as it also does with PW. PW already uses the hourly-interpolated track, intensity and radii, so C1 carries the aliasing fix in one column instead of six. The swath would also need a TAU-72 cap from 2024.
- Parametric county wind with a 64-kt hinge, wind_county_kt (errors angle). Not a separate candidate: it duplicates PW's mechanism and evidence (Ridge fraction MSE x0.892 [0.809, 0.984], customer MSE x0.647 [0.557, 0.971], regret x0.927 [0.834, 1.065], the last not distinguishable from 1). PW is preferred because it is anchored on all published 34/50/64-kt radii, passed an audit and robustness checks, and has no untuned Rmax, exponent-clip or asymmetry constants.
- Fractional-logit link (errors angle; the models angle's flogit). Rejected in favor of LOG1P, which acts on the same within-storm and storm-total mechanism more strongly. flogit gives P_w +0.041 [-0.032, +0.132] against +0.112, storm-total MALE -0.012 against -0.197, and never holds crews back at 25%. With wind, its decisions were unstable (regret x0.970 [0.781, 1.226]).
- Signed and absolute cross-track position (errors and advisory angles). Rejected: no decision gain (regret x0.996 [0.971, 1.033]; P changes not distinguishable from zero), small model-dependent forest effects (-10% [-17, +2] LOSO), and overlap with closest approach and with PW's facing-quadrant radii.
- Judging candidates on within-storm share error, benign-county crews and storm totals (errors angle). A metric proposal, not a candidate; built into the evaluation protocol as reported metrics.
- Weak-system and no-exposure flags (errors angle). Rejected: no gain as features (regret x1.004 [0.998, 1.012] and x0.984 [0.964, 1.021]). A storm-level flag cannot change within-storm shares and never pushes a storm below its fleet at 25%, and there are only 13 non-tropical storms.
- Storm-level hold-back by the critical-fractile quantile (errors angle) and storm-total recalibration from advisory summaries (advisory angle). Rejected: at the 25% fleet the calibrated 0.8 quantile exceeds the fleet in every storm (residual log-sd 1.3-1.4), and with a storm feature the rule loses (x1.07-1.08). No advisory summary predicts the storm-total residual (best Spearman +0.18 [-0.12, +0.43]; P_w change -0.008 [-0.037, +0.011]).
- Within-storm conditional-logit share model (errors angle). Rejected: every interval includes 1 (x0.954 [0.852, 1.193] and x0.941 [0.878, 1.061]). Gains in slack storms are offset by losses in scarce ones, and lambda was chosen among three values inside the CV.
- lf_vmax_kt, forecast intensity at landfall (advisory angle). Rejected: a storm-level constant that moves all of a storm's counties together. It adds nothing in Ridge (-4% [-7, +7]), its pooled P change cannot be told apart from zero (+0.061 [-0.042, +0.214]), and its pairing with PW was chosen after the screen.
- Guidance spread, consensus and HCCA minus OFCL, intensity guidance, and the previous-advisory trend (advisory angle). Rejected: no gain, and intensity guidance worsens forest MSE (+16% [+5, +27]) and storm totals. Consensus coverage falls from 99% of rows (2015-2022) to 72% (2023-2025), and the trend exists for only 60% of rows.
- hx_max for forest and neighbor models (county angle). Rejected: its storm-total MALE gain does not reach decisions (forest expected-loss regret x1.107 [0.994, 1.210] LOSO and x1.033 [0.983, 1.088] LOSeO in my verification). The heavy-tailed maximum also pulls down large hardened counties (Irma).
- hx_q90 with other storms' HURDAT2 periods removed (county angle). Replaced by the HURDAT2-free variant in C2, which gives the same result in every model (Ridge regret x0.959 [0.922, 0.994] against x0.959 [0.921, 0.992]) without other storms' retrospective tracks.
- Propensity block for a strongly penalized Ridge (county angle). Rejected: the sign of the effect depends on the penalty, and the block is harmful at the small alphas the rolling selection tends to pick (customer MSE +23.5% [-16.1, +42.7]). The four columns are collinear, and the regret change cannot be told apart from zero (-2.3% [-6.0, +2.8]).
- Log 2010 population density (county angle). Rejected: a small storm-total gain with no decision effect (forest expected loss -4.7% [-13.5, +5.6]). It is nearly collinear with log customers minus log land area and unstable in weakly penalized Ridge.
- Coverage-consistent history rules (county angle). Not a candidate; adopted as construction rules inside C2 (first-record start, gap days, unknown counts). No season trend or coverage filter is added; both were harmful.
- County effects, coast distance, customers per person and population growth (county angle). Rejected on that angle's evidence: county effects worsen regret (+5.4% [+1.8, +10.3]), and the others are null or slightly harmful.
- log_ridge on log(fraction + 1e-4) (models angle). Rejected: interchangeable with LOG1P (paired dP -0.002 [-0.029, +0.031]) but dependent on an arbitrary offset that CV drives to the grid floor.
- q_log_ridge for the quantile policy (models angle). Rejected: it has better pinball loss but an unresolved decision gain (regret x0.967 [0.867, 1.057] LOSO and x0.953 [0.863, 1.036] LOSeO in my verification). Its target is inconsistent with LOG1P, and the coherent log1p residual quantile was neutral (x1.003 [0.848, 1.165]). The quantile policy is re-evaluated anyway under C1-C3.
- Poisson GLM (models angle). Rejected: best customer RMSE but decision-neutral (dP +0.000 [-0.027, +0.033]). It over-forecasts the median storm about 2.3x, so it never holds crews back, and it serves the same purpose as LOG1P with weaker storm-normalized results.
- Judging on storm-normalized P and drop-top-3 P (models angle). A metric proposal, not a candidate; built into the adoption rule.
- LOG1P plus PW (my own test). Rejected: decisions are unstable (Ian 2022 +576 crew-loss units; regret x1.018 [0.761, 1.377] LOSO and x1.030 [0.765, 1.434] LOSeO against LOG1P), because the exponential link amplifies the sharp wind feature when the track shifts after issue.
- HistGradientBoosting (squared, Poisson, quantile and monotone), customer-weighted fits and hurdle models (models angle). Rejected: they are worse than Ridge or driven by a single storm (Matthew), with no gain in county errors.
