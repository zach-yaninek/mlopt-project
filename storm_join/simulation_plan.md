# Simulation study and generative extension: pre-registered plan

Drafted on 19 November 2026. The plan is fixed when it is committed as `storm_join/simulation_plan.md`, before any simulated replication is scored. Any later change is a deviation and is reported as one. Calibrating the declared generator is the first step of the work. This plan fixes its procedure and targets. Its output (`results/simulation/calibration.json`) is frozen, committed and hashed before any method is scored on simulated data, and it is never re-tuned once the main runs start.

Three design choices were confirmed by the team before the plan was fixed: Gen-DFL's own contrastive CVaR loss is the primary decision-focused arm, each storm's conditional CVaR90 is the primary tail metric, and the full design runs.

## Purpose

The proposal promised two pieces beyond the real-data evaluation.

- A simulation study "with declared outage mechanisms and independent test cases, used only for controlled stress tests". It would vary "forecast noise and rare outage surges using a declared generator separate from any learned generator", and it "would support methodological conclusions only".
- A generative extension building on Wang et al. (2026), "Gen-DFL". It would test "a small conditional outage generator" and "compare distribution-fitted generation with decision-focused fine-tuning and with a decision-focused point predictor trained by quantile regression (Ban and Rudin 2019), holding the allocation model fixed and scoring every method on the same CVaR metric".

The proposal's main result is "a reproducible account of when conditional CVaR improves tail loss at comparable mean cost and when it does not". The real data cannot give that account:
- the forecast-driven plans close about half the covariate-free-to-perfect-foresight gap, but they cannot be told apart statistically;
- the pooled result rests on three storms;
- the CVaR plans never beat the expected-loss plan on mean loss, and their tail gains are small and inside the intervals.

A simulation knows the true conditional law of every test storm. It can therefore compute the plans that are optimal under that law, score any plan exactly in expectation and in conditional CVaR, and replicate until the Monte Carlo intervals are narrow. This plan runs the existing pipeline unchanged on simulated tables (only its runtime is shortened, as the Runtime patches item under "Policies that run unchanged" lists). It adds the generative arms inside the same simulation, where Gen-DFL's proxy can be exact.

## What is known before the runs

**Real evaluation** (adopted C3 design, primary setting; `results/rolling_summary.json`, README):
- The rolling evaluation scores 51 of 52 test storms of 2018–2025.
- The covariate-free-to-perfect-foresight gap is 184.9 per storm, 15.2% of the covariate-free loss.
- The fleet binds in 29 of 51 storms at the 25% fleet, and in 39, 20 and 18 storms at the 10%, 50% and 100% fleets.
- P with 95% intervals:

  | Policy | P |
  |---|---|
  | quantile regression | 0.503 [0.178, 0.668] |
  | Ridge | 0.484 [0.147, 0.658] |
  | random forest | 0.477 [0.081, 0.662] |
  | storm scenarios | 0.423 [0.103, 0.623] |
  | CVaR 90% | 0.411 [0.046, 0.629] |
  | robust | 0.354 [0.073, 0.557] |

  No difference among the four leading plans can be told apart from zero.
- Florence, Ian and Milton hold 56.7% of the gap. With all three left out of scoring, quantile regression's P falls to 0.175. Every storm-normalized P_w interval includes zero.
- In the primary setting, the risk plans fall back to the expected-loss plan because it is also optimal for the risk objective in 19%, 23% and 42% of storms (CVaR 80%, 90% and 95%) and in 92% of storms for the robust plan.

**Structural fact** (derived and checked in the Gen-DFL research notes, `storm_join/gendfl_notes.md`, §8.1). With shortage cost 4 and idle cost 1:
- A storm's loss is L = 4(D − Σy) + 5·Idle, where D is total demand, Σy the crews sent and Idle the idle crews.
- When the whole fleet F is sent, L = 4(D − F) + 5·Idle, so plans differ only through idle crews (and, at slack fleets, through the crews held back).
- In tail scenarios where every county is short, every full-deployment plan loses 4(D − F). The conditional CVaR is then flat in the plan.

**Checks already run** (session scratchpad, not part of the repository):
- **Fleet scarcity can flatten CVaR.** In a 20-county lognormal model with a storm factor and no zeros, CVaR90 of storm loss is the same for very different plans at scarce fleets. The gradient of the official code's contrastive loss (a difference of CVaRs; see "The Gen-DFL paper" below) was exactly zero at 0.25× and 0.6× the median storm total, and nonzero at 1.0× and 1.5× (read at the last of 30 training steps, with the target outside the pool; at initialization it is nonzero at 0.6× in 10 of 10 seeds). That toy is far scarcer than the pipeline: its 0.25× fleet binds in 94% of draws and the median draw needs four times the fleet, while the pipeline's 25% fleet binds in 29 of 51 real storms, with a median demand-to-fleet ratio of about 1.3. Whether the gradient vanishes at the pipeline's 25% fleet is left to the pilot's probe ("G2-s at the 25% fleet" below).

  | Fleet (× median storm total) | CVaR-optimal plan | Even split | Proportional split |
  |---|---|---|---|
  | 0.25 | 574.81 | 574.82 | 574.81 |
  | 1.0 | 496.49 | 498.52 | 496.45 |
  | 1.5 | 445.15 | 453.71 | 445.06 |

  The "CVaR-optimal" plan was solved on 1,000 draws and scored on fresh ones. It is no better than the proportional split, which is sampling error of the kind the reference rule below guards against.
- **Semi-synthetic smoke test.** It used real rows and a toy generator with a storm-wide shock and a rare storm-wide surge. `rolling_evaluation.run` and `allocation_backtest.run` ran unchanged on the simulated table. At the primary fleet, the true CVaR90-optimal plan gained nothing measurable over the true expected-loss plan: it scored 0.3 worse on fresh draws, which is sampling error at 500 planning draws.
- **Differentiable allocation layer.** A closed-form common-quantile expected-loss layer matched the expected loss of `expected_loss_dispatch`'s plan to 4.4e-16 (maximum relative excess) on 200 instances. Its autograd gradients matched finite differences to 1.1e-8, at about 43 ms per forward and backward pass (n = 30 counties, S = 200 draws).
- **Runtime on this 4-CPU machine** (single process).
  - A real-size rolling replication with reduced grids and the vectorized dispatch takes 14.0 s at the primary setting, plus about 3.3 s per extra setting. The vectorized dispatch alone, with the full grids, reproduces the saved main run within 1.8e-12 (133 s). The reduced grids move rf's P from 0.477 to 0.473, storm_scenarios' from 0.423 to 0.421 and cvar_90's from 0.411 to 0.410; quantile's stays 0.503.
  - CVaR90 LPs over the 52 test rosters take 5.1 / 13.7 / 36.5 s at S = 250 / 500 / 1,000 draws.
  - At S = 2,000 a single roster takes 1.0 s (n = 13), 3.2 s (n = 50), 9.1 s (n = 120) and 32.4 s (n = 195).

**The Gen-DFL paper** (Wang, Chen, Liang, Fioretto and Zhu, "Gen-DFL: Decision-Focused Generative Learning for Robust Decision Making", arXiv 2502.05468v2, 2 March 2026; read in full; official code at github.com/kingofspace0wzz/gen_dfl, commit c90f80c).
- **Decision rule** (eqs. 5–6). Generate-then-optimize: w\*_θ(x; α) = argmin_w CVaR_{c∼p_θ(c|x)}[f(c, w); α], solved by sample-average approximation on generator samples. Here α is the tail fraction (eq. 4), so the paper's α = 0.1 is this project's α = 0.9. The official code solves a risk-neutral sample average instead and uses α only in its loss and metrics. This plan follows the paper.
- **Regret and loss** (Section 4.2). Regret_{θ,p}(x; α) = CVaR_{p(c|x)}[f(c, w\*_θ) − f(c, w\*); α], the tail of the per-scenario excess loss over the true CVaR-optimal decision w\*. Training minimizes β · E_x[Regret_{θ,q}(x; α)] + γ · ℓ_gen(θ) (eq. 7), where q is an auxiliary model fitted to the available data and then held fixed as a proxy for p. Theorem 5.1 bounds the proxy's error by K_q · E_x[W1(p, q)]. Appendix A.1 sets K_q = 2L_f, but its proof drops CVaR's 1/α factor (the correct constant is 2L_f/α, 20·L_f at α = 0.1), and it bounds a difference of CVaRs, the official code's form, rather than the CVaR of the difference defined in Section 4.2.
- **Surrogate.** Because w\*_θ cannot be differentiated, training uses a contrastive surrogate over a set S of other decisions (negative samples).
  - As printed (Section 4.2), it sums over w^s ∈ S the generator-CVaR of f(c, w^s) − f(c, w\*). Minimized, that sign would favor the negative samples. The contrastive losses it cites (Mulamba et al. 2020) use the target's cost minus the negative's.
  - The official code takes the maximum over a growing pool of plans of CVaR_θ(target) − CVaR_θ(pool plan), a difference of CVaRs with the sign that favors the target (`contrastiveMAP`).
  - The two forms behave differently here. Every plan that sends the whole fleet loses 4(D − F) + 5·Idle, so the difference of CVaRs is flat where every county is short in the tail, while the tail of the per-scenario difference L(y\*) − L(y) = 5(Idle(y\*) − Idle(y)) is not.
- **Theory.** Theorem 5.4 (proved as Theorem A.8 in Appendix A.3, pp. 16–19) bounds the regret gap between point-prediction DFL and Gen-DFL by terms that grow with ‖Var[c|x]‖, with d_x + d_c through the point predictor's bias, O(√((d_x + d_c)/n)/α), and as α falls. It is an upper bound, not a guarantee of a gain. It assumes Lipschitz losses and, inside the proof, objectives strongly convex in w (p. 19) and a second-order Taylor expansion of f in c (p. 18); the piecewise-linear CVaR program here satisfies neither.
- **Experiments.**
  - Synthetic portfolio, fractional knapsack and shortest path (n = 320 training samples), real energy-cost-aware scheduling, and COVID-19 hospital beds (w ∈ ℝ⁷).
  - Baselines: two-stage, SPO+, NCE, MAP, pairwise, listwise and Diff-DRO.
  - Generator: a conditional normalizing flow. The paper calls the framework model-agnostic, and its flow beat a VAE in an ablation (Figure 5).
  - Settings: γ = 1 (p. 6), and β = 10 and learning rate 10⁻³ for Gen-DFL (Table 2). Table 2's Gen-DFL row for shortest path lists learning rate 10⁻³, σ = 20 and d = 50, against 10⁻¹, σ = 5 and d = 25 in every baseline row and in Appendix C.2, while Table 1's caption says σ = 20 for every task, so the shortest-path comparison may put Gen-DFL and the baselines on different settings.
  - Metric: the average relative regret E_x[CVaR_p[f(c, ŵ) − f(c, w\*); α] / E_p[f(c, w\*)]].
- **What the results show.**
  - Table 1 compares methods at α = 1, which is expected regret, not CVaR. The evidence across risk levels is curves for Gen-DFL variants without baselines (Figures 6 and 7 are portfolio; Figure 3 does not name its task).
  - Gains are large on portfolio and shortest path (13.36 against SPO+'s 81.78 at degree 8, subject to the Table 2 inconsistency) and on the real energy task (1.09 ± 0.09 against Diff-DRO's 1.49 ± 0.12; p = 0.003 and 0.004 against two-stage and SPO+, Table 3).
  - On knapsack the p-values against SPO+ and two-stage are 0.43–0.95 (Table 3).
  - On COVID hospital beds Gen-DFL ranks fifth of eight: 16.86 ± 4.62, against Diff-DRO's 16.41 ± 3.8.
  - There is no power-outage experiment; outages appear only as a motivating example.
  - Training is about five times slower than point-prediction DFL at 200 samples (Appendix D).
- **Implication.** The paper's own evidence for CVaR decisions is thin. Because the simulation knows the true conditional law, it can score Gen-DFL directly on conditional CVaR and on the paper's own regret metric.

**Real summaries the generator is calibrated against.** They were computed on the 1,589 eligible rows and the saved rolling outputs; `simulation_calibrate.py` recomputes them.

| Summary | Real value | Role |
|---|---|---|
| Share of rows with zero excess | 0.179 | fitted |
| Median fraction out | 0.0255 | fitted |
| 90th percentile of the fraction out | 0.635 | fitted |
| Between-storm share (ICC) of logit residuals after a storm-weighted linear fit on the C3 linear design | 0.325 | fitted |
| Storm-weighted R² of that linear logit fit | 0.31 | fitted |
| Share of rows with weak forecast exposure (no 50-kt overlap, at most 52.5 kt overlapping wind) yet at least half out | 0.047 (74 rows: 50 Helene, 9 Michael, 7 Beryl, 8 in six other storms) | fitted |
| Share of 2018–2025 storms whose demand exceeds a 25% fleet | 0.57 (29 of 51) | fitted (the pipeline's fleet rule), checked with the pipeline |
| Fraction out, 25th / 75th / 95th / 99th percentiles | 0.002 / 0.176 / 0.899 / 1.0 | check |
| Share of rows at least 90% out; share capped at 1 | 0.050; 0.030 | check |
| Storm totals in crews, 10 / 25 / 50 / 75 / 90% | 0.32 / 5.2 / 22.6 / 154 / 966 | check |
| Share of total demand in the three largest storms | 0.53 | check |
| Within-storm Spearman between the rolling C3 Ridge forecast and the realized fraction (41 storms with at least 3 scored counties, in which neither the forecast nor the realized fraction is constant) | median 0.11, size-weighted mean 0.21; pooled across storms 0.41 | check |
| 11-feature Ridge storm totals, rolling: mean absolute log error; mean log ratio | 1.54; 0.88 | check |
| Binding storms at the 10% / 50% / 100% fleets | 39 / 20 / 18 of 51 | check |

The within-storm rank correlation matters. Real forecasts rank storms much better than they rank counties within a storm. A generator whose within-storm ranks are easy would flatter every allocation method.

## Questions

Each question names its primary statistic; the Metrics section defines the statistics. "Conditional CVaR" means the CVaR90 of a storm's loss under that storm's conditional outcome distribution given its decision-time features: the quantity the CVaR plan minimizes.

- **Q1. When does conditional CVaR planning improve tail loss at comparable mean cost, and when not?**
  - The comparison is with the expected-loss plan built from the same conditional model, and with the point-forecast rules.
  - It is made in three ways:
    1. the ceiling: the true CVaR-optimal plan against the true expected-loss-optimal plan;
    2. the pipeline's method: `cvar_90` against `storm_scenarios` on the same joint scenarios;
    3. a generator: its CVaR plan against its expected-loss plan.
  - Primary statistic: the paired difference in P\*_tail (the share of the achievable conditional-tail gain), with the paired difference in P\*_mean as the mean-cost guard.
  - The proposal's across-storm empirical CVaR90 gets a companion verdict.
- **Q2. When do conditional-distribution methods beat point-forecast rules?**
  - Representatives, fixed in advance:
    - random forest (`rf`) for neighbor weights, with kNN and CART reported;
    - `storm_scenarios` for joint storm scenarios;
    - the maximum-likelihood generator's expected-loss plan.
  - Each is compared with quantile regression (`quantile`, the stronger point rule on real data and the decision-focused one); Ridge is reported too.
  - Primary statistic: the paired difference in P\*_mean.
- **Q3. Does Gen-DFL's decision-focused training add value?** First beyond the same generator fitted for likelihood alone, and second beyond quantile regression as a decision-focused point predictor (Ban and Rudin).
  - Every arm plans with the same fixed allocation models and is scored on the same metric: conditional CVaR90.
  - Primary statistic: the paired difference in P\*_tail between the generator fine-tuned with Gen-DFL's contrastive CVaR loss in the official code's form (G2-s, below) and the maximum-likelihood generator (G0). Both are planned by the CVaR90 LP, with the P\*_mean guard, at the 50% and 100% fleets, and at 25% if the pilot's probe passes.
  - Reported beside it:
    - the paper's own metric, the average relative CVaR regret;
    - the paper's printed form of the surrogate (G2-r);
    - fine-tuning on realized decision loss (G1), judged on its own training target, mean loss;
    - the 80% maximum-likelihood start, the same-data control for fine-tuning;
    - a perfect-proxy best case.
- **Q4. How do the answers to Q1–Q3 change with the stress factors?** The factors are forecast noise, surge type and rate, cross-county correlation, fleet scarcity, training sample size and a distribution shift.
  - Primary statistics: the cell-minus-base paired differences in the Q1–Q3 statistics, and the change in each verdict category.

## The declared generator

### Layout: real rosters, permuted seasons, simulated outcomes

Each replication keeps the real table's 68 storm rosters: their 1,663 county rows, the 11 base features, the PW and HX features and customers served. Only the outcomes and the calendar are new.

- **Rolling layout** (the main grid).
  - The 68 storms are assigned to seasons 2015–2025 by a uniformly random permutation that keeps the real number of storms per season (3, 5, 8, 4, 6, 13, 8, 6, 5, 7, 3).
  - The 2018–2025 test seasons therefore hold 52 storms. Each replication tests a different random 52 of the 68 rosters, so results average over which storms are test cases rather than resting on Florence, Ian and Milton being among them.
  - Every datetime column of a storm moves by whole years into its new season. Storm IDs become `SMkkYYYY`, unique across seasons. The real storm ID is kept only in the truth sidecar.
  - Re-dated windows still close before the next season's first decision, so `allocation_backtest.forecast_design`'s chronology guard holds.
- **Fixed layout** (the Gen-DFL harness).
  - A random 39 storms go to seasons 2015–2020 (training, the real counts), 14 to season 2022 (validation) and 15 to season 2023 (test). These are the sizes of the pipeline's own fixed split.
  - `rolling_evaluation.run(..., seasons=[2023])` then fits on the training storms, selects hyperparameters on the validation storms, refits on both and scores the test storms. This is the pipeline's protocol for one test season.
- **Rows and files.**
  - Every row is eligible: flags 0/0/1, empty `feed_gap`, background 0, peak = excess, and an integer label at most customers served.
  - The features file holds `storm_id`, `fips_code`, `pw_peak_kt` and `ha_q90_frac`, re-keyed to the new IDs. It is written without a sidecar and always passed as `features_path`.
  - The truth sidecar holds the layout map, the cell's parameters and the seeds. The models never read it.

### Mechanism

Inputs per real row (never altered):
- PW_i = `pw_peak_kt`;
- O50_i = `max_50kt_overlap_share`;
- A_i = `fcst_closest_approach_km`;
- H_i = log10(min(`ha_q90_frac`, 1) + 1e-4), the pipeline's `ha_q90`;
- N_i = customers served;
- weak_i = 1 when O50_i = 0 and `max_overlapping_forecast_wind_kt` ≤ 52.5, the real diagnostic's weak-exposure flag. It covers 63.0% of the 1,663 real rows (62% of the eligible ones).

For storm s and county i:

1. **Forecast error between the features the methods see and the true drivers.** This is Berkson error: reality scatters around the forecast, independent of it.
   - a_s ~ N(0, (κ_F σ_a)²) and b_i ~ N(0, (κ_F σ_b)²);
   - PW\*_i = PW_i · exp(a_s + b_i);
   - W\*_i = max(PW\*_i − 34, 0)² / 100.
2. **Index.** η_i = β0 + λ (β_W W\*_i + β_O O50_i + β_A log(1 + A_i) + β_H H_i + β_N log N_i).
3. **Heavy-tailed shocks.**
   - ε_s = τ √ρ · t_s and e_i = τ √(1 − ρ) · t_i, with t a Student-t with ν degrees of freedom scaled to unit variance;
   - ε_s is shared by every county of the storm, which gives the cross-county correlation.
4. **Rare surges.**
   - Storm-wide: J_s ~ Bernoulli(π_S) adds Δ_S to every county.
   - Surprise: K_s ~ Bernoulli(π_U). When K_s = 1, each weak county surges independently with probability q_U and gains Δ_U. This is the real failure mode of Helene's inland counties, Beryl's Harris County and Michael: heavy losses where the forecast looked weak, concentrated in a few storms. It is within-storm heterogeneous, so it can create the idle-crew tails in which CVaR planning matters.
5. **Structural zeros.** Z_i ~ Bernoulli(logistic(γ0 − γ_W W\*_i)): a county outside the realized wind field has no excess outage.
6. **Outcome.**
   - f_i = (1 − Z_i) · logistic(η_i + ε_s + e_i + Δ_S J_s + Δ_U K_s G_i weak_i), where G_i ~ Bernoulli(q_U);
   - the label is round(f_i N_i).

**Declared constants** (round values, not fitted):
- σ_a = 0.12 and σ_b = 0.20, with κ_F = 1 in the base;
- ν = 5;
- π_S = 0.05, Δ_S = 1.5;
- π_U = 0.05 and q_U = 0.5: about 3.4 of 68 storms have K_s = 1, and about 1.1 of them have five or more surge-hit weak counties (23 of the 68 rosters have no weak county). The real table has 3 of 65 storms with at least five weak-and-half-out rows, but in calibrated simulations such storms come mostly from the other noise terms, not from surprise surges. `calibration.json` reports the share of simulated weak-and-half-out rows that surprise surges create;
- Δ_U = 5.0;
- γ_W = 1.0.

**Anchor slopes.** (β_W, β_O, β_A, β_H, β_N) come from one storm-weighted least-squares fit of logit(clip(f, 0.001, 0.999)) on (W from the observed PW, O50, log(1 + A), H, log N) over the eligible real rows. They are frozen in `calibration.json`.

**Calibrated parameters:** β0, the slope multiplier λ, τ, ρ and γ0. q_U is declared, not calibrated: no fitted target moves with it (the surprise share changes by about 0.01 between q_U = 0.02 and 0.95), so a free search leaves it unpinned: with R² fitted, the plan review's searches ended anywhere from 0.00 to 0.73, and an endpoint at 0 would switch the surprise surges off.

### Calibration

- **Fitted targets.** The seven rows marked "fitted" above. Each is computed by the same function (`calibration_summaries`) on the real table and on simulated tables.
  - The storm-weighted R² of the C3 linear logit fit is fitted because the other six do not separate the slope multiplier λ from the noise scale τ: with those six alone, a world with λ near 0.1 and R² near 0.08 passes every acceptance test. It comes from the same weighted least-squares fit as the ICC. `calibration.json` records λ and the simulated R².
  - The binding share uses the pipeline's own fleet rule without the policies. For each test season y in 2018–2025, the 11-feature Ridge alpha is chosen from `regression.ALPHAS` by validation RMSE in customers on season y − 1, with the Ridge fitted on the seasons before y − 1 (`allocation_backtest.ridge_fraction_forecast` given the validation rows). The Ridge is then refitted at that alpha on all seasons before y, and each storm's fleet is 25% of its summed forecast in crews (`baselines.fleet_budgets`). On the real table this reproduces the eight selected alphas and all 52 saved fleets exactly (29 of the 51 scored storms binding); a closed-form version takes about 0.02 s per table. It is checked afterwards with the full pipeline.
- **Search.**
  - Each evaluation simulates 10 label sets on the real layout with common random numbers.
  - The discrepancy is Σ_k ((mean_k − real_k) / scale_k)², with scale_k = max(0.1·|real_k|, the simulation SD).
  - Nelder–Mead runs on transformed parameters (ρ on the logit scale, τ and λ on the log scale) from two declared starts: (a) β0 = the anchor fit's intercept (frozen in `calibration.json` with the slopes), λ = 1, τ = 2.5, ρ = 0.3 and γ0 = −1.5; (b) the same with τ = 3 and ρ = 0.7. Each start uses an explicit initial simplex with steps 0.5, 0.3, 0.3, 1.0 and 0.5 in (β0, log λ, log τ, logit ρ, γ0); scipy's default simplex barely moves log λ from 0. Each restarts from its best point with half the steps until a restart improves the objective by less than 1%, with at most 2,000 evaluations per start. The endpoint with the lower objective is kept, whatever the acceptance labels say. `calibration.json` records every restart's objective and both endpoints.
- **Acceptance.**
  - A fitted target matches when its simulated mean is within ±20% of the real value, or the real value lies inside the 5–95% band of the 10 simulated tables.
  - Each check is labeled "matches" (within ±30% or inside the band) or "differs".
  - The final parameters are verified on 10 full rolling runs (primary setting), which give the pipeline's own binding share, storm-total errors and within-storm Spearman. These check runs use the pilot seed root. Only their fleets, realized demand and forecasts are read; their policy results are not read.
  - Misses are reported as known differences. They are not chased: the mechanism has to resemble the real data's marginals, not reproduce its policy results. P values are never a calibration target.
- **Holding the noise's mean and variance fixed across tail cells.** For the tail cells T0, TC and TS (below), τ and β0 are re-solved in closed form so that the pooled mean and variance of the non-forecast logit noise (ε + e + surge terms, over all 1,663 real rows) equal the base's: τ² = τ_B0² + V_B0 − V and β0 = β0,B0 + M_B0 − M. Here M = Δ_S π_S + Δ_U m and V = Δ_S² π_S(1 − π_S) + Δ_U² m(1 − m), with m = π_U q_U w̄ and w̄ = 0.630, the weak share of the rows. The scaled Student-t has unit variance for ν > 2, so no simulation is needed. Those cells then change the shape of the tails, not their location or scale. Forecast noise changes variance by design; its effect on the outage level is removed by re-solving β0 (next item). The correlation cells split a fixed τ² by construction.
- **Holding the outage level fixed across forecast-noise levels.** For F−, F+ (both layouts) and the shifted seasons of S, β0 is re-solved once, by simulation with common random numbers on the real layout, so that the mean fraction out over all real rows equals B0's. The Berkson error is multiplicative and W\* is convex in PW\*, so E[W\* | PW] otherwise rises with κ_F: at κ_F = 2 the mean fraction out rises by about a third and storm totals more than double. The re-solved β0 and each cell's other marginals are recorded in `calibration.json`.
- **The in-family control (I0).** This is the learned generator's own family (Family, under Generator arms) fitted by maximum likelihood to the eligible real rows on the standardized C3 linear design. It is frozen in `calibration.json`. It is not calibrated to the targets; its summaries are reported.

### The true conditional law and the references

- Given a storm's observed features, the declared mechanism is sampled forward: forecast errors, then shocks, surges, zeros and outcomes. This is exact ancestral sampling of the true conditional law, with no posterior to compute.
- Every reference plan and every score uses fresh draws that are independent of the table's labels: these are the proposal's independent test cases.
- In the shift cell, storms in shifted seasons are sampled from the shifted mechanism.

### Separation from the learned models

The declared mechanism has a logit link, structural zeros, Student-t shocks, two surge types and Berkson wind error. None of the evaluated methods is fitted from it except as data. The learned generator's family is different: a log-scale Gaussian with a Gaussian exchangeable copula. Gen-DFL is therefore never handed the true family, except in the in-family control I0: the learned family with its draws clipped at zero and at full outage and rounded to whole customers. About 12% of I0 draws are censored (about 6% clipped at zero, 1% rounded to a zero label and 5% at full outage), and the Gaussian likelihood treats them as exact, so maximum likelihood is not consistent there. In a check it converged to a σ about 10% too small and to 0.8 quantiles of the fraction about 15–20% too low. I0 is the least-misspecified case available, not a correctly specified one. The anchor slopes are a calibration device fixed before any evaluated method sees simulated data.

### Seeds and common random numbers

- Root: `numpy.random.SeedSequence(20261119)`. Streams are keyed by (replication, stream) and, for per-storm draws (streams 1–4 and 6), also by the storm's real roster index (0–67 in the real table's order) and a copy index (0 for originals, 1 for N+ twins). They are never keyed by a storm's position or new ID in a layout, so a storm's labels and its reference, validation and scoring draws come from the same base variates in every cell that contains it, and are identical wherever that storm's mechanism is B0's, as for N−'s kept storms and N+'s originals. Every cell draws every base variate whether or not it uses it (for example the Student-t's chi-square in T0 and both surge uniforms). N−'s halving uses its own sub-stream of stream 0. The calibration search and the β0 re-solves use their own root, 20261121, so neither the main runs nor the calibration check runs (pilot root) reuse the draws the parameters were fitted to. The streams are:
  - 0: layout;
  - 1: labels;
  - 2: reference planning draws;
  - 3: validation draws;
  - 4: scoring draws;
  - 5: generator training (torch seeds derived from it);
  - 6: generator sampling for plans.
- The cell is not part of the key. Replication r therefore uses the same permutation and the same base normals and uniforms in every cell, and cell parameters transform them. Surges are coupled monotonically (U < π), so a cell with more surges contains the base's surge storms.
  - N− keeps a random half of each season's storms of the base layout.
  - N+ adds twins to the base layout.
- All generator arms share stream 6 per storm, so arm contrasts are paired on the same base draws.
- Pilots use the root 20261120, and their outputs are never results.
- Forests keep the pipeline's `random_state=0`. The pipeline's bootstrap keeps `SEED = 0`.

## Design

### Stress factors and levels

The design is one factor at a time around a base case (cell B0). Fleet scarcity is crossed with every cell inside each run, because the pipeline scores several fleet settings from the same fits.

| Factor | Levels (base in bold) | Cells |
|---|---|---|
| Fleet scarcity: the pipeline's settings, a fraction of the 11-feature Ridge forecast, refitted on simulated labels | 10%, **25%**, 50%, 100% in rolling B0; 25% and 100% in the other rolling cells; 25%, 50% and 100% in every fixed-layout cell | all |
| Forecast noise κ_F | 0.5, **1**, 2 | F−, F+ |
| Tails and surges, at fixed non-forecast variance | Gaussian with no surges (T0); **ν = 5, π_S = 0.05, π_U = 0.05**; surprise surges ×3, π_U = 0.15 (TC); storm-wide surges ×4, π_S = 0.20 (TS) | T0, TC, TS |
| Cross-county correlation ρ | ρ_cal/4, **calibrated (ρ_cal)**, (1 + ρ_cal)/2, both fixed after calibration and recorded in `calibration.json` with the simulated ICC at each level | R−, R+ |
| Training storms | half: ⌈c/2⌉ of each season's c storms, 37 of 68 (N−); **real counts**; doubled by twins with independent outcomes, in the same season, scored on originals only (N+) | N−, N+ |
| Distribution shift | **none**; seasons 2021–2025 drawn with κ_F = 2 and π_U = 0.15 (S), analyzed on test seasons 2021–2025 | S |
| Generator family (Gen-DFL harness only) | **declared**; in-family control (I0) | I0 |

R+ raises the simulated ICC only a little (by about 0.04 at ρ_cal = 0.82 in the plan review), because the county-level wind error, structural zeros and surges remain. If ρ_cal exceeds 0.95, R+ is not run and is reported as not run.

Why one factor at a time:
- A full factorial over five three-level factors would need more than 200 cells.
- The questions ask where each mechanism switches a verdict, which one-at-a-time contrasts with common random numbers answer directly.
- Interactions are tested only where theory points: fleet × every factor.

Storm-wide surges (TS) are included because the mechanism predicts they are nearly decision-neutral. They raise every county together, so in surge scenarios every county is short and plans differ little. Surprise surges (TC) are predicted to matter.

### Cells and replications

| Harness | Cells | Replications | Fleets |
|---|---|---|---|
| Rolling layout (Q1, Q2, Q4) | B0 | 30 | 10/25/50/100% |
| Rolling layout | F−, F+, T0, TC, TS, R−, R+, N−, N+, S | 20 each | 25%, 100% |
| Fixed layout (Q3, Q4) | B0 | 30 | 25/50/100% |
| Fixed layout | TC, F+, I0 | 20 each | 25/50/100% |

That is 230 rolling and 90 fixed-layout replications. R is fixed here, not adapted to results. Beside each Q3 verdict, the report prints the replication SD of the paired difference and of its ΔP\*_mean guard, and the smallest true difference at which the comparison would favor the first arm with probability 0.8 (the first condition of "adds value"; a mean guard can still fail), max(δ + 0.84·SE, (t_{R−1,0.975} + 0.84)·SE), where SE = SD/√R and t_{R−1,0.975}·SE is about the half-width of the widened interval (see Intervals), computed from the main runs. Two pilots precede the runs: a 5-replication rolling pilot of B0 (Day 3) measures runtime and the SAA error, and a 3-replication fixed-layout pilot of B0 (Day 4) measures runtime, runs the gradient probe, chooses β and applies the stop rule. Neither sets R; R changes only through the runtime-driven shrinkage order.

### Train, validation and test structure

- **Main grid: the pipeline's rolling split on the permuted layout.**
  - Test seasons are 2018–2025.
  - Each test season's models are fitted on all earlier seasons, and every hyperparameter is chosen on the season before under the primary setting, exactly as in the real evaluation.
  - Why:
    - the simulated conclusions are then about the procedures the real results came from, including per-season selection on one realized outcome per storm;
    - each replication gives 52 test storms whose rosters are new to the models, as real test storms are;
    - permutation removes the dependence on which storms happen to fall in 2018–2025.
- **Gen-DFL: the fixed layout.** One training per replication and per fleet bounds the cost of fine-tuning, which would otherwise be paid eight times per replication. The validation storms choose the pipeline's hyperparameters.
- **Early stopping for the decision-focused arms.** These arms hold out a fixed random 20% of the fitting storms (whole storms, never rows), as the Gen-DFL notes require.
- **Independence.** Scoring draws are independent of every training outcome, so test outcomes are independent of training data given the features.

## Methods

### Policies that run unchanged

- **All 13 rolling policies plus perfect foresight.**
  - `unconditional` (the P anchor), `size_only`, `practitioner`;
  - `ridge` and `quantile` (point rules on the linear C3 design);
  - `knn`, `tree` and `rf` (expected loss over Lecture 10 weights on the neighbor C3 design);
  - `storm_scenarios` (expected loss over joint historical-storm scenarios);
  - `cvar_80`, `cvar_90`, `cvar_95`, and `robust` (Bertsimas–Sim);
  - `oracle`.

  They run through `rolling_evaluation.run` on the simulated table and features file, because the simulated table follows the 61-column schema and every rule (eligibility, fleets, selection, tie-breaking, scoring) is data-driven.
- **Runtime patches**, applied inside each worker and nowhere else:
  - the vectorized `expected_loss_dispatch` (it agrees with the original to 5.5e-14 on 3,000 random problems);
  - reduced grids: kNN k ∈ {10, 25, 60}; CART (2, 5), (3, 10), (None, 10); forest (3, 8, 0.5) and (None, 8, 0.5) with 100 trees;
  - `SCENARIO_BANDWIDTHS = (None, 1.0)` and `ROBUST_GAMMAS = (1, 4)`;
  - `BOOTSTRAP_DRAWS = 200` in both `rolling_evaluation` and `rolling_paired`;
  - the frontier and whole-crew analyses stubbed out;
  - `setting_names` restricted to the cell's fleets.

  A fidelity check runs the patched pipeline once on the real table (primary setting, output outside `storm_join/results`). It reports every policy's P against the saved main run. The reduced grids change some selections, so differences are expected; they are reported, not gated.
- **Not run.**
  - The frontier and whole-crew MIPs (cost, 60 s limits; not needed by any question).
  - The SPO+ experiments: their oracles work only at the fixed 25-crew fleet, SPO+ is not Fisher-consistent for the 4:1 loss, it did not beat squared error on real data, and the proposal set it aside.
  - The fixed-25-crew settings and the cost-ratio settings: the cost ratio stays at 4:1 here, and the real-data sensitivities cover it.

### Allocation models held fixed

Every conditional distribution (neighbor weights, joint scenarios, generator samples, true-law draws) feeds the same three solvers:
- `expected_loss_dispatch`, the exact separable expected-loss plan with proportional tie sharing;
- `risk_allocation.mean_cvar_allocation` at α = 0.9, with risk weight 1 and tie weight 1e-6 on the mean. Its result is passed through `rolling_evaluation.tie_broken`, which returns the same model's expected-loss plan whenever that plan is also CVaR-optimal (tolerance 1e-7);
- `baselines.capped_dispatch` for point forecasts. This is exactly what the CVaR LP and the tie rule return for a one-scenario distribution, so point predictors are also "held to the same allocation model".

Plans are continuous crews. Every plan uses the pipeline's fleet B_s for its storm and setting.

### Generator arms (computed after each run from the captured season blocks)

**Architecture.**
- A wrapper on `rolling_evaluation.storm_losses` captures (setting, block, fleets, plans) for every test season. `run` calls it once per season and setting; `select`'s calls carry only `{"plan": …}` and are skipped.
- The generator arms are fitted on each captured block's fitting arrays, after `run` returns:
  - `block.linear.fit_x`, the C3 linear design, whose first column is log(1 + customers);
  - `block.fit_fraction`, `block.fit_storms` and `block.fit_prior`. A fit on a subset of the fitting storms (the 80% start, and the decision-focused arms' NLL term) uses fresh storm weights over that subset (`regression.storm_weights`), never a slice of `block.fit_prior`.
- They are planned for the block's query rosters at the captured fleets. The run's selections (`summary["selections"]`) supply the 11-feature Ridge alpha and the bandwidth. `quantile_fleet` re-selects its own penalty (Ban–Rudin arms) on the pipeline's selection split, rebuilt from the table because the capture skips `select`'s calls: fitted on the eligible rows of the seasons before the validation season and validated on that season's scored rows.
- The pipeline therefore needs no subclass and no change to `POLICIES`. Realized-label results for the extra arms come from calling `storm_losses` and `bootstrap_summary` on them.

**Family** (the Gen-DFL research recommendation; the paper's normalizing flow is rejected under "Considered and rejected").
- Per storm, u_i = log(f_i + 10⁻⁴) = μ(x_i) + σ(x_i) (√ρ z_s + √(1 − ρ) e_i), with z and e standard normal.
- μ and log σ are linear in the 13 storm-weight-standardized C3 linear features, and ρ = sigmoid(r): 29 parameters in all.
- The log-likelihood is exact (the exchangeable correlation matrix has closed-form determinant and inverse). Each storm's joint log-density is divided by its county count and by the number of storms, the pipeline's storm weights.
- Samples are reparameterized: f = clip(exp(u) − 10⁻⁴, 0, 1), and crews = f · N / 1000.

**Plans.** Each generator gives S_gen = 500 joint draws per query roster. Its expected-loss plan uses `expected_loss_dispatch` on the marginals. Its CVaR90 plan uses `mean_cvar_allocation` plus `tie_broken`, with its own expected-loss plan as the reference.

**Training-storm fleets.** The decision-focused arms train on storms whose fleets the pipeline never forms. A training storm's fleet B_s is the setting's fraction of an 11-feature Ridge forecast made out of season: each fitting season's storms are forecast by the Ridge fitted on the other fitting seasons, at the alpha the run selected. For each fitting season, the Ridge is refitted at the run's selected alpha (`selections[year]['ridge']`) on the other fitting seasons' eligible rows: features and fresh storm weights that sum to one over those rows come from `regression.modeling_arrays`, fractions from `regression.fraction_out(excess, regression.exposure_array(rows))`, and the forecast from `allocation_backtest.ridge_fraction_forecast`. It forecasts that season's full rosters (`group_rosters`, rows ordered storm by storm), and `baselines.fleet_budgets` turns the forecast crews (fraction × customers served / 1,000) into fleets. The captured `block.fit_prior` is never sliced, because its weights sum to one over all fitting rows, and seasons come from the table's `season` column. `forecast_design` and `Block.build` are not used here, because their chronology guard refuses fitting seasons later than the query. Training fleets are therefore formed as test fleets are, from forecasts that did not see the storm.

**Arms.** All settings below are fixed here; only β is chosen, once, in the Day-4 pilot.

- **G0, maximum likelihood (`gen_mle_el`, `gen_mle_cvar_90`).**
  - Fitted on all fitting storms by full-batch L-BFGS, at most 200 iterations with tolerance 1e-9.
  - Start: the storm-weighted mean and log-SD of u, zero slopes, ρ = 0.3.
  - Runs in both layouts. It is the "generators" family of Q2.
- **G2-s, Gen-DFL's contrastive CVaR loss in the official code's form, with a scenario proxy (`gendfl_scen_el`, `gendfl_scen_cvar_90`). The primary decision-focused arm.** Fixed layout, 50% and 100% fleets, and 25% if the pilot's probe passes (see "G2-s at the 25% fleet").
  - Starts from a maximum-likelihood fit on a fixed random 80% of the fitting storms. The other 20% (whole storms) serve for early stopping.
  - The proxy q for a training storm is the pipeline's joint storm scenarios built from the other training storms only (leave one storm out), and for a holdout storm from the training storms, at the bandwidth the run selected. It uses only fitting storms and is non-parametric. The decision term and NLL(θ) run over the training storms.
  - The target y\*_s is the proxy's CVaR90 plan at fleet B_s, with the tie rule.
  - The pool holds plans for the storm's own roster:
    - it starts with the target, the proxy's expected-loss plan and the generator's initial CVaR90 plan;
    - every 5 steps it adds the CVaR90 plan (`mean_cvar_allocation` plus the tie rule) solved on 200 detached generator samples.
  - loss_s = max over plans y in the pool of [CVaR_θ(y\*_s) − CVaR_θ(y)]. This reimplements the official code's self-contrastive loss (`contrastiveMAP`; it is not imported):
    - CVaR_θ(y) is the mean of the worst 20 of 200 reparameterized sample losses of plan y, Gen-DFL's α = 0.1;
    - the target is fixed per storm and fleet and is itself in the pool, so the loss is never negative and stops pushing once the target is the best pool plan under the generator. The code re-solves the target on 200 fresh proxy samples at each call and never adds it to the pool, so there it is a pool member only when it coincides with a stored or generated solution;
    - gradients flow only through the samples and `torch.topk`;
    - the solver runs forward only.
  - Objective: β · mean_s [loss_s / max(B_s, E_q D_s)] + γ · NLL(θ), with γ = 1 as in the paper.
  - Adam at lr 0.01, full batch, at most 60 steps. The holdout surrogate (the same loss on the holdout storms, with their own targets and pools) is evaluated every 5 steps, with patience 5, and the best iterate is kept.
  - It is fine-tuned separately for each fleet setting, because the fleet defines the decision problem.
  - Storms with B_s = 0 are left out of the decision term and of the holdout surrogate: every feasible plan is the zero plan there, so all pool plans coincide and the storm carries no decision signal, and its normalizer can be 0/0. They stay in the NLL term, and their count is recorded per fit.
- **G2-r, Gen-DFL's surrogate as printed in the paper (`gendfl_regret_el`, `gendfl_regret_cvar_90`).** Fixed layout, 25%, 50% and 100% fleets. Secondary.
  - Identical to G2-s (start, proxy, target, pool, objective, optimizer, stopping) except for the per-storm loss.
  - loss_s = the mean over pool plans y ≠ y\*_s of CVaR_θ[L(y\*_s, d) − L(y, d); α = 0.1]: the mean of the worst 20 of the 200 per-sample differences, the tail of the per-scenario regret that the paper's Regret and metric use.
  - Two choices differ from the printed equation, and both are reported as departures:
    - the sign favors the target, as in the contrastive losses the paper cites;
    - the sum over negative samples is divided by their number, so the loss's scale does not grow with the pool.
  - It has no floor at zero, as printed.
  - It runs at the 25% fleet too, because its gradient does not vanish where every county is short (L(y\*) − L(y) = 5(Idle(y\*) − Idle(y)) for plans that send the whole fleet).
- **G1, fine-tuning on the realized task loss (`gen_task_el`, `gen_task_cvar_90`).** Fixed layout, 25%, 50% and 100% fleets. Secondary.
  - Starts from the same 80% maximum-likelihood fit.
  - Minimizes β · mean_s [L(y_θ(x_s; B_s), d_s) / max(B_s, D_s)] + γ · NLL(θ), with γ = 1:
    - y_θ is the common-quantile expected-loss plan from 200 fresh reparameterized samples, with the implicit-function correction;
    - d_s is the storm's observed outcome in crews, and D_s its total.
  - This is task-based end-to-end learning (Donti et al. 2017) in Gen-DFL's β·DFL + γ·generative form. It uses exactly the information maximum likelihood uses, with exact gradients.
  - It trains for mean loss, so its verdict is on mean loss (its expected-loss plan against G0's); its CVaR90 plan is reported on the tail.
  - Adam at lr 0.01, full batch, at most 150 steps. It is evaluated every 5 steps on the holdout task loss, with patience 5, and keeps the best iterate.
  - It is fine-tuned separately for each fleet setting.
  - Storms with B_s = 0 are left out of the decision term and of the holdout task loss, as in G2-s (max(B_s, D_s) can be 0); they stay in the NLL term. `common_quantile_plan` returns the zero plan at fleet 0. Below the sum of the counties' smallest samples it returns the plan `expected_loss_dispatch` gives (in proportion to those minima), because its correction step otherwise returns negative crews.
- **G0-80, the start (`gen_mle80_el`, `gen_mle80_cvar_90`).** The maximum-likelihood fit on the same fixed random 80% of the fitting storms that G2-s, G2-r and G1 start from, planned like G0 at every fixed-layout fleet. It is the same-data control for decision-focused fine-tuning. It needs no new fit; its plans add about 20 s per fixed-layout replication.
- **G0q and G2-p, the perfect-proxy pair (`gen_mleq_*`, `gendfl_true_*`).** Fixed layout, cells B0, TC and F+, 50% and 100% fleets. Secondary.
  - G0q is the same family fitted by maximum likelihood on 100 true-law draws per fitting storm.
  - G2-p fine-tunes G0q with G2-s's loss, using the true law as the proxy: 1,000 draws give the target CVaR plan. Theorem 5.1's error term W1(p, q) is then zero.
  - Both arms see the same extra information. Their contrast is a fair test of decision-focused against likelihood training for a misspecified family given the true law at the training features. It is labeled a best case and never compared with the data-only arms as a competitor.
- **G2-s at the 25% fleet.** The fleet-scarcity check above found CVaR flat at 0.25× the median storm total, a far scarcer fleet than the pipeline's 25%. A review check used the real test storms at their saved 25% fleets, this family fitted by maximum likelihood on earlier seasons, and the saved `cvar_90` plan as target: G2-s's gradient at initialization was exactly zero only for single-county rosters and at most one other storm per seed. The pilot therefore decides. Its probe records the gradient norms of G2-s's and G2-r's losses at initialization for every training storm at the 25%, 50% and 100% fleets, counting single-county rosters as zero at every fleet, and, as a diagnostic, the gradient norm of G2-s's loss at the code's α = 1. The stop rule's gradient criteria and prediction 7 read this probe. If G2-s's gradient norm (at its own α = 0.1) at the 25% fleet is nonzero for at least 25% of training storms, pooled over the pilot's three replications (the stop rule's threshold at 100%), G2-s is fitted at the 25% fleet in every fixed-layout cell. Otherwise that fleet is reported as "not fitted: zero gradient".

**Why Gen-DFL's contrastive loss is the primary decision-focused arm** (the team's choice).
- It is the method the proposal names, in the official code's form (`contrastiveMAP` at commit c90f80c; whether that code produced the paper's tables cannot be checked from the repository), trained at the tail fraction the study scores (the worst 10% of 200 samples), as the paper's Algorithm 1 uses one risk level for the decision and the loss. The committed scripts that train `contrastiveMAP` pass α = 1, where the loss contrasts sample means, and the paper's only study of the training α uses 0.5, 0.75 and 1 (Figure 6). α = 0.1 extends the method in the direction Figure 6 favors, but the authors did not run it.
- It trains on the quantity the primary verdict scores, the CVaR of storm loss, here under the generator.
- Its proxy, the pipeline's storm scenarios, uses only fitting storms, so it adds no information the other arms lack.
- The limit of its tail form is part of the answer: its gradient vanishes where every county is short in all of its tail samples, and the pilot's probe decides whether that happens at the 25% fleet.

G2-r tests the paper's printed form, whose gradient does not vanish at scarce fleets. G1 asks whether any decision-focused signal exists in the realized outcomes, with exact gradients at every fleet. The perfect-proxy pair bounds what the contrastive loss could do with an exact proxy.

**Departures from the official code** (gen_dfl at commit c90f80c), deliberate:
- the decision rule is the CVaR LP the paper specifies, not a risk-neutral sample average;
- the loss is trained at α = 0.1 (the worst 20 of 200 samples); the committed scripts that train `contrastiveMAP` pass α = 1.0 and the argparse defaults are 1, where `contrastive.py:205` averages all 200 samples;
- the target is solved once per storm and fleet and placed in the pool; the code re-solves it at every call;
- the pool gains a plan every 5 steps; the code adds one on every call, validation calls included;
- updates are full batch over storms; the code uses mini-batches of 32;
- early stopping uses held-out whole storms; the code validates on a random 10% of the rows it also trains on;
- β comes from {0.1, 1, 10}; the code's committed portfolio scripts pass β = 100 and the knapsack default is 100 (the paper's Table 2 lists 10);
- the proxy is the leave-one-storm-out joint scenarios, not a conditional normalizing flow fitted to all rows;
- the proxy is never fitted on test storms;
- labels are never replaced by proxy means;
- the pool holds plans for the storm's own roster;
- scores are signed differences, not the code's absolute difference of CVaRs;
- the generator is a 29-parameter Gaussian copula (Family above), so the 1-D identity-flow trap does not arise.

**Departures from the paper:**
- the generator family (the paper calls the framework model-agnostic; its experiments use a conditional normalizing flow);
- β is chosen once in the pilot from {0.1, 1, 10}, which includes the paper's β = 10. The decision term here is normalized by storm scale and the NLL by county count, so the paper's scale does not carry over;
- the learning rate is 0.01 rather than 10⁻³, for a 29-parameter linear model trained full batch;
- G2-r's sign and its averaging over negative samples, above.

Gen-DFL's α = 0.1 is the project's α = 0.9.

### Ban–Rudin arms

- **`quantile` (pipeline, unchanged).** Linear quantile regression at the critical fractile 0.8 on the linear design, with storm weights and the L1 penalty chosen by validation pinball loss, then capped dispatch. It is Ban and Rudin's ERM with a linear rule for the per-customer loss: fitted on fractions with storm weights only, it weights each county's crew-scale newsvendor cost by 1/customers served, so it under-weights large counties relative to the decision loss. `quantile_fleet` corrects the weighting.
- **`quantile_fleet`** (fixed layout only), a fleet-consistent Ban–Rudin rule.
  - Quantile regression at τ ∈ {0.05, 0.1, 0.2, …, 0.8}, weighted by storm weight × customers served. The pinball loss is positively homogeneous, so this is ERM in crews.
  - Its L1 penalty is re-selected from `quantile`'s grid by the same criterion (`select_quantile_alpha`: storm-balanced validation pinball loss in customers out at 0.8), applied to the customer-weighted fit.
  - The predictions are sorted across τ per county (monotone rearrangement).
  - Per storm: τ\* = 0.8 if the 0.8 plan fits the fleet, and the remaining crews are held back. Otherwise τ\* is the level, interpolated linearly, at which the plan uses the whole fleet; below 0.05, the 0.05 plan is scaled to the fleet.
  - This matches the KKT condition of the separable expected-loss problem: one common quantile level.

### References

- **Perfect foresight:** loss 4(ΣD − B_s)⁺ per draw.
- **Plans optimal under the true conditional law** (truth-planned), for each test storm and fleet:
  - **EL\***: the expected-loss plan from S_ref,EL = 10,000 true draws (vectorized dispatch).
  - **CV\***: the CVaR90 plan from S_ref true draws. S_ref = 2,000 for rosters of at most 40 counties and 1,000 above, subject to the pilot's SAA check below.
    - The tie rule is applied first.
    - CV\* is then replaced by EL\* when EL\* has the lower CVaR90 on a separate set of 20,000 validation draws. This keeps sampling error from producing a negative ceiling, as happened in the smoke test.
- **SAA check** (pilot). On 12 test storms spanning roster sizes (5 to 195 counties) at the 25% and 100% fleets, CV\* is solved at S = 1,000, 2,000 and 4,000 (4,000 only up to 50 counties) and scored on 50,000 fresh draws.
  - S_ref per size band is the smallest S whose excess over the best plan is at most 10% of that storm's ceiling, or at most 0.05% of C(EL\*), whichever is larger.
  - If that S is too slow for rosters above 100 counties (more than 60 s per LP), S_ref = 2,000 there, and the residual SAA error is reported.

## Metrics

**Per test storm s, plan y and fleet setting**, on M = 20,000 fresh true draws shared by every plan and setting (common random numbers):
- E_s(y) = mean storm loss;
- C^α_s(y) = conditional CVaR at α = 0.8, 0.9 and 0.95, exact discrete CVaR by `risk_allocation.cvar`;
- shortage magnitude: E[Σ(d − y)⁺];
- shortage frequency: the expected share of counties short, and P(any county short);
- idle crews: E[Σ(y − d)⁺];
- crews held back: B_s − Σy;
- perfect foresight's E_s(O) and C^0.9_s(O);
- P(D > B_s) and E[D]/B_s;
- the realized loss on the table's own label, which equals the pipeline's;
- the paper's relative regret:
  - at the paper's α = 0.1 (the project's 0.9), R_s(y) = CVaR[L(y, d) − L(CV\*, d)] / E_s(CV\*), where the CVaR is the mean of the worst 10% of the per-draw differences on the shared draws;
  - at α = 1, (E_s(y) − E_s(EL\*)) / E_s(EL\*), the form of the paper's Table 1.

**Per cell and fleet, pooled over the analysis set's storms and replications:**
- mean loss E_m and conditional tail C_m (the mean over storms of C^0.9_s);
- **storm tail** K90 and K80. This is the proposal's empirical across-storm CVaR in population form: the CVaR of the loss distribution pooled over a replication's test storms (equal storm weights) and their draws. Its tail composition is reported as the effective number of storms contributing to it;
- **realized storm tail**: the empirical CVaR80 (as the real evaluation computes it, `rolling_evaluation.TAIL_LEVEL`) and CVaR90 (the same function at 0.9) across a replication's realized storm losses, one draw per storm: about 10 and 5 storms in a 52-storm analysis set, 6 and 3 in N− and S, and 3 and 1.5 in the fixed layout;
- indices, where U is the covariate-free policy:
  - P\*_mean(m) = (E_U − E_m) / (E_U − E_EL\*), the share of the achievable mean gain;
  - P\*_tail(m) = (C_U − C_m) / (C_U − C_CV\*), the share of the achievable conditional-tail gain;
  - the CVaR ceiling Γ = 1 − P\*_tail(EL\*), the share of the achievable tail gain that the expected-loss-optimal plan leaves to CVaR planning, and its mean cost 1 − P\*_mean(CV\*);
  - P_PF(m) = (E_U − E_m) / (E_U − E_O), the population analog of the project's P;
  - the realized P, recomputed from realized storm losses on the analysis set (the pipeline's summary P also covers N+'s twins and S's 2018–2020 storms);
  - a storm-normalized P\*_mean,w with weights 1/max(B_s, E[D_s]), as P_w.
- excess loss over the true optimum, E_m − E_EL\* and C_m − C_CV\*, in crew-loss units per storm;
- the paper's average relative regret at α = 0.1 and α = 1: the mean over storms of R_s (its E_x), in percent, over every storm whose denominator exceeds 1e-9 (none is expected to be left out; the count is reported). Beside it: the pooled forms Σ_s CVaR-regret_s / Σ_s E_s(CV\*) at α = 0.1 and Σ_s (E_s(y) − E_s(EL\*)) / Σ_s E_s(EL\*) at α = 1, and the share of the mean carried by the three largest R_s;
- **disclosure of effective tail sizes:**
  - 2,000 draws per storm for C^0.9;
  - the effective number of storms in K90;
  - the `effective_scenarios` the pipeline records for scenario plans;
  - 50 tail samples for generator CVaR plans;
- runtime:
  - seconds per replication by stage;
  - planning seconds per storm for each solver and scenario count;
  - training seconds per generator fit and arm.

**Analysis sets.**
- Rolling layout: all test storms. Exceptions: N+ uses originals only; N− uses its kept storms; S is analyzed on seasons 2021–2025 for its verdicts.
- Fixed layout: the 15 test storms.
- Cell-minus-base contrasts restrict both cells to the replication indices they share (0–19; B0's replications 20–29 enter no contrast, in either layout) and, within each replication, to the storms they share (S: seasons 2021–2025; N−: its kept storms; N+: the originals). The cluster bootstrap resamples the shared indices once for both cells.

**Intervals.**
- Every statistic except the paper's average relative regret is a ratio of sums pooled within the analysis set. The storm tails (K90, K80 and their realized versions) are computed within each replication and averaged over replications; their scaled differences are ratios of those averages.
- CV\* is itself a sample-average plan, so a learned plan can score slightly above P\*_tail = 1. The SAA check bounds by how much.
- 95% Monte Carlo intervals come from a cluster bootstrap that resamples whole replications (2,000 resamples, seed 0). Each percentile interval [lo, hi] around the point estimate Δ is widened to [Δ − f·(Δ − lo), Δ + f·(hi − Δ)] with f = t_{R−1,0.975} / (1.96·√((R−1)/R)): 1.06 at R = 30, 1.10 at R = 20, 1.13 at R = 15 and 1.17 at R = 12. This restores nominal coverage for a mean of R independent replications. Storms within a replication share training data, and replications are independent.
- Paired differences (two policies, or two cells for the same replication index) are computed on the same resamples.

**A secondary check of the real-data inference.** In each B0 replication, for every policy, the realized-label P and its storm-bootstrap 95% interval are recomputed from that replication's realized storm losses with `rolling_evaluation.bootstrap_summary` at the real run's 2,000 draws; the patched 200-draw interval is not used.
- Coverage is reported for two targets, each with a Clopper–Pearson interval over the 30 replications: (a) the same-storm P_PF of that replication's fitted plans; (b) B0's pooled P_PF over all replications.
- Each replication also scores 200 pseudo-realizations (one scoring draw per test storm, plans held fixed), and coverage of target (a) over them is reported with an interval that resamples replications.
- For `quantile` minus `storm_scenarios`, the report gives the coverage of the population paired difference by the realized-label paired interval, and the share of intervals that exclude zero, split by the sign of the population difference.
- The three-storm concentration of the gap is reported per replication.

This is descriptive, with no decision rule. Over 30 replications it flags only gross undercoverage (the Clopper–Pearson interval falls below 0.95 74% of the time at a true coverage of 0.80, and only 18% of the time at 0.90); the pseudo-realizations resolve target (a) more finely.

## Decision criteria

Fixed in advance. Every verdict is reported, whatever it says. Individual verdicts use unadjusted 95% intervals. The overall Q3 answer combines six comparisons, so there "adds value" also requires rejection by Holm's procedure (`candidate_report.holm`, familywise 0.05) over G2-s vs G0 in B0, TC and F+ at the 50% and 100% fleets. The p-values are two-sided cluster-bootstrap p-values (`candidate_report.bootstrap_p_value`, row 0 the point estimate) on 10,000 replication resamples with seed 0; prediction 4's p-values are computed the same way. Practical significance is guarded by the threshold δ = 0.05 (5% of the achievable gain) together with interval exclusion.

**General rule** for a paired difference Δ (A minus B) with a 95% interval [lo, hi]. The categories are tried in the order listed and the first that applies is the verdict, so exactly one applies.

| Category | Condition |
|---|---|
| favors A | Δ ≥ δ and lo > 0 |
| favors B | Δ ≤ −δ and hi < 0 |
| equivalent | −δ < lo and hi < δ (the whole interval lies inside (−δ, δ)); noted "nonzero" when the interval also excludes 0 |
| nonzero, size unresolved | the interval excludes 0 and \|Δ\| < δ, but it reaches beyond −δ or δ |
| unresolved | anything else |

**Flat tail.** If C_U − C_CV\* < 0.5% of C_U in a cell and fleet, no plan can move the conditional tail. The cell and fleet is labeled "flat", and no P\*_tail category is issued there. The ceiling is reported as "flat", which counts as "no room" wherever a rule or prediction uses the ceiling (predictions 1–3 and Q3's overall answer). Each Q1 and Q3 pair is reported as "flat", which counts as "no tail gain" in Q1 and "no value" in Q3. In Q4, "flat" is a category. Γ, the pairs' ΔP\*_tail and the absolute ceiling (C_EL\* − C_CV\*)/C_U are still reported there, without categories. If E_U − E_EL\* < 0.5% of E_U, P\*_mean is labeled "flat" and no Q2 category is issued there. A mean guard there passes when the upper bound of (E_A − E_B)/E_U, the CVaR plan (or G2-s) minus the other plan, is below 0.5%.

**Q1**, per cell and fleet.
- **Ceiling.**
  - "room" if Γ ≥ δ and lo > 0;
  - "no room" if hi < δ;
  - otherwise "unresolved".

  Its mean cost 1 − P\*_mean(CV\*) and the absolute ceiling (C_EL\* − C_CV\*)/C_U are reported beside it.
- **Learned pairs**: `cvar_90` vs `storm_scenarios`, `gen_mle_cvar_90` vs `gen_mle_el`, `cvar_90` vs `quantile`, `cvar_90` vs `ridge`, `gen_mle_cvar_90` vs `quantile`.
  - "helps at comparable mean cost": ΔP\*_tail favors the CVaR plan and the lower bound of ΔP\*_mean is above −δ;
  - "trades mean for tail": ΔP\*_tail favors the CVaR plan and ΔP\*_mean favors the other plan (ΔP\*_mean ≤ −δ and its upper bound below 0);
  - "helps the tail, mean cost unresolved": ΔP\*_tail favors the CVaR plan otherwise;
  - "no tail gain": ΔP\*_tail favors neither plan and its upper bound is below δ (the standard of the ceiling's "no room");
  - "hurts the tail": ΔP\*_tail favors the other plan;
  - "unresolved": anything else.

  The categories are tried in the order listed. The same categories describe CV\* vs EL\*. `cvar_80`, `cvar_95` and `robust` against `storm_scenarios` are reported in the same table.
- **Companion on the proposal's metric.** For each pair, the storm-tail difference ΔK90, scaled by K90_U − K90_O, is categorized by the general rule with δ (a scaled difference below 0 favors the CVaR plan): "carries over" if it favors the CVaR plan, "reverses" if it favors the other plan, and otherwise "equivalent", "nonzero, size unresolved" or "unresolved".
- **Headline.** The cells and fleets in which `cvar_90` "helps at comparable mean cost" against `storm_scenarios`, read beside the ceiling: room or no room.

**Q2**, per cell and fleet.
- Each representative (`rf`, `storm_scenarios`, `gen_mle_el`) against `quantile` on ΔP\*_mean, using the general rule.
- "Conditional-distribution methods beat point rules" if at least two of the three favor the distributional method and none favors `quantile`.
- "Point rules beat them" if at least two favor `quantile` and none favors a distributional method.
- Otherwise "mixed or equivalent".
- Comparisons with Ridge, kNN and CART, and the tail versions, are reported.

**Q3**, per fixed-layout cell and fleet.
- **Primary** (50% and 100% fleets, and 25% if the pilot's probe passes; the 25% verdicts count toward the "harms" condition of the overall answer, while Holm's six comparisons and the "adds value" route stay at 50% and 100%): `gendfl_scen_cvar_90` vs `gen_mle_cvar_90` on ΔP\*_tail, with the mean guard:
  - "adds value": favors G2-s and the lower bound of ΔP\*_mean is above −δ;
  - "trades": favors G2-s and ΔP\*_mean favors G0;
  - "tail gain, mean cost unresolved": favors G2-s otherwise (it does not count as "adds value" in the overall answer);
  - "no value": ΔP\*_tail favors neither arm and its upper bound is below δ;
  - "harms": favors G0;
  - otherwise "unresolved".

  The categories are tried in the order listed. A comparison on ΔP\*_mean alone (G1's) uses the same names without the guard: "adds value" if ΔP\*_mean favors the decision-focused arm, "no value" if it favors neither and its upper bound is below δ, "harms" if it favors G0, otherwise "unresolved".
- **Same rule against Ban–Rudin**: G2-s against `quantile` and against `quantile_fleet`.
- **Secondary**, with the same categories unless stated:
  - G2-s vs `gen_mle80_cvar_90` on ΔP\*_tail with the mean guard, and G1 vs `gen_mle80_el` on ΔP\*_mean: the proposal's ablation of decision-focused training on the same storms;
  - `gen_mle_cvar_90` vs the better of `quantile` and `quantile_fleet` (the one with the higher P\*_tail there) on ΔP\*_tail with the mean guard, at every fixed-layout fleet, reported whether or not G2-s passes the pilot (the proposal's distribution-learning comparison, in the harness where `quantile_fleet` runs);
  - for the primary pair and the Ban–Rudin pairs, the companion on the proposal's metric: ΔK90 scaled by K90_U − K90_O, categorized as in Q1's companion ("carries over", "reverses", "equivalent", "nonzero, size unresolved" or "unresolved"), with K90's effective storm count;
  - `gendfl_regret_cvar_90` vs `gen_mle_cvar_90` on ΔP\*_tail at the 25%, 50% and 100% fleets (the paper's printed surrogate);
  - `gen_task_el` vs `gen_mle_el` on ΔP\*_mean at every fleet (G1 on its own training target), with `gen_task_cvar_90` vs `gen_mle_cvar_90` on ΔP\*_tail reported;
  - `gendfl_scen_cvar_90` vs `cvar_90` (does distilling the proxy beat using it directly?);
  - `gendfl_true_cvar_90` vs `gen_mleq_cvar_90` (the perfect-proxy best case);
  - the paper's average relative regret at α = 0.1 and α = 1 for every arm, and the paired differences of G2-s, G2-r and G1 against G0 on it, with intervals and no categories.
- **Overall Q3 answer.**
  - "Gen-DFL's decision-focused training adds value beyond likelihood" if G2-s "adds value" over G0, with that comparison rejected by Holm's procedure over the six (see the preamble), in at least one of B0, TC and F+, at a fleet (50% or 100%) where the fixed-layout ceiling of that cell and fleet has room, and "harms" against both G0 and `gen_mle80_cvar_90` in no cell and fleet where it runs (the 25% fleet included, if G2-s is fitted there). The fixed-layout ceiling is Γ computed on the fixed layout's own test storms and replications with the Q1 ceiling rule; the fixed layout's references at the 25%, 50% and 100% fleets provide it. G2-s's gains at fleets without room ("adds value", "trades" or "tail gain, mean cost unresolved") are reported beside the answer and do not change it; a "harms" verdict against both G0 and `gen_mle80_cvar_90` counts toward the condition above at every fleet where G2-s runs, with or without room.
  - "Also beyond Ban–Rudin" if, in that same cell and fleet, G2-s also "adds value" over the better of `quantile` and `quantile_fleet` (the one with the higher P\*_tail there).
  - The secondary arms are reported beside it as other decision-focused forms. They never change the overall answer.
  - The in-family control is reported beside it. A G2-s gain there does not change the overall answer. It is reported with the I0 training curves, and any defect found afterwards is reported as a deviation, with the affected runs rerun in full.
  - If G2-s does not pass the pilot's stop rule, the answer is "Gen-DFL's contrastive fine-tuning was not carried out at scale", and the secondary verdicts are reported without being promoted.

**Q4**, for each factor level against B0.
- For each headline statistic, the cell-minus-base paired difference and its interval:
  - Γ;
  - ΔP\*_tail of `cvar_90` vs `storm_scenarios`;
  - ΔP\*_mean of each Q2 representative vs `quantile`;
  - Q3's primary difference.
- "The factor changes the answer" when the verdict categories of the cell and of B0, both computed on that same restriction, differ at the same fleet and the difference's interval excludes zero; "flat" counts as a category. B0's main-table verdict is not used in this comparison.
- Fleet effects are read across fleets within each cell, with the realized binding share and median E[D]/B reported per cell and fleet.
- Monotonicity across the three levels of each factor is reported, descriptively.
- I0 is reported beside B0 without a "factor changes the answer" verdict, because its marginals differ from B0's (zero share about 0.07 against 0.18, median fraction about 0.01 against 0.025).

**Predictions recorded before the runs.** Each is reported as confirmed, contradicted or unresolved by the rule given with it. A clause that cannot be checked, because its condition fails (prediction 1's R+ clause) or because its cell, fleet or arm does not run (R+ when ρ_cal exceeds 0.95, or anything removed by a shrinkage step, the stop rule or the dated cut line), is reported as not checked, and the rule is applied to the clauses that remain: prediction 1, for example, is confirmed when every checked clause is "no room". A prediction with no clause left is reported as not checked. Differences across fleets within a cell, and between two non-base cells, are paired by replication and storm and resampled like the other paired differences.
1. Γ is "no room" (including "flat") at the 10% and 25% fleets in B0 and at the 25% fleet in R+ and TS. The R+ clause is checked only if R+'s simulated ICC in `calibration.json` exceeds B0's. Confirmed if every checked clause is "no room"; contradicted if any is "room"; otherwise unresolved.
2. Γ(100%) − Γ(25%) > 0 in every rolling cell, and Γ(TC) − Γ(B0) > 0 at the 100% fleet. Confirmed if every interval lies above 0; contradicted if any lies below 0; otherwise unresolved.
3. Wherever the ceiling is "no room", `cvar_90` vs `storm_scenarios` is "no tail gain". Confirmed if every such pair is "no tail gain"; contradicted if any favors either plan on ΔP\*_tail; otherwise unresolved. Where the ceiling is "room", ΔP\*_tail(cvar_90 − storm_scenarios) < Γ/2. Confirmed if, in every cell and fleet whose ceiling is "room", the interval of ΔP\*_tail(cvar_90 − storm_scenarios) − Γ/2, on the same resamples, lies below 0; contradicted if any such interval lies above 0; otherwise unresolved. This part is not checked if no ceiling is "room". P\*_tail(cvar_90) − P\*_tail(EL\*) is reported beside it, because the pair's difference is not bounded by Γ.
4. For Γ, ΔP\*_tail(cvar_90 − storm_scenarios) and the three Q2 ΔP\*_mean statistics at the 25% and 100% fleets, TS changes no answer (storm-wide surges are decision-neutral). Confirmed if the Q4 rule finds no change and every TS-minus-B0 interval lies inside (−δ, δ); contradicted if the Q4 rule finds a change; otherwise unresolved. TC changes at least one of the five at the 100% fleet. Confirmed if the Q4 rule finds a change at the 100% fleet that survives Holm's procedure over the five (two-sided `candidate_report.bootstrap_p_value` on 10,000 replication resamples with seed 0, as in the preamble, and `candidate_report.holm` at 0.05); otherwise contradicted if all five TC-minus-B0 intervals at the 100% fleet lie inside (−δ, δ); otherwise unresolved.
5. At both the 25% and 100% fleets, ΔP\*_mean of `rf` and of `storm_scenarios` against `quantile` is larger in F+ than in F− (interval of F+ − F− above 0) and larger in N+ than in N− (interval of N+ − N−, on N−'s kept storms, above 0). Confirmed if all eight intervals lie above 0; contradicted if any lies below 0; otherwise unresolved.
6. In I0, G2-s vs G0 is "no value" at the 50% and 100% fleets, and G1 vs G0 on ΔP\*_mean is "no value" at every fleet. Confirmed if all five hold; contradicted if any is "adds value", "trades", "tail gain, mean cost unresolved" or "harms"; otherwise unresolved. Any G2-s gain over G0 is smaller in I0 than in B0, TC and F+: confirmed if, at the 50% and 100% fleets, every interval of Q3's primary ΔP\*_tail in I0 minus that cell (paired on replications 0–19 and the shared test storms) lies below 0; contradicted if any lies above 0; otherwise unresolved. I0's draws are censored, so maximum likelihood is not consistent there (see Separation from the learned models), and G2-s can gain there without a defect.
7. This is a pilot measurement, reported as such and not as a simulated result. In the Day-4 probe (gradients at initialization, single-county rosters counted as zero at every fleet, pooled over the pilot's training storms): G2-s's gradient is nonzero for at least 25% of training storms at the 25% fleet, so G2-s is fitted there; the share of training storms whose G2-s gradient is exactly zero is larger at the 25% fleet than at the 100% fleet; and G2-r's gradient is nonzero for more than half of the training storms at every fleet. Confirmed if all three hold; contradicted if the first or third fails or the zero share is smaller at 25% than at 100%; otherwise (equal zero shares) unresolved.
8. At the 25% fleet, G2-r vs G0 is not "adds value" in any fixed-layout cell; a flat fleet counts as not "adds value".

**Allowed conclusions** (methodological only, as the proposal says).
- Allowed:
  - statements about when a method can or cannot improve mean or tail loss under declared mechanisms that resemble the real data's marginals in the stated ways;
  - which mechanism (fleet scarcity, surge type, correlation, noise, data size) drives that;
  - whether the real-data pattern is consistent with those mechanisms;
  - whether the real evaluation's intervals grossly undercover under them, and how well they cover the same-storm target.
- Not allowed:
  - claims that real storms follow the declared mechanism;
  - simulated P or CVaR values used as estimates of real quantities;
  - re-scoring or re-ranking the real policies;
  - operational recommendations to utilities.
- The calibration matches marginals, not the joint law, and the mechanism is one of many consistent with them.

## Exploratory run on the real storms

After the simulated runs, the data-only generator arms run once on the real rolling evaluation. Every setting (β, steps, S_gen) is frozen from the pilot, and nothing is tuned on real outcomes.
- **Protocol.** The main run's adopted design, test seasons 2018–2025 and saved selections (`results/rolling_summary.json`). For each test season, the arms are fitted on that season's fitting storms, as the pipeline's policies are, and planned at the main run's fleets.
- **Arms.**
  - G0 (both plans);
  - G2-s at the 50% and 100% fleets, and at 25% if the pilot's probe passed;
  - the 80% start wherever a decision-focused arm runs;
  - G2-r and G1 at the 25%, 50% and 100% fleets;
  - `quantile_fleet`.

  The perfect-proxy pair cannot run on real data.
- **Scores.**
  - Realized storm loss on the 51 scored storms.
  - The realized-label P with the pipeline's storm bootstrap (2,000 draws, seed 0), and paired differences against G0 and `quantile`.
  - The realized across-storm CVaR80, as the main run reports it, and CVaR90 computed the same way.
- **Status.**
  - It is exploratory: no decision rule applies, and the realized tail rests on about five storms.
  - The main pipeline's results and policies do not change.
  - Its outputs go only to `results/simulation/real_gendfl.json`.

## Compute budget and shrinkages

These are per-replication estimates on one core, from the timings above.

| Run | Unit cost | Count | CPU-hours |
|---|---|---|---|
| Calibration search | up to 2 × 2,000 evaluations × 10 tables | 1 | 0.5 |
| Calibration check (full rolling runs) and fidelity check | about 30 s | 11 | 0.1 |
| Pilot: B0, rolling and fixed (timing, SAA check, gradient probe, β choice over 3 values for G1, G2-s and G2-r) | — | 5 + 3 replications | 2.5 |
| Rolling B0, 4 fleets: pipeline 24 s, G0 fits 15 s, G0 CVaR plans 56 s, references 250 s, scoring 25 s | about 6 min | 30 | 3.0 |
| Rolling, 9 other cells, 2 fleets: pipeline 17 s, G0 43 s, references 125 s, scoring 15 s | about 3.3 min | 180 | 9.9 |
| Rolling N+ (pipeline ×2.6) | about 4.3 min | 20 | 1.4 |
| Fixed layout, all arms (B0, TC, F+): pipeline 5 s, G0 2 s, G1 at 3 fleets 90 s, G0q 5 s, G2-s and G2-p at 2 fleets 6 min, G2-s at 25% if fitted 1.5 min, G2-r at 3 fleets 4.5 min, generator CVaR plans 90 s, plans of the 80% start 20 s, references 30 s | about 16 min | 70 | 18.7 |
| Fixed layout I0 (no perfect-proxy pair) | about 13 min | 20 | 4.3 |
| Exploratory run on the real storms (8 test seasons, all data-only arms) | about 11 min per season | 8 | 1.5 |
| Report, charts, notebook, tests | — | — | 0.3 |
| **Total** | | | **about 42 CPU-hours** |

That is about 11 hours of wall time on 4 workers: about 3.6 h for the main grid, about 5.8 h for the Gen-DFL runs, about 1 h of pilots and about 0.5 h for the real-storm run. The workers are one process per replication (`maxtasksperchild=1`) with BLAS, OpenMP and torch threads set to 1 and `STORM_JOIN_EXCLUDE_CENSORED` unset. A background job in this environment is stopped after two hours, so each harness runs as a chain of chunks. A chunk is one call of `simulation_run.py --resume`: it stops dispatching new replications once the elapsed time plus the pilot's slowest replication time exceeds 110 minutes, and exits when its workers finish. When a chunk exits, the session launches the next, until no replication remains (about 3 chunks for the main grid and 4 for the Gen-DFL runs). Each replication's outputs are written atomically. `config.json` holds one block per harness, each written before that harness's first chunk: the main grid's on Day 3, and the Gen-DFL runs' when they launch (Day 4, or 30 November under the dated cut line). Each block records the commit its harness runs, and each harness runs from a git worktree checked out at that commit, so later commits never change a running harness's code. A harness's configuration hash is the SHA-256 of its own block and of `calibration.json`, so adding the Gen-DFL block leaves the main grid's hash unchanged. A chunk refuses to start if any `storm_join/*.py` file in its checkout differs from its harness's commit. A resumed run skips a replication only when its stored hash matches, and reports a mismatch instead of overwriting. The container is ephemeral, so after each chunk `simulation_run.aggregate` rebuilds the aggregates (Outputs, including the replication and runtime logs) from the finished replications and merges them with the rows already committed (by layout, cell, replication and hash), and they are committed and pushed. A resumed run also skips replications whose rows are committed with a matching hash, so a reclaimed container loses at most one chunk of progress. Its per-replication folders (`results/simulation/runs/`, never committed) are lost with it, so for those replications the Day-5 check compares the reported numbers with the committed aggregate rows, and the Day-6 rerun compares its aggregate rows with the committed ones instead of comparing files byte for byte.

Disk:
- each replication writes a compressed storm-level file of about 0.1–0.3 MB;
- the raw rolling outputs are kept only for replication 0 of each cell;
- the committed aggregates stay under 10 MB.

**Shrinkage order.** These steps apply per harness, using each pilot's measured unit costs in place of the estimates above, and only if that pilot projects its harness above 6 h of wall time. The B0 rolling pilot (Day 3) projects the main grid and can trigger only what touches the rolling layout: steps 1, 3 and 5, and steps 2 and 4 in the rolling layout. The Gen-DFL pilot (Day 4), which runs after the main grid is launched, projects the fixed-layout runs and can trigger only step 6 and steps 2 and 4 in the fixed layout. The steps are applied in this order, and anything dropped is reported as not run.
1. R = 15 in the non-base rolling cells.
2. S_ref = 1,000 for every roster.
3. Drop the 10% fleet in B0.
4. S_gen = 250.
5. Drop cells TS and S.
6. Gen-DFL: drop G2-s at the 25% fleet, then F+, then the perfect-proxy pair, then G2-r, then reduce R to 12 in the remaining non-base fixed-layout cells, then drop G1. G0, the 80% start, G2-s at the 50% and 100% fleets and the Ban–Rudin arms always stay. If F+ is dropped, Holm's procedure runs over the four remaining comparisons.

## Outputs

Under `storm_join/results/simulation/` (all runs write only there or in scratch folders outside the repository):
- `calibration.json` and `calibration_targets.csv`: parameters, anchor slopes, the in-family fit, the real against simulated summaries with fitted/check labels and match status, both search endpoints with every restart's objective, the re-solved cell parameters with each cell's marginals and simulated ICC, the censored shares of I0 draws and the gap between I0's 0.8 quantiles and those of a maximum-likelihood fit to 40 pooled I0 tables, seeds, and the SHA-256 of the real table and features file.
- `config.json`: one block per harness (see Compute budget), each with its cells, levels, replications, fleets, S_ref, M, S_gen, grids, seed root, the plan's SHA-256 and the commit it runs. The Gen-DFL block adds the β values chosen in the pilot, the probe's shares of zero gradients per arm and fleet with its decision on G2-s at the 25% fleet, each arm's stop-rule outcome and the arms that run (after the stop rule, any shrinkage and the dated cut line). The pilot's training curves go to `gendfl_training.csv.gz`, flagged as pilot.
- `replications.csv.gz`: one row per (layout, cell, replication, setting, analysis set, policy), where the policies include perfect foresight (`oracle`) and the references EL\* and CV\*. The analysis set is `main` for every cell; B0 rows add `seasons_2021_2025` and `n_minus_kept`, and N+ rows add `n_minus_kept` (the storms the S and N− contrasts share). Each row holds, over its set: the storm count; ΣE, ΣC80, ΣC90 and ΣC95; Σw·E with w = 1/max(B_s, E[D_s]); the sums of shortage magnitude, expected share of counties short, P(any county short), idle crews and crews held back; the realized loss sum; the storm tails K80 and K90 with K90's effective storm count; the realized storm tails (empirical CVaR80 and CVaR90 of realized storm losses); Σ_s CVaR-regret_s at α = 0.1; the paper's relative-regret sums with their storm counts; and the three largest R_s at α = 0.1 and α = 1. Per (layout, cell, replication, setting, analysis set) it also holds the realized binding count, ΣP(D_s > B_s), the median of E[D_s]/B_s and the share of the realized covariate-free-to-perfect-foresight gap held by the three storms that contribute most to it.
- `inference_b0.csv.gz`: per B0 replication and policy, the realized-label P with its 2,000-draw storm-bootstrap interval, the same-storm P_PF, the pseudo-realization coverage counts, and the realized-label paired interval for `quantile` minus `storm_scenarios`. Every statistic and interval can be recomputed from these two files.
- `storms_b0.csv.gz`: storm-level metrics of cell B0 in both layouts, for figures and storm-level diagnostics: ceilings by roster size and by E[D]/B.
- `gendfl_training.csv.gz`: per fit, arm, fleet and step, the training and holdout losses, NLL, gradient norm and pool size.
- `real_gendfl.json`: the exploratory run on the real storms (section above), with its provenance.
- `simulation_summary.json`: every statistic with its interval, every verdict for Q1–Q4, the prediction checks, the inference check, the runtime table, deviations and provenance (commit, SHA-256 of this plan, `calibration.json`, the code files and the real inputs, and package versions).
- Charts:
  - `plots/15_sim_cvar_ceiling.png`: Γ and its mean cost by fleet and cell;
  - `plots/16_sim_policies.png`: P\*_mean and P\*_tail by policy and cell, at 25% and 100%;
  - `plots/17_sim_gendfl.png`: the Gen-DFL arms against Ban–Rudin and scenarios;
  - `plots/18_sim_inference.png`: realized-label against population P.
- Per-replication folders under `results/simulation/runs/`. That folder is added to `.gitignore`. After each chunk, every finished replication's `replication.json` (with its arm failures) and `runtime.json` are also collected, one line each, into `replication_log.jsonl.gz` and `runtime.jsonl.gz`, which are committed and pushed with the other aggregates, so the failure counts and runtimes the summary reports survive a reclaimed container.
- All .gz outputs are written with `gzip.GzipFile(filename='', mode='wb', fileobj=..., mtime=0)`, so neither the time nor a temporary file's name enters the header. Every wall-clock value and timestamp (runtime by stage, solver and training seconds, and the raw `rolling_summary.json`'s `seconds`) goes to a per-replication `runtime.json` (collected into `runtime.jsonl.gz`), summarized in `simulation_summary.json`. `gendfl_training.csv.gz` has no seconds column; training seconds are aggregated from `runtime.json`.

Also:
- **`notebooks/05_simulation_study.ipynb`.** It reads only the summary and the aggregates and asserts that the numbers it prints match them. It covers:
  - design and calibration;
  - the ceiling;
  - Q1–Q3 verdict tables and charts;
  - the Q4 factor matrix;
  - the inference check;
  - caveats.
- **A "Simulation study" section in `storm_join/README.md`.** One paragraph each on the design, the verdicts and the caveats ("methodological only"), plus the usage lines.

## Implementation plan

### Modules and functions (new; no existing module changes behavior)

1. **`storm_join/simulation_mechanism.py`**
   - `Mechanism` (frozen dataclass): every parameter of the declared mechanism, or the in-family parameters.
   - `Cell`: name, mechanism, optional shifted mechanism and shift seasons, storm multiplier, layout, fleets, replications.
   - `CELLS`, built from `calibration.json`.
   - `Drivers.from_rows(rows)`: per-row PW, O50, A, H, log N and weak, plus storm indices.
   - `sample_storm(mechanism, drivers, index, size, rng)`: an (S, n) array of fractions, the true conditional law of one roster.
   - `draw_labels(...)`.
   - `make_layout(real_rows, kind, multiplier, rng)`: permutation, re-dating, new IDs, twins and halving.
   - `write_table`: the real table's own 61-column header, in its order (identical to `tests/conftest.FIELDS`, which the tests use to check it). Also `write_features` and `write_truth`.
   - `calibration_summaries(rows)`: the fitted targets and checks, including the pipeline's own fleet rule for the binding share.
2. **`storm_join/simulation_calibrate.py`**
   - `anchor_slopes`, `objective` (with common random numbers), `calibrate` (two starts, explicit simplex, restarts), `tail_cell_parameters(cell)` (closed-form τ and β0), `solve_beta0(cell)` (forecast-noise and shift cells), `fit_in_family` and `censoring_report` (I0).
   - CLI: writes `calibration.json` and `calibration_targets.csv`.
3. **`storm_join/simulation_dispatch.py`**
   - `fast_expected_loss_dispatch`: a port of the scratchpad `fast_dispatch.py`, imported only by simulation workers.
4. **`storm_join/simulation_generator.py`** (torch 2.9.1)
   - `CopulaGenerator` (log-likelihood, `sample`), `StormBatch`, `fit_mle`, `fit_mle_on_draws` (G0q).
   - `common_quantile_plan`: ported from the scratchpad `checks/check_quantile_layer.py`, but sorting each storm's samples once per call and bisecting on the sorted array. The check re-sorts in each of its 80 bisection iterations, which is 6–7 times slower (0.63–0.79 against 0.10–0.11 s CPU per full-batch step over 42 storms at S = 200).
   - `finetune_task_loss` (G1).
   - `contrastive_cvar_loss` (G2-s, the official code's form), `regret_tail_loss` (G2-r, the paper's printed form) and `finetune_contrastive` (either loss, with the forward-only pool solver), ported from `checks/check_cvar_pool2.py`.
   - `out_of_season_fleets`: training-storm fleets from leave-one-season-out 11-feature Ridge forecasts.
   - `quantile_fleet_plans`.
5. **`storm_join/simulation_references.py`**
   - `reference_plans(sampler, fleet, setting, s_ref, rng)`: EL\*, CV\*, the tie and validation-choice flags, and the S used.
   - `score(plans, draws, setting)`: per-plan metrics.
   - `storm_tail(losses_by_storm, alpha)`: the mixture CVaR and its effective storm count.
6. **`storm_join/simulation_run.py`**
   - `apply_patches(fleets)` and the capture context.
   - `extra_arms(block, setting, fleets, selections, arms)`.
   - `run_replication(cell, replication, layout, root)`: simulate, run the pipeline, compute the extra arms, references and scores, then write `storms.csv.gz`, `replication.json`, the training log `training.csv.gz` (fixed layout: per fit, arm, fleet and step, the rows that `gendfl_training.csv.gz` collects) and `runtime.json`. Each extra arm runs in its own try/except; a failure is recorded in `replication.json` and does not discard the other arms. Contrasts involving a failed arm use only the replications in which both arms ran, and failures are counted in the summary.
   - `main`, with `--cells --replications --layout {rolling,fixed} --workers --output-dir --pilot --resume`. With `--resume` it runs one chunk (see Compute budget): it skips every replication whose output exists, or whose rows are committed in the aggregates, with a matching configuration hash, reports a mismatch instead of overwriting, and stops dispatching new replications by the 110-minute rule.
   - `aggregate(output_dir)`: rebuilds the aggregates (Outputs) from the finished replications and merges them with the committed rows; every aggregate row records the configuration hash it was computed under. It runs after every chunk from the first main-grid chunk on, so it is written on Day 2 with the rest of this module.
   - Provenance recording.
7. **`storm_join/simulation_report.py`**
   - `load`, `pooled`, `replication_bootstrap`, `category`, `q1`–`q4`, `predictions`, `inference_check`, `write_summary`.
8. **`storm_join/plot_simulation.py`**: charts 15–18, functions on the summary dict.
9. **`storm_join/simulation_real.py`**: the exploratory run on the real storms. It reads the main run's selections, fits the data-only arms per test season, scores them on realized outcomes and writes `real_gendfl.json`. It refuses to write inside `results/candidates` or over any main-run output.

The core simulation runs with the existing requirements plus `--with torch==2.9.1`, needed for G0, as the SPO+ modules do (they also need pyepo; the simulation does not). Matplotlib is pinned as in the other plot modules.

### Reuse

- **Tables**: `regression.read_table`, `exclusion_reason`, `capped_excess`, `storm_weights`, `standardization`, `Design`, `modeling_arrays`, `exposure_array`, `fraction_out`; in the tests, `tests/conftest.FIELDS` and `synthetic_rows`.
- **Pipeline**:
  - `rolling_evaluation.run` (unchanged), `storm_losses` (wrapped for capture), `bootstrap_summary`, `tie_broken`, `PRIMARY` and `all_settings`;
  - `allocation_backtest.ridge_fraction_forecast` and `group_rosters` (training-storm fleets, built from table rows), and `forecast_design` (layout checks only);
  - `baselines.capped_dispatch`, `quantile_fraction_forecast`, `storm_slices` and `fleet_budgets`;
  - `joint_scenarios.storm_scenarios` and `JointScenarios` (the G2-s proxy);
  - `risk_allocation.mean_cvar_allocation`, `scenario_losses` and `cvar`.
- **Analysis**:
  - `rolling_robustness.leave_one_out` and `normalized_report`, on simulated storm losses for the few-storms diagnostics;
  - the vectorized resampling helpers in `candidate_report`;
  - `fleet_sizing`'s storm-paired comparison pattern.
- **Training scaffolding** follows `spo_plus`'s patterns but imports nothing from it, because importing `spo_plus` (or `spo_oracle`) needs pyepo, which the simulation environment does not include:
  - seeded torch with `set_num_threads(1)`;
  - storm-weighted standardization by `regression.standardization(features, regression.storm_weights(storm_ids))` (`spo_plus.fit_scaler` takes a `DecisionBlock`);
  - best-iterate retention with a patience stop;
  - `recorded_environment`, copied into `simulation_run.py`.
- **Scratchpad code to port**: `sim_smoke.py` (table writing, capture, references, scoring), `fast_dispatch.py`, `checks/check_quantile_layer.py`, `checks/check_cvar_pool2.py`, `time_configs.py` (the reduced configuration).

### Tests (`tests/test_simulation.py`, `tests/test_simulation_generator.py`; about 3 minutes)

1. **Mechanism.**
   - Shapes, fractions in [0, 1], integer labels at most customers served, and seed reproducibility.
   - With ν = ∞ and no surges, the within-storm correlation of the logit noise is ρ within tolerance.
   - The zero share rises with γ0.
   - κ_F = 0 gives PW\* = PW.
   - Surges are coupled monotonically.
   - The closed-form τ and β0 of the tail cells hold the pooled mean and variance of the non-forecast noise, checked by simulation within Monte Carlo error.
   - A storm's labels and scoring draws are identical in B0, N− (kept storms) and N+ (originals) for the same replication.
2. **Layout.**
   - A permuted table passes `read_table` with its features file, and every row is eligible.
   - There is one decision per storm and IDs are unique.
   - `group_rosters` and the chronology guard of `forecast_design` pass for every season block.
   - Twins share features and season; N− keeps ⌈c/2⌉ storms per season.
   - The fixed layout gives 39/14/15 storms.
3. **Pipeline compatibility.**
   - A patched run on a small permuted synthetic table (built from `conftest.synthetic_rows`) completes.
   - The capture holds every policy for every test season and setting.
   - The patches are undone after the test, so other tests see the unpatched modules.
4. **Vectorized dispatch.** It equals `expected_loss_dispatch` on 300 random problems within 1e-12.
5. **References.**
   - EL\* equals `expected_loss_dispatch` on the same draws.
   - CV\*'s planning-draw CVaR is at most EL\*'s.
   - The validation choice falls back to EL\* when CV\* is worse.
   - P\*_mean(EL\*) = 1 and P\*_tail(CV\*) = 1.
6. **Scoring.**
   - E, the CVaRs, shortage, idle and held-back crews match brute force on a three-county example.
   - The storm-tail CVaR equals `risk_allocation.cvar` on the pooled losses with weights 1/(storms · M).
7. **Generator.**
   - The log-likelihood equals `scipy.stats.multivariate_normal.logpdf` for n = 1, 2 and 7.
   - Sample correlation is about ρ.
   - Maximum likelihood recovers in-family parameters within tolerance.
8. **Common-quantile layer.** Its plan's expected loss on the samples equals that of `expected_loss_dispatch` within 1e-12 relative on 50 instances, at binding and slack fleets. When the fleet is below the sum of each county's ⌈0.8·S⌉-th smallest sample (where the dispatch stops), the plans themselves agree within 1e-12; above it, both are optimal and may differ inside the zero-slope segment. Its gradients match finite differences within 1e-6.
9. **Contrastive losses.**
   - G2-s's loss equals the numpy value of max_j [CVaR(target) − CVaR(pool_j)] on fixed samples, and is zero when the target is the best pool plan.
   - G2-r's loss equals the numpy value of the mean over negative plans of the worst-10% mean of the per-sample differences.
   - On a constructed flat case, where no plan has idle crews in any tail sample, G2-s's gradient is exactly zero and G2-r's is not.
   - Training-storm fleets come from Ridge fits that exclude the storm's season. For the last fitting season, `out_of_season_fleets` equals within 1e-12 the fleets that `rolling_evaluation.Season` computes for that season from a block built on the earlier seasons, at the run's selections.
   - G1's objective and gradient are finite when a training or holdout storm has B_s = 0 and D_s = 0, and `common_quantile_plan` returns nonnegative crews at every fleet.
10. **`quantile_fleet`.**
    - Plans sum to the fleet when it binds and equal the 0.8 plan when it is slack.
    - Customer-weighted fits match ERM in crews.
11. **Report.**
    - The categories come out right on constructed differences.
    - Bootstrap row 0 reproduces the point estimates.
    - Identical policies give Δ = 0 and "equivalent".
12. **Determinism.** One tiny replication run twice gives byte-identical `storms.csv.gz`, `replication.json` and `training.csv.gz`; `runtime.json` and the raw rolling outputs are excluded.

The existing test suite must still pass unchanged.

### Order of work (about six working days; for example 20, 23, 24, 25 November and 30 November, 1 December)

1. **Day 1.**
   - Commit this plan first.
   - Write `simulation_mechanism.py` with tests 1–2.
   - Write `simulation_calibrate.py`; run the calibration and its check on 10 full rolling runs.
   - Commit `calibration.json` before any method is scored on simulated data.
2. **Day 2.**
   - Write `simulation_dispatch.py`, `simulation_references.py` and `simulation_run.py`, without generator arms, with tests 3–6.
   - Run the fidelity check on the real table and a 2-replication smoke run of B0.
3. **Day 3.**
   - Write G0 in `simulation_generator.py` with test 7.
   - Run the B0 pilot: 5 rolling replications with pilot seeds, measuring timing and SAA error.
   - Fix S_ref, apply any shrinkage, write the main grid's block of `config.json`, and launch the main grid overnight as a chain of chunks (see Compute budget).
4. **Day 4.**
   - Write G2-s, G2-r, G1, G0q and G2-p, `quantile_fleet` and the fixed-layout arms, with tests 8–10.
   - Run the Gen-DFL pilot: 3 fixed-layout B0 replications with pilot seeds, at all fleets, with β ∈ {0.1, 1, 10} for G1, G2-s and G2-r, plus the gradient probe for G2-s and G2-r at every fleet (see "G2-s at the 25% fleet").
   - Freeze β per arm (the value with the lowest mean holdout loss over the arm's fleets).
   - Apply the stop rule below, write the Gen-DFL block of `config.json`, then launch the Gen-DFL runs overnight as a chain of chunks.
5. **Day 5.**
   - Write `simulation_report.py` with test 11 and `plot_simulation.py`.
   - Aggregate both harnesses, apply the decision rules, and check every reported number against the per-replication files.
   - Write `simulation_real.py` and run the exploratory run on the real storms.
6. **Day 6.**
   - Write notebook 05 and the README section.
   - Run the full test suite and test 12. Rerun one replication per cell, from its harness's checkout, to confirm byte-identical outputs, excluding `runtime.json` and the raw rolling outputs.
   - The rest of the day is buffer for a failed batch.

The presentation (8 December) and the report (14 December) then have the days from 2 December on. If the team takes the Thanksgiving days differently, the days shift; the order is what matters.

**Stop rule and fallback for Gen-DFL** (the proposal allows the extension to be impractical). Each arm is judged in the Day-4 pilot on its own criteria, at its frozen β. "In at least 2 of 3 replications at the 50% or 100% fleet" means in at least 2 of the 3 replications at one and the same fleet, 50% or 100%.
- G2-s (primary) proceeds only if:
  - its loss's gradient at initialization is nonzero for at least 25% of training storms at the 100% fleet, pooled over the probe's three replications;
  - one fit takes at most 5 minutes;
  - its best holdout loss is below its starting value in at least 2 of 3 replications at the 50% or 100% fleet.
- G2-r proceeds on the same criteria, with its gradient checked at the 25% fleet as well.
- G1 proceeds only if its best holdout task loss is at least 1% below its starting value (the 80% MLE fit) in at least 2 of 3 replications at the 50% or 100% fleet.
- If G2-s fails, Q3's primary answer is "Gen-DFL's contrastive fine-tuning was not carried out at scale", reported with:
  - G0 against `quantile`, `quantile_fleet` and the scenario plans on the CVaR metric;
  - the pilot's training curves;
  - the mechanism evidence (the loss identity and the gradient probe);
  - the verdicts of whichever secondary arms passed, without promotion.
- The main grid, Q1, Q2 and Q4 do not depend on any Gen-DFL arm except G0.
- If the core runs late, the shrinkage order applies before anything else is dropped.
- **Dated cut line.** If the Gen-DFL pilot has not run by the end of 25 November, the fixed-layout runs launch on 30 November with the arms that have passed the pilot by then. Arms are written and piloted in the order G0, G2-s (with its 80% start), `quantile_fleet`, G1, G2-r, then the perfect-proxy pair (the reverse of the order in which shrinkage step 6 drops arms). An arm not ready at launch is reported as not run and is never added to finished replications. When coding runs late, arms are dropped this way before any replication count or S_ref is reduced, and the exploratory real-storm run moves to 2 December.

## Caveats

- **Only outcomes and the calendar are simulated.** Rosters, features and customers are real, so conclusions are conditional on the 68 real rosters, including a few very large ones (195, 127, 120 and 120 counties). Permutation averages over where they fall, not over roster shapes.
- **The mechanism is declared, and the calibration matches marginals.** Within-storm dependence beyond the stated ICC, the shape of the surprise surges, and the Berkson error scales are assumptions. The surprise rate rests mainly on three real storms. The surge probability q_U is assumed; the marginals do not identify it.
- **The reduced grids differ from the real protocol.** The fidelity check reports how much this moves P on real data.
- **The references are sample-average approximations.** The validation choice and the SAA check bound the error, and residual error is reported. Population scores carry Monte Carlo error from M = 20,000 draws, small relative to the paired differences.
- **The mean-cost guard compares against the expected-loss plan of the same model.** A CVaR plan constrained to comparable mean cost is not computed, so "trades mean for tail" may hide a smaller gain available at a constrained mean.
- **The decision-focused arms start from a fit on 80% of the fitting storms, while G0 uses all of them.** Against G0 this works against "adds value" and toward "harms" (most of all in I0, where maximum likelihood is closest to correctly specified), so the same-data contrast with the 80% start is reported and guards the "harms" condition.
- **The paper's theory does not cover this problem.** Theorem 5.4's proof assumes objectives strongly convex in the decision and a second-order expansion in the outcome, and the CVaR program here is piecewise linear. The simulation tests the paper's claim empirically rather than through its bound.
- **G2-s and G2-r distill a proxy fitted on the same storms.** Neither can beat the proxy's own plans by more than the parametric family's smoothing allows, which is what `gendfl_scen_cvar_90` vs `cvar_90` reports.
- **β is chosen in a pilot**, on separate seeds, before any reported run.
- **The perfect-proxy pair uses information no real method has**, and is labeled a best case.
- **The decision-focused arms run only in the fixed layout**, with 15 test storms per replication (G0 runs in both layouts). Their verdicts rest on 300–450 test storms per cell, with fresh rosters in each replication.
- **Fixed-layout precision.** With 15 test storms per replication and R = 20, the interval of Q3's primary difference in TC, F+ and I0 may be about as wide as δ, so "no value" may be out of reach there even when it is true. The report prints the smallest detectable difference beside each Q3 verdict.
- **Whole-crew plans, cost ratios other than 4:1 and the fixed 25-crew fleet are not simulated.**
- **The storm tail K90 depends on storm size more than on allocation**, and the real evaluation's realized tail rests on about five storms. Both points are part of what the inference check reports.

## Considered and rejected

- **Simulating on the real calendar, with no permutation.** It is simpler and keeps the real test set, but every replication would test the same 52 rosters, so conclusions would hinge on Florence, Ian and Milton being test storms. The permutation costs about half a day and also gives the fixed layout and the training-size cells.
- **Fully synthetic rosters and features.** More flexible for shifts, but 1.5–2 extra days and hard to make realistic.
- **A storm bootstrap with replacement across seasons.** Copies of a roster would land in training and test, a fixed-design setting that favors neighbor methods. Twins appear only in N+, within one season, and only originals are scored.
- **A full factorial design**, at more than 200 cells.
- **References at every fleet in every cell**, at 4 fleets × 11 cells. The CVaR LP dominates the cost, so non-base cells use the 25% and 100% fleets only.
- **The paper's conditional normalizing flow (the code's RealNVP).** It is the identity map for one-dimensional outputs, it has about 190,000 parameters against about 1,500 rows, and it cannot take rosters of 1–195 counties. The paper calls the framework model-agnostic.
- **Fine-tuning on realized decision loss (G1) as the primary arm.** It trains for mean loss while the primary verdict scores CVaR plans, and it is not Wang et al.'s method. It stays as a secondary arm judged on mean loss.
- **Only one form of the Gen-DFL surrogate.** The paper's printed surrogate and the official code's differ in a way that matters exactly at scarce fleets, so both run: the code's as primary, the printed one (sign corrected) as G2-r.
- **β fixed at the paper's 10.** The scales of the decision and likelihood terms differ here, so β is chosen once in the pilot from a grid that includes 10.
- **A proxy equal to the maximum-likelihood generator itself.** Circular: the target is then optimal under the generator, and the gradient is zero at the start.
- **Training on the across-storm empirical CVaR of realized losses.** It would rest on 3–6 training storms.
- **A differentiable CVaR layer through cvxpylayers.** It is a new dependency, needs S·n variables per storm per step, and is too slow for the time available.
- **SPO+ or PyEPO losses through the crew-grid oracle.** That oracle works only at the 25-crew fleet, and SPO+ is not Fisher-consistent for this loss.
- **Tuning the generator to reproduce the real P values or tail results.** That would build the findings into the simulation; P is never a calibration target.
- **Adapting the number of replications to interim results.** R is fixed in advance.
- **Calibrating q_U.** No fitted target moves with it, so a free search leaves it unpinned: with R² fitted, the plan review's searches ended anywhere from 0.00 to 0.73, and an endpoint at 0 switches the surprise surges off. The weak-county share of the three real storms with many weak-and-half-out rows cannot pin it either: those storms were selected for that property, and Michael's weak counties were far less out than its other counties.
- **A cheap proxy for the binding share inside the search.** The pipeline's own fleet rule costs about 0.02 s per table in closed form, while the proxy (a leave-one-season-out Ridge at alpha 1e-4) gives 35 of 51 binding storms on the real table, not 29.
- **Fixed correlation levels (0.1 and 0.7).** In every good fit in the plan review ρ was at least 0.67, and 0.69–1.00 once R² was fitted (0.77–1.00 with the pipeline's fleet rule), so 0.7 would not have been a more-correlated cell.
