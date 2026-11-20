# Gen-DFL: research notes for a faithful implementation in the crew pre-positioning project

Prepared 2026-11-19 for the 15.095 project "Learning to Pre-Position Repair Crews Under Storm Outage Uncertainty" (proposal: `ML_Project_Proposal.pdf` at the repository root), and checked against the full paper the same day. Scope:
- what Gen-DFL (Wang, Chen, Liang, Fioretto and Zhu; arXiv 2502.05468v2, 2 March 2026) does in the paper and in its official code;
- how it maps onto this project's fleet-constrained 4:1 shortage/idle allocation;
- Ban and Rudin (2019), the decision-focused point-predictor baseline.

Preparing and checking these notes changed no code or results in the repository. They informed the pre-registered simulation plan (`storm_join/simulation_plan.md`); where the two differ, the plan governs. The plan's review also corrected the reading of the fleet-scarcity check (sections 0 and 8.1): the check's scarce fleets are much scarcer than the project's primary 25% fleet.

## Checked against the full paper

The first version of these notes saw the paper only through search-engine excerpts. The full PDF (arXiv 2502.05468v2, 2 March 2026, 23 pages) has now been read, and every statement attributed to the paper was checked against it. "p. N" below is a page of that PDF. The findings about the official code (commit c90f80c) are kept; a few were added and are marked as checked at that commit. Corrections made:

1. **Source status.** [P] now means the full PDF, with page numbers. The "excerpts only, constants unverified" caveat and the network-access instructions were removed (Evidence labels, §1).
2. **Venue.** The PDF names no venue: p. 1 carries only the arXiv stamp. The conference venue given in the first notes, with its proceedings, poster and slide links, was removed (header, §1). The official code's README links an OpenReview forum. The unverified venue given for Diffusion-DFL was dropped too (§10).
3. **Objective.** §2.1 said f is linear in every synthetic task. The portfolio objective adds a quadratic term wᵀΣw (eq. 8, p. 6; eq. 10, p. 19). Knapsack and shortest path are linear (eqs. 11–12, p. 20).
4. **Constraints (§2.4).** As printed, the portfolio has w ∈ [0, 1]ⁿ and 1ᵀw ≤ 1, with risk in the objective, not in a constraint. The knapsack has one capacity constraint. For shortest path only w ∈ [0, 1]ⁿ is written, with no flow constraints. The COVID task is unconstrained. The code's PyEPO models differ (§2.5, §7).
5. **CVaR convention (§2.2).** The paper calls α a "confidence level" (p. 4) but defines it as the tail fraction (eq. 4). Remark A.3 (p. 13) writes a lower-tail CVaR that contradicts eq. 4.
6. **Regret (§2.6).** The main text defines the CVaR of the cost difference (p. 5). The proof of Theorem 5.1 (p. 12) uses the absolute difference of CVaRs, which is the form the code evaluates.
7. **Theorem 5.1 (§2.6, §6, §8.7).** The bound is K_q · E_x[W1(p(c|x), q(c|x))], assuming f is L_f-Lipschitz in c (p. 5). Its proof sets K_q = 2L_f (p. 12). A computed example shows the constant needs a factor 1/α when α < 1 [K].
8. **Surrogate (§0, §4.6).** The printed surrogate (p. 5, unnumbered) sums over negative decisions the generator-CVaR of f(c, wˢ) − f(c, w*). Minimized, it favours the negatives. The code's loss has the opposite sign and takes a maximum of differences of CVaRs. A secondary-source quote was replaced by the paper's own wording, and §8.3–§8.4 now call the contrastive surrogate the code's form rather than "the faithful variant".
9. **Algorithm 1 (§4.6).** It is in Appendix C.1 (p. 22). The two-step description the notes attributed to it is from Section 4.2 (p. 4). Algorithm 1 has no β, no surrogate and no solution pool.
10. **Hyperparameters (§4.5).** γ = 1 (p. 6). Table 2 (p. 23) gives Gen-DFL β = 10 and learning rate 10⁻³ in all three synthetic tasks. The code uses β = 100 for portfolio (its shell scripts) and knapsack (the script default), and its fine-tuning learning rates are 10⁻² (knapsack) and 10⁻⁴ (shortest path). Table 2's shortest-path Gen-DFL row (σ = 20, d = 50, lr 10⁻³) conflicts with the baseline rows and the text (σ = 5, d = 25, lr 10⁻¹; p. 22). Table 1's caption states σ = 20 for every task.
11. **Metric (§5.4).** The metric is E_x[CVaR_p[f(c, ŵ*) − f(c, w*); α] / E_p[f(c, w*)]] × 100% (p. 7). Table 1 uses α = 1, that is, expected regret. Real-data tasks are scored on a trained proxy q. All results at α < 1 are curves for Gen-DFL variants, with no baselines (Figs. 3, 6, 7; Figs. 6 and 7 are portfolio, and Fig. 3 does not name its task). The smallest training α the paper reports is 0.5 (Fig. 6).
12. **Baselines (§5.3).** Added:
    - pairwise and listwise ranking losses (Mandi et al. 2022), which are Table 1 columns;
    - the robust-optimization baselines and the VAE ablation of Fig. 5.

    Diff-DRO is now confirmed as Ma, Ning and Du (2024, arXiv:2406.16571; pp. 7 and 10). The code has none of Diff-DRO, the robust-optimization baselines or the VAE.
13. **Results (§0, §5.5).**
    - Knapsack p-values are 0.43–0.95 (Table 3, p. 23), so no knapsack difference is significant. At knapsack degree 6, SPO+ is best and Gen-DFL third.
    - On shortest path at degree 2, the p-value against SPO+ is 0.085.
    - Table 3 has no COVID row and does not name its test.
    - On COVID, Gen-DFL ranks fifth of eight. Diff-DRO's ± value there is printed as 3.8, not 3.80.
14. **Experiments (§5.2).**
    - The energy data source is now given: Ifrim et al. (2012) and CSPLib problem 059 (p. 6).
    - The COVID problem is a separable over- and under-provision cost with no coupling constraint (Appendix B.5, p. 21).
    - "Added in a later version" became "present in v2; v1 not re-checked".
    - Appendix C.2 calls d the "input dimensionality", but d = 50 is the number of assets or items.
15. **Theorem 5.4 (§0, §6).**
    - Its statement assumes only Lipschitz continuity (p. 6). The proof (pp. 17–19) also assumes Lipschitz constants in w and in c, a second-order Taylor expansion in c, and that J_gen and J_pred are "α-strongly convex in w" (p. 19). The convexity modulus reuses the symbol α, and the 2L_w/α factors come from it.
    - It is an upper bound on the gap. It does not show that the gap is positive.
    - The rate is printed as O(√((d_x + d_c)/n/α)) on p. 6 but as O((1/α)√((d_x + d_c)/n)) on pp. 17 and 19.
    - A computed example shows the proof's stability step gives √(2T/μ), not 2T/μ [K].
16. **Training cost (§4.6, §5.5).** Appendix D (p. 22): Gen-DFL is about 5× slower than Pred-DFL at 200 generated samples and up to 20× slower at 800. One portfolio run took 8 minutes for Pred-DFL against 40 minutes for Gen-DFL, on an Apple M2 CPU.
17. **Power outages (§0, §5.1).** The full text confirms that there is no power-outage experiment. The introduction cites Zhu et al. (2021). It also cites the group's neural-ODE outage paper, listed in the references as IEEE Transactions on Smart Grid (p. 9).
18. **Abstract (§6).** The "improved worst-case performance bounds" sentence is in the v2 abstract (p. 1), not only in v1.
19. **Generator choice (§0, §3, §8.2).** The paper gives no architecture details. Its only generator ablation (Fig. 5, p. 8) gives the VAE variant the highest regret of the five methods at every degree.
20. **Mulamba et al.** The paper cites it as arXiv:2011.05354, 2020 (§4.6, §10).
21. **Session paths.** Session-scratch paths were removed. The checks and the cloned repositories were in the session scratchpad and are not part of the repository (Evidence labels, §8.6, §11).

## Evidence labels used below

- **[C] Official code.** Verified by reading github.com/kingofspace0wzz/gen_dfl at commit c90f80c (2026-03-01). File:line references point to that commit. The read-only clone was kept in the session scratchpad and is not part of the repository.
- **[P] Paper.** arXiv 2502.05468v2 (2 March 2026), read in full: main text pp. 1–8, references pp. 9–11, appendices pp. 12–23. Equation, theorem, table and figure numbers are the paper's.
- **[S] Secondary.** Third-party paper-note pages, used as hints in the first session. No statement about the Gen-DFL paper rests on them now. Two statements about Diffusion-DFL in section 10 still do.
- **[K] My checks.** Numerical checks run in the session scratchpad; the scripts are not part of the repository (section 11 lists them).

---

## 0. Bottom line

1. **What Gen-DFL is.** Gen-DFL fine-tunes a conditional generative model for decisions, in a generate-then-optimize setup.
   - The decision is w*_θ(x; α) = argmin_w CVaR_{c ~ p_θ(c|x)}[f(c, w); α] (eq. 6, p. 4). It is solved by sample average approximation (SAA) on generated samples [P].
   - The training loss is ℓ(θ; q, α) = β · E_x[Regret_{θ,q}(x; α)] + γ · ℓ_gen(θ) (eq. 7, p. 5). Here q is a fixed proxy for the true conditional law, fitted beforehand [P].
   - The paper sets γ = 1 and uses β = 10 (p. 6; Table 2, p. 23). The code uses β · DFL + 1 · NLL, with β = 100 for portfolio (its shell scripts) and knapsack (the script default) [C].
2. **Gradients never pass through the solver.**
   - **Paper.** The paper proposes a "surrogate contrastive loss", inspired by Mulamba et al. (p. 5). As printed, it sums over negative decisions wˢ the generator-CVaR of f(c, wˢ) − f(c, w*). Minimizing that would make the negatives look better than the target, so the printed sign is reversed [P].
   - **Code.** The code lifts the "self-contrastive MAP" loss of Mulamba et al. (IJCAI 2021) to distributions [C]:
     - the solver runs forward only and grows a pool of plans;
     - under 200 reparameterized flow samples, the loss compares the sorted-tail empirical CVaR of the proxy-optimal plan with that of every pooled plan. It takes the maximum of the differences, with the sign that favours the target;
     - gradients reach the generator only through the samples and `torch.sort`.
3. **Generator.**
   - **Code [C].** A conditional RealNVP-style affine-coupling flow: 4 layers, each with two 2x128 MLPs, about 190k parameters at d_c = 50 and d_x = 5.
   - **Paper [P].** It uses conditional normalizing flows, calls the framework model-agnostic, and gives no architecture details (p. 4). Its one generator ablation swaps the flow for a VAE; on the portfolio task the VAE version has the highest regret of five methods at every degree (Fig. 5, p. 8).
4. **No power-outage experiment.** Power outages are only a motivating example in the introduction (p. 1) [P].
   - Reported experiments [P]:
     - synthetic portfolio, fractional knapsack and shortest path, using the Elmachtoub and Grigas (2022) data-generation process (p. 6 and Appendix B; PyEPO generators in the code);
     - a real energy-cost-aware (demand-response) scheduling task;
     - COVID-19 hospital-bed allocation (p. 6; Appendix B.4–B.5, p. 21).
   - The repo's "undergrounding" script is an unfinished toy (synthetic SIR-type outages, 3 cities). Its DFL term cannot backpropagate, and its saved regret is exactly 0.0 [C].
   - The same group's real power-outage DFL work is a separate paper, Global-Decision-Focused Neural ODEs (arXiv 2502.18321). The Gen-DFL paper cites it as IEEE Transactions on Smart Grid, 2025 (p. 9).
5. **Evidence [P].** Every comparison with baselines is at α = 1, that is, expected (risk-neutral) regret (p. 7; Table 1).
   - Large gains on the synthetic portfolio and shortest-path tasks (p. 7; Table 1 is captioned "high-variance settings (σ = 20)"):
     - portfolio regret down by up to 48.5% against SPO+ and up to 58.5% against Diff-DRO;
     - shortest path at degree 8: 13.36 against 81.78 for SPO+.
   - Knapsack: no difference is significant (p = 0.43–0.95 against SPO+ and two-stage; Table 3, p. 23), and SPO+ is best at degree 6.
   - No gain on the 7-dimensional COVID task. Gen-DFL ranks fifth of eight: 16.86 ± 4.62, against Diff-DRO's 16.41 ± 3.8 and two-stage's 18.46 ± 3.2 (Table 1).
   - Evidence at α < 1 is limited to curves for Gen-DFL variants, without baselines (Figs. 3, 6, 7; portfolio in Figs. 6 and 7, task not named in Fig. 3).
   - Theory (Theorem 5.4, p. 6) gives an upper bound on the regret gap between point-prediction DFL and Gen-DFL. Its terms grow with Var[c|x], with d_c + d_x, and as α falls. It is not a lower bound, and its proof assumes strong convexity in w (p. 19), which linear and piecewise-linear objectives lack.
6. **Structural fact for this project [K].** With shortage cost 4, idle cost 1 and a fully used fleet F, a storm's loss is L = 4(D − F) + 5 · Idle, where D is total demand and Idle is the number of idle crews. A plan can only matter through idle crews.
   - At very scarce fleets, the worst scenarios leave no idle crews under any sensible plan, so CVaR is flat in the plan and a CVaR decision loss has zero gradient.
   - My check: CVaR_0.9 was 574.81 for the target plan, 574.82 for an even split and 574.81 for a proportional split, and the gradient was exactly 0 at 0.25x and 0.6x the median storm total. Learning happens at 1.0x and 1.5x.
   - That check does not show that the project's primary fleet is flat. Its 0.25x fleet binds in about 94% of draws, while the pipeline's 25% fleet (a quarter of each storm's Ridge forecast) binds in 29 of 51 real storms. Under the real joint scenarios the expected-loss plan is CVaR90-optimal in only 23% of storms at that fleet, and a plan-review check on the real test storms found the contrastive gradient exactly zero only for single-county rosters and about one other storm per seed (section 8.1).
   - So flatness is one mechanism that can shrink CVaR tail gains, and it marks where Gen-DFL cannot matter; whether it holds at a given fleet has to be checked.
7. **Recommended implementation (about one week).**
   - Generator: a small reparameterized county-level model with a storm-level shared factor, i.e. a log-scale heteroscedastic Gaussian with an exchangeable Gaussian copula and exact likelihood. About 30 parameters if linear, about 2k as a small MLP.
   - Decision-focused fine-tuning, two routes:
     - (a) An exact differentiable common-quantile allocation layer for the expected-loss model. Verified [K]: identical to the project's exact `expected_loss_dispatch` (worst relative gap 4.4e-16 over 200 random instances), with gradients that match finite differences to 1e-8.
     - (b) The Gen-DFL contrastive CVaR surrogate, calling the project's HiGHS CVaR LP forward only.
   - Where to run it: mainly inside the simulation study, where the true law is known and so the oracle plan and per-storm CVaR are exact; secondarily in the real rolling evaluation.
8. **Ban and Rudin baseline.** The existing `quantile` policy is their empirical risk minimization (ERM) for the per-customer loss: an L1-penalized linear quantile regression at the 0.8 critical fractile, fitted on fractions with storm weights only. Two cheap changes would put it on the crew scale of the decision and make it consistent with the fleet constraint:
   - weight rows by customers served, so the fit is on the decision (crew) scale;
   - replace proportional scaling with the KKT common-quantile rule over a grid of quantile levels.

---

## 1. Sources and access

Primary (paper and code):
- **The paper:** arXiv 2502.05468v2, dated 2 March 2026 (arXiv stamp on p. 1), 23 pages. The PDF names no venue. The abstract page is https://arxiv.org/abs/2502.05468; the identifier shows it was first posted in February 2025.
- **OpenReview forum,** linked from the official code's README: https://openreview.net/forum?id=GU2197a3Lm
- **Official code:** https://github.com/kingofspace0wzz/gen_dfl. Its README calls it the "official implementation" and links the OpenReview forum and the arXiv page. The repo was renamed from gen_dfl_icml on 2026-03-01; the substantive commits are dated 2025-01-15 to 2025-01-28.
- **Lab page** listing the paper and code: http://www.contrib.andrew.cmu.edu/~shixianz/pub.html

Secondary: the first session used third-party paper-note pages and a full-text mirror as hints. No statement about the paper needs them any more, so they are not listed.

Related and follow-up work (details in section 10):
- Diffusion-DFL: https://arxiv.org/abs/2510.11590 ; code at https://github.com/GT-KOALA/Diffusion_DFL (read at commit 5f69e42).
- Global-Decision-Focused Neural ODEs (the group's power-outage paper): https://arxiv.org/abs/2502.18321
- Decision-Weighted Flow Matching: https://arxiv.org/abs/2606.16790
- Risk-Averse DFL, minimizing CVaR of regret: https://arxiv.org/abs/2611.19575
- Differentiable distributionally robust optimization layers, the paper's "Diff-DRO". The paper cites Ma, Ning and Du (2024), arXiv:2406.16571 (pp. 7, 10): https://arxiv.org/abs/2406.16571 . The first notes also linked a PMLR version, not re-checked: https://proceedings.mlr.press/v235/ma24j.html
- Mulamba et al., contrastive losses and solution caching: https://www.ijcai.org/proceedings/2021/390 . The paper cites the arXiv version, arXiv:2011.05354 (2020), p. 10.

Ban and Rudin (2019):
- DOI: https://doi.org/10.1287/opre.2018.1757 ; SSRN: https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2559116
- Author PDF: https://lbsresearch.london.edu/id/eprint/966/1/BanRudin_BDNV_FINAL-onlineversion.pdf

Access: a copy of the v2 PDF was provided to the session and read in full. github.com was reachable through git. The code was read, never executed.

---

## 2. Problem setup and the risk-averse downstream problem

**2.1 Setup [P]** (Section 3, pp. 2–3; Section 4, pp. 3–4). The paper treats contextual stochastic optimization:
- features x ∈ R^{d_x} and uncertain parameters c ∈ R^{d_c} with unknown conditional law p(c|x);
- a decision w with cost f(c, w):
  - linear in knapsack (−cᵀw), shortest path (cᵀw) and energy (Σ_t π_t p_t) (eqs. 11–12, p. 20; Appendix B.4, p. 21);
  - the portfolio objective adds a quadratic risk term, −cᵀw + wᵀΣw (eq. 8, p. 6; eq. 10, p. 19);
  - the COVID cost has linear and quadratic terms for over- and under-provision (Appendix B.5, p. 21);
- point-prediction DFL ("Pred-DFL", p. 3) plugs a point forecast g(x) into the optimization; Gen-DFL plugs in samples from a conditional generative model p_θ(c|x).

**2.2 Risk measure [P].** CVaR[f(c, w); α] = E[f(c, w) | f(c, w) ≥ VaR_α], where "the probability of exceeding the threshold is at most α" (eq. 4, p. 4).
- So α is the *tail fraction*: α = 1 gives the expectation (pp. 4–5), and smaller α is more risk-averse.
- Evaluation measures regret "over the worst-α% of outcomes", and "smaller 'Eval α' indicates that we are evaluating under the higher-risk regions" (p. 8).

Two inconsistencies in the paper:
- the sentence that introduces eq. 4 calls α "a confidence level" (p. 4);
- Remark A.3 (p. 13) defines CVaR_α(Y) = E[Y | Y ≤ VaR_α(Y)], with VaR_α the α-quantile. That is a lower-tail mean, while the Rockafellar–Uryasev formula used in the same proof is the upper-tail form of eq. 4.

These notes use the tail-fraction reading of eq. 4.

Convention warning: this project's `risk_allocation.cvar(losses, probabilities, alpha)` uses alpha as a confidence level, so alpha = 0.9 means the worst 10%. Gen-DFL α = 0.1 corresponds to project alpha = 0.9.

**2.3 Generate-then-optimize [P].** The decision is (eq. 6, p. 4)

    w*_θ(x; α) := argmin_{w ∈ W} CVaR_{c ~ p_θ(c|x)}[ f(c, w); α ].

Step 1 of the paper's alternating procedure reads: "Generate samples {c_k}_{k=1}^K using conditional generative model (CGM) p_θ(c|x) and solve (6) for the optimal decision via SAA" (p. 4). The proof of Theorem 5.4 contrasts two objects (Appendix A.3, p. 17):
- J_gen(w) = CVaR_{p_θ}[f(c, w); α];
- J_pred(w) = f(g(x), w).

**2.4 How sampled scenarios enter.** K samples c_k ~ p_θ(·|x) (K = 200 in the code [C]) define an SAA. In Rockafellar–Uryasev form the CVaR SAA is

    min_{w ∈ W, t} t + (1/(αK)) Σ_k (f(c_k, w) − t)^+.

This LP form is ours. Algorithm 1 writes the SAA step as minimizing the average of f(c_k, w) over the samples with f(c_k, w) ≥ VaR_α (p. 22). The paper uses the Rockafellar–Uryasev identity only for CVaR estimation (Appendix A.2, p. 13).

The constraints as printed [P]:
- portfolio: w ∈ [0, 1]ⁿ and 1ᵀw ≤ 1. Risk enters through the quadratic objective term, not through a constraint (eq. 8, p. 6);
- knapsack: w ∈ [0, 1]ⁿ and one capacity constraint pᵀw ≤ B (eq. 11, p. 20);
- shortest path: only w ∈ [0, 1]ⁿ is written; no flow-conservation constraints appear (eq. 12, p. 20);
- energy: bounds on each period's consumption and a fixed daily total (Appendix B.4, p. 21);
- COVID: unconstrained, a ∈ R⁷ (Appendix B.5, p. 21).

The code's task models differ (2.5).

**2.5 What the code actually solves [C].** The downstream solve is always the risk-neutral SAA (mean objective over the samples):
- `ExpectedKnapsackModel.setObj` (optModel.py:75-84), `ExpectedShortestPathModel.setObj` (167-182), `ExpectedPortfolioModel.setObj` (270-284) and `ExpectedDemandResponse.setObj` (503-511) all set the sample mean;
- a CVaR-objective Gurobi model, `CVaRRegretModel` (utils.py:333-378), exists but is never imported;
- so α enters only the training surrogate and the evaluation metric.

Task constraints in code [C]:
- portfolio: PyEPO `portfolioModel`, with the risk level from gamma = 2.25 (optModel.py:257). This is a budget constraint Σw = 1 and a variance limit wᵀΣw ≤ gamma · mean(Σ); the constraint form was checked in the PyEPO 1.0.2 source, and the repo pins 0.4.5.
  - The paper's quadratic objective term is added only when `risk=True` (optModel.py:274).
  - The scripts never set it: the portfolio script they call builds the model without `risk` (end2end_cflowdfl_portfolio_alpha.py:72), so it stays False. (Checked at c90f80c.)
- knapsack: 2 resources with capacity 20, x ∈ [0, 1] (the fractional knapsack);
- shortest path: a 5x5 PyEPO grid, whose model has flow-conservation constraints and 40 arcs;
- energy: 24 hourly loads within bounds, summing to the scheduled total (optModel.py:471-534).

For the project, using the CVaR LP as the decision rule, as the project already does, is *more* faithful to the paper than the code is.

**2.6 Regret and the proxy [P].**
- The paper defines Regret_{θ,p}(x; α) = CVaR_{p(c|x)}[ f(c, w*_θ) − f(c, w*) ; α ], where w* is the CVaR-optimal decision under the true law (p. 5; the same object is R_gen in Definition 5.3, p. 5, and Definition A.7, p. 16). At α = 1 it is the expected regret (p. 5).
- The proof of Theorem 5.1 (Appendix A.1, p. 12) instead works with A = |CVaR_p[f(c, w*_θ)] − CVaR_p[f(c, w*)]|. That is an absolute difference of CVaRs, the form the code evaluates (below).
- Because p is unknown, a learned q(c|x) "remains fixed and serves as a proxy distribution to compute the estimated Regret_{θ,q}(x, α) and the corresponding surrogate loss function ℓ(θ; α, q)" (p. 5).
  - Algorithm 1 takes "a proxy model q(c|x) trained on D" (p. 22).
  - For the real-data tasks, the trained proxy is also what the evaluation scores against (p. 7).
- Theorem 5.1 (p. 5; Theorem A.1, p. 12): if f(c, w) is L_f-Lipschitz in c for fixed w, then |ℓ(θ; p, α) − ℓ(θ; q, α)| ≤ K_q · E_x[W1(p(c|x), q(c|x))]. The proof sets K_q = 2L_f.
- [K] The constant needs a factor 1/α.
  - The proof's step |CVaR_p[g] − CVaR_q[g]| ≤ sup over 1-Lipschitz h of |E_p h − E_q h| (p. 12) holds only at α = 1. CVaR at tail fraction α is (1/α)-Lipschitz in W1.
  - Example: p is a point mass at 0; q puts 0.98 at 0 and 0.02 at 10; f(c, w) = c·w with w* = 0 and w*_θ = 1. Then W1 = 0.2, and at α = 0.1 the proof's |A − B| is 2.0, against the stated bound 2L_f · W1 = 0.4 (`check_paper_claims.py`, section 11).
  - The bound holds with K_q = 2L_f/α. With q = p the term is zero either way.

The code evaluates something different [C] (optModel.py:314-350; end2end_cflowdfl_portfolio_cvar.py:231-235):

    |CVaR_α(cost of w_θ under q-samples) − CVaR_α(cost of w_q under q-samples)|, divided by |SAA objective|.

That is a difference of CVaRs rather than the CVaR of a difference, and the absolute value also penalizes a plan that beats the proxy-optimal plan.

---

## 3. Generator family, inputs, outputs, size

- **Paper [P].** Conditional normalizing flows (Winkler et al. 2019). In the paper's words, "the proposed Gen-DFL framework is model-agnostic and does not rely on a specific generative modeling choice" (p. 4).
  - No architecture, layer count or width is given anywhere in the paper.
  - The only generator ablation replaces the flow with a VAE. On the portfolio task, the VAE version has the highest regret of the five methods in Fig. 5 at every polynomial degree, roughly 3.5 times the flow version's or more (p. 8).
  - The authors attribute that gap to exact likelihood training (p. 8).
- **Code [C].** `train.py` defines `ConditionalCouplingLayer` (lines 275-337) and `ConditionalFlow` (339-391), a RealNVP-style conditional affine-coupling flow:
  - 4 coupling layers, whose masks alternate between "alternate" (odd indices transformed) and "half" (first half transformed);
  - each layer has a scale MLP, Linear(d_x + #conditioning, 128)–ReLU–Linear(128, 128)–ReLU–Linear(128, #transformed)–tanh, and a translation MLP of the same shape without the tanh;
  - the context x is concatenated into every coupling network, and the base distribution is N(0, I);
  - `forward(c, x)` maps data to latent space and returns the log-determinant;
  - `sample(K, x)` draws z ~ N(0, I) · temperature and runs the inverse pass. It is not under `no_grad`, so samples are reparameterized and differentiable in θ (lines 369-391).
- **Inputs and outputs.**
  - x ∈ R^5: p = 5 in every script (portfolio_cvar.py:398, knapsack.py:317, shortp.py:445). The paper does not state d_x.
  - c ∈ R^{d_c}: 50 assets or 50 items by default, or the arcs of a 5x5 grid (40 in PyEPO; the paper says d = 25 for shortest path, p. 22). The portfolio "dimension" sweep uses 100, 150 and 200.
  - Output: K x d_c samples per x.
- **Size.**
  - About 189,640 parameters at d_x = 5 and d_c = 50, computed from the architecture. The proxy q has the same architecture.
  - The point-prediction DFL network is Linear(5, 16)–ReLU–Linear(16, m), about 950 parameters (pred_dfl_portfolio.py:31-41).
  - The data per run are n = 400 pairs: an 80/20 split, so 320 for training, of which 10% is used for validation. The paper's n = 320 training samples (Appendix C.2, p. 22) matches.
- **Trap [C].** For d_c = 1 both masks are empty, so the flow is the identity map with zero log-determinant. That is presumably why the undergrounding script substitutes a heteroscedastic-Gaussian "placeholder" (end2end_cflowdfl_undergrounding.py:243-298). A per-county 1-D outcome cannot use this flow as written.
- **Other generators in the repo [C].**
  - A conditional DDPM in diffusion.py: 1,000 steps, linear β from 1e-4 to 0.02, a 128-unit MLP, classifier-free guidance applied inside the training loss. Its `sample` is decorated `@torch.no_grad()` (line 119), so end2end_diffusion_portfolio.py (lines 68-116) trains only the denoising loss; its DFL term carries no gradient.
  - An sbi/nflows neural spline flow builder (train.py:116-232), used only in scratch tests.
  - There is no VAE (checked at c90f80c).

---

## 4. Training

**4.1 Proxy q, the stand-in for the truth [C]** (end2end_cflowdfl_portfolio_cvar.py:29-67):
- `generate_data` fits a `ConditionalFlow` by negative log-likelihood (NLL) for 30 epochs (Adam lr 1e-3, batch 32) on *all* n generated (x, c) pairs, before the train/test split.
- `optDataset` then replaces each label with the mean of 200 q-samples and stores the plan and objective of the q-sample SAA (optDataset.py:48-80).

**4.2 Distribution-fitting pretraining [C]** (portfolio_cvar.py:328-357, 368-370): generator NLL for 50 epochs, Adam lr 1e-3, batch 32. Note that it fits the proxy *means* that `optDataset` stored, not the raw labels.

**4.3 Decision-focused fine-tuning [C]** (portfolio_cvar.py:82-194). For each x_i in a batch of 32:
- draw 200 q-samples and solve the risk-neutral SAA to get the target plan w_q;
- draw 200 reparameterized samples from p_θ;
- add `contrastiveMAP(c_gens, w_q, α)` to the DFL term.

Then `loss = β · mean(DFL) + NLL`. The settings:
- a fresh Adam optimizer at lr 1e-3;
- 10 epochs in the shell scripts (default 30);
- validation on a random 10% of the training set (the training loop still iterates over the full loader);
- early stopping on validation DFL with patience 5.

**4.4 The surrogate and its gradient path [C]** (func/contrastive.py:156-239, `contrastiveMAP.forward`):
1. **Forward-only solve.** The SAA plan for the detached generated samples is added to a solution pool (`solve_ratio = 1`, so on every call; lines 194-200). The pool starts as the training set's q-sample SAA plans (line 182).
2. **Target CVaR.** `obj_cp = c_gens @ w_q` gives 200 values. They are sorted and the worst m = int(α · 200) kept (the top m for minimization, the bottom m for maximization); their mean is the empirical CVaR of the target plan under p_θ (lines 203-211).
3. **Pool CVaRs.** `objpool = c_gens @ pool^T` gives 200 values per plan; the same worst-m mean is taken per plan (lines 216-223).
4. **Loss.** `loss = max_j [CVaR_θ(target) − CVaR_θ(pool_j)]` for minimization, reversed for maximization (lines 226-229). There is no hinge and no margin.
5. **Gradients.** They flow through the reparameterized samples, the linear objective and the sort/top-m selection (the subgradient goes to the selected tail samples), then through the max over the pool. Nothing is differentiated through Gurobi.

In words, training makes the proxy-optimal plan look at least as good, in CVaR under the generator, as every plan the generator has induced so far. The comparison is exact given fixed plans because the objectives are linear in c.

This differs from the paper's printed surrogate (4.6) in three ways:
- the sign: the code favours the target;
- the aggregation: a maximum over the pool, not a sum over negatives;
- the object: a difference of CVaRs, not a CVaR of differences.

**4.5 Hyperparameters by task [C].**

| Setting | Portfolio | Fractional knapsack | Shortest path |
|---|---|---|---|
| Data | `portfolio_genData` (PyEPO-like; deg, noise; optDataset.py:122-176) | `pyepo.data.knapsack.genData(n, 5, m, deg, dim=2, noise_width)` | `pyepo.data.shortestpath.genData(n, 5, (5,5), deg, e)` |
| n, split | 400 in scripts (default 200); 80/20 | 400; 80/20 | 400; 80/20 |
| d_c | 50 (100/150/200 in the dimension sweep) | 50 | 5x5 grid |
| Proxy q | flow, 30 epochs, Adam 1e-3 | same | same |
| Pretraining | 50 epochs NLL, Adam 1e-3 | same | same |
| DFL fine-tuning | Adam 1e-3, 10 epochs, β = 100 in scripts (default 10) | Adam 1e-2 (line 293), β = 100 | Adam 1e-4 (line 425), β = 10 |
| Samples per x | 200 from q, 200 from the generator | same | same |
| Repeats | 5 (`--num_experiments`) | 5 | 5 |
| Evaluation | α grid 0.01-0.99 (CVaR objective and normalized regret), 200 q-samples per test x | α ∈ {1, 0.5, 0.1} | α ∈ {1, 0.5, 0.1} |

**The paper's settings, for comparison [P]** (p. 6; Appendix C.2 and Table 2, pp. 22–23):
- γ = 1 in all experiments (p. 6).
- β = 10 for Gen-DFL in all three synthetic tasks (Table 2). Fig. 3 compares β ∈ {0, 0.1, 1, 10} at degrees 4 and 6, where β = 0 is worst; its caption does not name the task.
- Learning rate 10⁻³ for Gen-DFL in all three tasks, n = 320 training samples, and σ = 20 and d = 50 for portfolio and knapsack.
- **Table 2's shortest-path rows disagree.**
  - The six baselines list learning rate 10⁻¹, σ = 5 and d = 25, as the C.2 text says (p. 22).
  - The Gen-DFL row lists 10⁻³, σ = 20 and d = 50, the portfolio and knapsack values.
  - Table 1's caption states σ = 20 for every task (p. 7).
  - The paper does not say which configuration produced Gen-DFL's shortest-path results.
- **The code differs from Table 2.**
  - β = 100 in the portfolio scripts (cflow_portfolio_noise.sh, gendfl_portfolio_d.sh, gendfl_portfolio_n.sh) and in the knapsack default (end2end_cflowdfl_knapsack.py:301).
  - Fine-tuning learning rates are 10⁻² for knapsack (end2end_cflowdfl_knapsack.py:293) and 10⁻⁴ for shortest path (end2end_cflowdfl_shortp.py:425).
- C.2 calls d the "input dimensionality" (p. 22), but d = 50 is the cost dimension (50 assets or items). The code's feature dimension is p = 5.

Pinned environment (gendfl_env.yml): Python 3.12.3, torch 2.3.1, gurobipy 11.0.2, pyepo 0.4.5, cvxpylayers 0.1.6 (installed but unused), torchdiffeq 0.2.4. This project runs Python 3.13, torch 2.9.1 and PyEPO 1.0.2, so reimplement the roughly 40-line loss rather than importing the repo.

**4.6 The paper's description [P].**
- **Two alternating steps** (Section 4.2, p. 4):
  - (i) generate samples and solve (6) by SAA;
  - (ii) "update the generative model parameters by jointly minimizing the generative loss and the decision cost under w*_θ".
- **Loss.** Eq. 7: ℓ_Gen-DFL(θ; q, α) := β · E_x[Regret_{θ,q}(x; α)] + γ · ℓ_gen(θ) (p. 5; repeated in C.2, p. 22).
- **Algorithm 1** (Appendix C.1, p. 22) states the loop as:
  - sample {c_k} ~ p_θ(c|x);
  - w*_θ ← argmin_w (1/N_k) Σ_k f(c_k, w) 1{f(c_k, w) ≥ VaR_α};
  - ℓ ← (1/n) Σ_i Regret_{θ,q}(x_i; α) + γ ℓ_gen(θ);
  - θ ← θ − η ∂ℓ/∂θ.

  It has no β. It does not mention the contrastive surrogate or a solution pool, and it does not say how ∂ℓ/∂θ passes through the argmin.
- **β = 0** "reduces to that of a standard generative model" and "results in the worst regret in all risk-sensitive settings" (p. 6; Fig. 3).
- **Surrogate** (p. 5): "Inspired by (Mulamba et al., 2020), we propose a surrogate contrastive loss in our Gen-DFL setting to address the challenge of differentiating through the combinatorial optimization mapping":

      ℓ_Gen-DFL(θ; α) = β · E_x[ Σ_{wˢ ∈ S} CVaR_{p_θ(c|x)}[ f(c, wˢ) − f(c, w*); α ] ] + γ · ℓ_gen(θ),

  "where w* is the target solution, and the negative samples wˢ ∈ S ⊂ W \ {w*} are a subset of solutions that differ from the target solution in practice."
  - Minimizing this pushes f(c, wˢ) down relative to f(c, w*) under p_θ, so it favours the negatives. Mulamba et al.'s self-contrastive losses use the target's cost minus the negative's, as the code does (4.4).
  - It is a sum over negatives of a CVaR of differences. The code takes a maximum of differences of CVaRs (4.4).
- **Training cost** (Appendix D, p. 22).
  - Cost is linear in the number of SAA samples.
  - On an Apple M2 CPU, Gen-DFL is about 5× slower than Pred-DFL with 200 generated samples, and up to 20× slower with 800.
  - In the portfolio experiment, Pred-DFL took about 8 minutes, against about 40 minutes for Gen-DFL with 200 samples.

---

## 5. Experiments, and the power-outage question

**5.1 Power outages.**
- **In the paper [P].** Power-outage management is a motivating example in the introduction, citing Zhu et al. (2021): overestimating demand "may lead to unnecessary resource allocation, whereas underestimation could result in supply shortages and prolonged downtime" (p. 1). "Outage risk in power grids" is also listed among uncertain parameters (p. 1). The full text has no power-outage experiment.
- **In the code [C],** the "undergrounding" pipeline (end2end_cflowdfl_undergrounding.py, synthetic_power_data.py, optModel.py:582-785) is a toy:
  - Data: a weather-driven SIR ODE (torchdiffeq) over 3 cities (at most 5 hard-coded), with correlated synthetic wind, pressure and temperature series and households of 1,000 to 3,000. The label is SAIDI = Σ_t infected / households. Train and test differ only in SIR parameters.
  - Size: each city is one data point, so the training set has 3 rows.
  - Decision: a knapsack picking at most `capacity` cities, with the objective weighted by households.
  - Fatal flaws: the DFL loss is computed under `@torch.no_grad()` (lines 138 and 186) using a sampler that is also under `no_grad`, so `beta * dfl_loss` adds no gradient; the "true" scenarios are the single label replicated 200 times (line 396).
  - Result: the saved results_undergrounding/final_results.json shows "reg": 0.0 at every α.
- **The group's actual outage-decision paper** is Chen, Fioretto, Qiu and Zhu, "Global-Decision-Focused Neural ODEs for Proactive Grid Resilience Management" (arXiv 2502.18321).
  - The Gen-DFL paper cites it among its application references as Chen et al. (2025b), IEEE Transactions on Smart Grid, doi 10.1109/TSG.2025.3642407 (pp. 1, 9).
  - It covers mobile-generator dispatch and budget-constrained undergrounding, on a simplified-SIR synthetic dataset plus a real dataset. An excerpt seen in the first session names a 2018 Massachusetts nor'easter case and SAIDI; this was not re-checked.
  - It is a different method (neural ODEs), not Gen-DFL.

**5.2 Reported experiments [P].**
- **Synthetic** (p. 6; Appendix B.1–B.3, pp. 19–20): Portfolio Management, Fractional Knapsack and Shortest Path, with the data-generation process of Elmachtoub and Grigas (2022).
  - n = 320 training samples; d = 50 for portfolio and knapsack and d = 25 for shortest path (Appendix C.2, p. 22). The code's 5x5 PyEPO grid has 40 arc costs, not 25 (section 3).
  - Noise is additive Gaussian scaled by σ for portfolio and knapsack, and multiplicative Uniform[0.5, 1.5] for shortest path (pp. 19–20).
- **Real: Energy-cost Aware Scheduling**, a demand-response problem (p. 6; Appendix B.4, p. 21).
  - The problem: choose consumption p_t over 24 periods, within bounds and with the daily total fixed, under unknown prices, minimizing CVaR_π[Σ_t π_t p_t; α].
  - Data: Ifrim et al. (2012) and CSPLib problem 059 (Simonis et al. 1999) (p. 6; references pp. 10–11).
  - Code [C]: the repository has no energy experiment script, and the energy data files that train.py:440-443 loads (./data/*_energy.npy) are not in it (checked at c90f80c).
- **Real: COVID-19 resource allocation** (Appendix B.5, p. 21). The paper says it adopts both real tasks from Mandi et al. (2022) and Kong et al. (2022) (p. 6).
  - The problem: choose hospital beds a ∈ R⁷ for the next seven days, given ODE-based forecasts of hospitalized patients y ∈ R⁷.
  - The daily cost is c_b[a_i − y_i]_+ + c_h[y_i − a_i]_+ + q_b([y_i − a_i]_+)² + q_h([a_i − y_i]_+)². It is separable across days, with no coupling constraint.
  - This newsvendor-like problem is the closest of the paper's tasks to this project's shortage/idle loss, but it has no fleet constraint.
  - It is present in v2; whether v1 had it was not checked. The repository has no COVID code [C].

**5.3 Baselines [P/C].**
- **Paper, Table 1** (p. 7):
  - two-stage predict-then-optimize ("2Stage (PTO)", MSE);
  - SPO+ (Elmachtoub and Grigas 2022);
  - NCE and MAP, the contrastive losses (Mulamba et al. 2020);
  - pairwise and listwise ranking losses (Mandi et al. 2022);
  - Diff-DRO, "the recently proposed Pred-DFL approach with differentiable Distributionally Robust Optimization layers", cited as Ma, Ning and Du (2024), arXiv:2406.16571 (pp. 7, 10).
- **Paper, Fig. 5** (p. 8), portfolio only:
  - data-driven robust optimization methods LRO (Wang et al. 2025), E2E-CRO (Chenreddy and Delage 2024) and E2E-Conformal (Yeh et al. 2024);
  - Gen-DFL with a VAE in place of the flow.
- **Code:** point predictors trained with `spo+`, `nce`, `map`, `two_stage`, and learning-to-rank `lltr`, `pltr`, `ptltr` (pred_dfl_portfolio.py:181-196).
- There is no SAA or kNN baseline in the code. There is also no code for Diff-DRO, the three robust-optimization baselines or the VAE variant (searched at c90f80c) [C].

**5.4 Metrics [P].**
- **Definition.** The metric is the average relative regret E_x[ CVaR_{p(c|x)}[f(c, ŵ*) − f(c, w*); α] / E_{p(c|x)}[f(c, w*)] ] × 100% (p. 7). For each x, the CVaR of the regret is divided by the optimal plan's expected cost, and the ratio is averaged over x. Lower is better.
- **Table 1 is expected regret.** "We set α = 1 when we compare against the baseline models since the above metric is equivalent to the standard relative regret used in previous Pred-DFL literature" (p. 7).
- **Real-data scoring.** For the real-data tasks, a proxy q(c|x) is trained on the data and used to compute the metric (p. 7).
- **Results at α < 1 ("Eval α").** These are curves for Gen-DFL variants only, at degrees 4 and 6. Figs. 6 and 7 are on the portfolio task; Fig. 3 does not name its task. They vary:
  - β ∈ {0, 0.1, 1, 10} (Fig. 3, p. 7);
  - training α ∈ {0.5, 0.75, 1.0} (Fig. 6, p. 8);
  - 200 or 800 generated samples (Fig. 7, p. 8).

  Models trained with smaller α do better at small Eval α (p. 8), with overlapping shaded bands whose meaning is not stated. The smallest training α the paper reports is 0.5 (Fig. 6); Gen-DFL α = 0.1 is this project's CVaR90.
- **Figure scale.** Figs. 3, 6 and 7 label the axis "Average Regret (%)" but show values between about 0.02 and 0.20. Figs. 6 and 7 are portfolio curves, and Table 1's portfolio values are 3.6–4.3. The paper does not explain the scale.

**5.5 Results [P]** (Table 1, p. 7; Table 3, p. 23; Figs. 4–5):
- **Portfolio.**
  - Gen-DFL is best at every degree: 3.59–4.31, against 6.92–7.23 for SPO+, the best baseline.
  - Regret is reduced by up to 58.5% against Diff-DRO and up to 48.5% against SPO+, both at degree 8 (p. 7; the table's values give 48.6%).
  - p < 0.0001 against two-stage and SPO+, except p < 0.005 against SPO+ at degree 8 (Table 3).
- **Shortest path.**
  - Gen-DFL is best at every degree. At degree 8 it scores 13.36 against 81.78 for SPO+, an 83.7% reduction (p. 7).
  - p < 0.0001 against two-stage. Against SPO+, p = 0.085, 0.038, 0.046 and 0.006 at degrees 2, 4, 6 and 8 (Table 3).
- **Knapsack.**
  - Gen-DFL is lowest at degrees 2, 4 and 8. At degree 6, SPO+ (17.45) and Diff-DRO (17.51) are below it (17.91).
  - p-values are 0.43–0.95 against SPO+ and 0.59–0.83 against two-stage (Table 3), so no knapsack difference is significant.
  - At degree 2 the text reports improvements of 19.6% over SPO+ and 10.3% over Diff-DRO (p. 7).
- **Energy.** Gen-DFL is best at 1.09 ± 0.09, with Diff-DRO next at 1.49 ± 0.12. p = 0.003 against two-stage and 0.004 against SPO+ (Table 3).
- **COVID.** Gen-DFL (16.86 ± 4.62) ranks fifth of eight.
  - Ahead of it: Diff-DRO 16.41 ± 3.8, NCE 16.48 ± 2.25, MAP 16.59 ± 3.04 and listwise 16.83 ± 1.07.
  - Behind it: pairwise 17.91 ± 1.85, SPO+ 17.94 ± 3.29 and two-stage 18.46 ± 3.2.
  - Table 3 has no COVID row.
- **Reporting gaps.** Neither Table 1 nor Appendix E says what ± denotes or how many runs there were. Appendix E consists of Table 3 alone and does not name the test (pp. 22–23). The code runs 5 repeats [C].
- **Fig. 4** (p. 7): portfolio box plots across noise levels σ ∈ {40, 60, 80, 100}, dimensions 100–200 and training sizes 200–800, for Gen-DFL, SPO+, MAP, NCE and two-stage. No numbers are tabulated.
- **Fig. 5** (p. 8): the comparison with robust-optimization baselines and the VAE ablation (5.3, section 3).
- **Training cost:** about 5× point-prediction DFL at 200 samples (Appendix D, p. 22).

**5.6 What the repo's figure notebook plots [C].** box_violin.ipynb shows average regret (x100) for gendfl against spo+, map, nce and two_stage across three sweeps:
- noise levels 40, 60, 80, 100 at deg 4 (cflow_portfolio_noise.sh);
- dimensions m = 100, 150, 200, with noise scaled to match (gendfl_portfolio_d.sh);
- sample sizes n = 200 and 800 (gendfl_portfolio_n.sh).

All three use β = 100, α = 1 in training and 5 repeats. The paper's Fig. 4 shows the same three sweeps, with training sizes 200, 400 and 800.

Note that the point-prediction scorer computes only mean objective and regret (pred_dfl_portfolio.py:140-169), and the committed file has `import osd` at line 12, so it does not run as committed.

---

## 6. When Gen-DFL beats point-prediction DFL and predict-then-optimize

**Theory [P].**
- **What Theorem 5.4 bounds.** Theorem 5.4 (p. 6; restated as Theorem A.8, p. 16; proof pp. 17–19) bounds E_x[ΔR(x)] from above, where ΔR(x) = R_pred(x; α) − R_gen(x; α). The bound is the average over x of

      (2L_w/α)(κ1 W(p_θ, p) + κ2 ‖Bias[g]‖) + ((2L_w/α)κ3 + 2L_c)√‖Var[c|x]‖ + CVaR_p[‖Bias[g(x)]‖; α].

  Its terms grow with ‖Var[c|x]‖ and with the predictor's bias, which the paper says grows with d_x + d_c, and they grow as α falls (p. 6).
- **Only an upper bound.** It does not show that the gap is positive or that it grows. The paper's reading of it (pp. 5–6) is stronger than the statement.
- **Different regrets.** R_pred evaluates the point decision at one tail representative, Q_c[α] = E[c | f(c, w*) ≥ VaR_α] (Definitions 5.2–5.3, p. 5). R_gen is a CVaR of regret.
- **Assumptions.**
  - The statement assumes only that f is Lipschitz (p. 6).
  - The proof also uses L_w-Lipschitz continuity in w (p. 17), L_c-Lipschitz continuity in c and a second-order Taylor expansion in c (pp. 17–18).
  - It also states "Assume J_gen(·) and J_pred(·) are α-strongly convex in w" (p. 19). The strong-convexity modulus is written α, the same symbol as the risk level, and the 2L_w/α factors come from that step.
  - Linear objectives (knapsack, shortest path, energy) and this project's piecewise-linear loss are not strongly convex in w, so the proof does not cover them. The portfolio objective, with its positive definite quadratic term, can be.
- **[K] The stability step does not follow from strong convexity.**
  - The step is ‖w*_θ − w*_pred‖ ≤ (2/α) sup_w |Δ(w)| (p. 19).
  - From sup |J_gen − J_pred| ≤ T and μ-strong convexity, one gets ‖w*_θ − w*_pred‖ ≤ √(2T/μ).
  - Example: J1 = w²/2 and J2 = (w − 0.1)²/2 on [0, 0.1] give T = 0.005 and minimizers 0.1 apart. The printed bound is 0.01, while √(2T/μ) = 0.1 (`check_paper_claims.py`).
- **Rate.** The bias term grows like O((1/α)√((d_x + d_c)/n)) (Remark A.9, p. 17; end of the proof, p. 19, citing Theorem A.5, p. 16). The main text prints O(√((d_x + d_c)/n/α)) (p. 6). Theorem A.5 is a generalization bound for a CVaR (Rockafellar–Uryasev) risk, so applying it to the point predictor's bias is asserted, not derived.
- **Theorem 5.1.** The q-based surrogate is valid up to K_q · E_x[W1(p(c|x), q(c|x))] (p. 5), with the 1/α caveat in 2.6.
- **Abstract.** The abstract says the paper "shows, theoretically, that Gen-DFL achieves improved worst-case performance bounds compared to traditional DFL". The sentence is in the v2 abstract (p. 1); the first notes found it in the v1 abstract.

**Evidence [P].**
- Large expected-regret gains (α = 1) on the 50-dimensional portfolio task and on the shortest-path task, at polynomial degrees 2–8 (Table 1). Table 1's caption states σ = 20; for shortest path, Table 2 and the C.2 text give σ = 5 for the baselines (4.5).
- No significant difference on knapsack (Table 3).
- No gain over the best baselines on the 7-dimensional COVID task (Table 1).
- No baseline comparison at α < 1.

**Reading for this project.**
- In principle the setting favors Gen-DFL: d_c, the roster size, runs from 1 to 195 counties (median 14) in roster.csv; there are 13 features; and Var[c|x] is very large.
- Against it:
  - The independent units are storms: 68 in the data, and in the rolling-origin splits only about 15 to 65 training storms. The paper instead had a proxy that produced unlimited samples.
  - Counties within a storm are strongly dependent, so the effective dimension is low.
  - The decision landscape can be flat in the tail when the fleet is very scarce (section 8.1).
  - The paper's theory does not cover a piecewise-linear objective, and its evidence is risk-neutral except for curves of Gen-DFL variants without baselines.
- Elmachtoub et al. (AISTATS 2025, in the proposal) adds that decision-focused training helps mainly under *misspecification*. With a correctly specified generator, maximum likelihood is efficient and DFL fine-tuning can only trade likelihood for decision loss.
- So expect smaller Gen-DFL gains at scarce fleets than at ample ones, and test it where gains are plausible: ample fleets, county-specific (not storm-wide) surges, misspecified tails, larger rosters and smaller tail fractions. The theory's α-dependence rests on the proof step above, so treat "smaller tail fractions" as a hypothesis.

---

## 7. Pitfalls in the official code (do not port these)

1. The downstream solve is risk-neutral SAA, and α appears only in the loss and the metrics (section 2.5).
2. The ground truth is a flow fitted on all data, test rows included (portfolio_cvar.py:29-67). Evaluation samples come from that proxy, not from the data-generating process. The paper says a trained proxy scores the real-data tasks (p. 7); the code uses one for the synthetic tasks too.
3. `optDataset` overwrites labels with proxy means (optDataset.py:60-61, 79-80), so NLL pretraining fits means, not the conditional distribution.
4. Evaluation regret is an absolute difference of CVaRs (optModel.py:348). A plan with a better tail than the proxy-optimal plan is penalized.
5. Shortest path is a minimization problem, yet `ExpectedShortestPathModel.regret_loss_batch` and `obj_eval` keep the *lowest* costs, `objs_sorted[:m]` (optModel.py:201-204, 213-216, 239-242). At α < 1 that measures the best-case tail. `contrastiveMAP` itself handles the sense correctly.
6. `ConditionalFlow` is the identity for d_c = 1 (section 3).
7. The diffusion and undergrounding DFL terms carry no gradient (`no_grad`).
8. The undergrounding toy has 3 training rows and zero saved regret.
9. `pred_dfl_portfolio.py` cannot be imported (`import osd`). Its CVaR comparisons with point predictors must have come from other code.
10. Validation is a random 10% of the training set while the training loop still uses the full loader (portfolio_cvar.py:99-107), so early stopping sees training data.

**Paper versus code.** Differences found when checking the code against the full paper:
1. **Surrogate.**
   - Paper (p. 5): a sum over negatives of a CVaR of differences, with the sign that favours the negatives.
   - Code (`contrastiveMAP`, func/contrastive.py:226-229): a maximum over the pool of differences of CVaRs, with the sign that favours the target.
2. **Decision rule.** Eq. 6 (p. 4) and Algorithm 1 (p. 22) solve a CVaR SAA; the code solves a risk-neutral SAA (pitfall 1).
3. **Settings.** Table 2 (p. 23) gives β = 10 and learning rate 10⁻³ for Gen-DFL in every task. The code uses β = 100 for portfolio (shell scripts) and knapsack (script default), and the code's fine-tuning learning rates are 10⁻² (knapsack) and 10⁻⁴ (shortest path) (4.5).
4. **Portfolio problem.**
   - Paper: eq. 8 (p. 6) puts the quadratic risk term in the objective, with 1ᵀw ≤ 1.
   - Code: PyEPO's budget and variance-limit constraints, with the quadratic term added only under `risk=True`, which the scripts never set (2.5).
5. **Shortest path.** The paper has d = 25 (p. 22); the code's 5x5 grid has 40 arc costs. Eq. 12 writes no flow constraints; the code's PyEPO model has them.
6. **Missing pieces.** The repository has no code for Diff-DRO, the robust-optimization baselines, the VAE variant or the COVID task, and lacks the energy data that train.py:440-443 loads. Which code produced the paper's tables cannot be checked from the repository.

---

## 8. Practical guidance for this project

### 8.1 Structural facts to settle first

**Loss identity.** For county i, 4(d − y)^+ + (y − d)^+ = 4(d − y) + 5(y − d)^+. Summing over the roster gives

    L(y, d) = 4(D − Σ_i y_i) + 5 · Idle(y, d),   with Idle = Σ_i (y_i − d_i)^+.

With the full fleet used (Σ y_i = F), L = 4(D − F) + 5 · Idle. Consequences:
- Expected loss and CVaR differ across plans only through idle crews.
- In tail scenarios (large D), any plan that does not send crews to unaffected counties has Idle = 0, so the tail loss is 4(D − F) for every such plan.

**Check [K]** (`check_cvar_pool2.py`; 20 counties, a lognormal model with a shared storm factor, CVaR_0.9 of storm loss):

| Fleet | Target (CVaR-opt) | Even split | Proportional | Contrastive gradient |
|---|---|---|---|---|
| 0.25x median storm total | 574.81 | 574.82 | 574.81 | exactly 0, nothing learned |
| 0.60x | 538.21 | 538.42 | 538.21 | exactly 0 |
| 1.00x | 496.49 | 498.52 | 496.45 | nonzero; plan CVaR 498.6 to 496.5 in 15 steps |
| 1.50x | 445.15 | 453.71 | 445.06 | nonzero; 453.4 to 445.7 in 10 steps |

The table's fleets are fractions of the median storm total, which is much scarcer than the project's primary fleet (25% of the Ridge forecast of each storm's demand). The toy's 0.25x fleet binds in about 94% of draws and its median draw needs four times the fleet, while the pipeline's 25% fleet binds in 29 of 51 real storms, with a median demand-to-fleet ratio of about 1.3. The "exactly 0" entries were read at the last of 30 training steps with the target outside the pool; at initialization the gradient is nonzero at 0.60x in 10 of 10 seeds. A plan-review check on the real test storms at their saved 25% fleets (the copula family fitted by maximum likelihood on earlier seasons, the saved `cvar_90` plan as target) found the gradient at initialization exactly zero only for single-county rosters and at most one other storm per seed, and under the real joint scenarios the expected-loss plan is CVaR90-optimal in only 23% of storms at that fleet. So the flat regime is a real mechanism at very scarce fleets, but the toy does not place the project's primary fleet in it; the simulation plan's pilot probes the gradient at that fleet before G2-s is fitted there.

The expected-loss objective keeps a signal under scarcity, through counties that might see near-zero outages. Under a binding fleet the expected-loss plan sits at a *low* common quantile level τ* < 0.8, so it depends on the lower quantiles and the zero-inflation of county demand. Right-tail surges matter far less to the split than to the loss level. (This is a hypothesis to confirm by computing τ* per storm from the existing scenario distributions.)

**What follows.** Make fleet scarcity an explicit factor in the simulation (for example 25%, 50%, 100% and 150% of forecast demand), and report the decision-focused comparison where Idle can be nonzero in bad scenarios. Distinguish storm-wide surges, which only shift D and are decision-neutral, from county-specific surges, which change which counties are short.

### 8.2 Which generator to implement in torch

Do not port the 4-layer RealNVP over the roster vector:
- rosters vary in size (1 to 195 counties), and each storm is one joint draw (68 storms);
- the code's flow is the identity for 1-D outputs;
- at about 190k parameters it is roughly two orders of magnitude more than about 1,000 to 1,700 rows can support.

The paper's own ablation (Fig. 5, p. 8) shows that the generator family changes Gen-DFL's results a great deal, so the family below is part of what is tested, not a neutral substitution.

**Recommended: a county-level conditional marginal with a storm-level shared factor**, i.e. a Gaussian copula with an exchangeable correlation. The model:

    u_i = log(f_i + ε),  ε = 1e-4                       (mirrors HX's log10(q + 1e-4))
    u_i = μ_θ(x_i) + σ_θ(x_i) · ξ_i,  ξ_i = sqrt(ρ_θ(s)) · z_s + sqrt(1 − ρ_θ(s)) · e_i
    z_s, e_i ~ N(0, 1) i.i.d.;  f_i = clip(exp(u_i) − ε, 0, 1);  crews d_i = f_i · N_i / 1000

Its properties:
- **Small.** μ_θ and log σ_θ are linear in the standardized C3 features (2 x 14 = 28 parameters), and ρ_θ is a scalar or a sigmoid of a few storm-level features. A 2x32 MLP is an optional upgrade at about 2k parameters.
- **Exact likelihood.** Per storm, u ~ N(μ, Σ) with Σ = diag(σ) R diag(σ) and R = (1 − ρ) I + ρ 11^T, so:
  - log det R = (n − 1) log(1 − ρ) + log(1 + (n − 1)ρ);
  - R^{-1} = (I − ρ/(1 + (n − 1)ρ) 11^T)/(1 − ρ).
  - Weight storms equally, as the project does. Optionally treat u at the floor log ε as left-censored (Tobit), and the lower-bound "censored peak" labels as right-censored.
- **Reparameterized.** Samples are smooth in θ (except the clip), so gradients come from z and e. Any roster size works, and the storm factor carries the cross-county dependence that CVaR of storm totals needs.
- **Optional tail flexibility.**
  - A sinh-arcsinh transform of ξ (Jones and Pewsey 2009; closed-form density, still reparameterized).
  - A two-component surge mixture on z_s, using the score-function estimator for the discrete indicator (the Diffusion-DFL pattern, section 10).
- **Alternative with a neat link to Ban and Rudin.** A monotone conditional quantile-function generator Q_θ(τ | x), IQN-style, trained by the pinball loss averaged over τ ~ U(0, 1) (that is, CRPS), and sampled with τ_i = Φ(ξ_i) using the same copula. The expected-loss decision needs only Q_θ(τ* | x_i), so this generator is literally a family of quantile regressions; Ban and Rudin is the single-τ special case.

### 8.3 Differentiating through the fleet-constrained allocation

| Option | Allocation model | Exactness | Cost | Verdict |
|---|---|---|---|---|
| **Closed-form common-quantile layer** | expected loss | exact for continuous crews | about 43 ms forward+backward at n = 30, S = 200 | **Use** [K] |
| **Gen-DFL contrastive pool surrogate** (forward-only LP) | CVaR LP (any solver) | surrogate; no solver differentiation | LP at S = 200: 0.07 s (n = 10), 0.30 s (n = 30), 0.75 s (n = 50); 2.9 s at n = 50, S = 500 | **Use** (faithful to the code); signal only when Idle > 0 in the tail [K] |
| Unrolled smoothed allocation (softplus hinges, projected gradient on the capped simplex, 100-200 steps) | expected loss or CVaR | approximate, controllable | cheap in torch | fallback; untested here |
| cvxpylayers on the regularized CVaR LP | CVaR | exact for the regularized problem | slow (S·n variables per storm per step), new dependency | only if a true end-to-end CVaR task loss is required |
| PyEPO 1.0.2 (SPO+, PFYL, DBB, NCE, MAP) | expected loss via the crew-grid marginal costs c_ij = −4 + 5·P̂_θ(D_i ≤ z_j) (sigmoid-smoothed CDF) | point losses on an induced cost vector | moderate | low priority; SPO+ is not Fisher-consistent for 4:1 (project finding); CVaR not representable |
| Differentiable sorting (soft ranks) | smoothing of CVaR or quantiles | n/a | small | optional; `torch.sort`/`topk` subgradients already match finite differences [K] |

**The closed-form layer.**
- Use the linear-interpolation empirical quantile Q_i(τ) of each county's S equally weighted samples, and set τ* = min(0.8, the τ with Σ_i Q_i(τ) = F). Bisection under `no_grad` finds τ*.
- Then set y = Q(τ*) + (F − Σ Q(τ*)) · g / Σ g, with g_i = ∂Q_i/∂τ at τ* (detached). The value is unchanged; the gradient gains the implicit-function term, so it respects Σ y = F.
- Why it is exactly optimal: all counties sit on order-statistic segments with the same index, so their marginal slopes −4 + 5k/S are equal and non-positive. That is the KKT condition of the separable problem, the same structure the project's slope-filling `expected_loss_dispatch` uses.
- Verified [K] on 200 random instances (n = 2-50, S = 50-400, zero-inflated, binding and slack fleets): worst relative excess loss over the exact dispatch was 4.4e-16; autograd matched finite differences to 1.1e-8; all 30 counties received gradient.
- Integer crews: train continuous, and evaluate whole-crew plans with the existing integer solvers.

**The contrastive surrogate adapted to this project** (minimization; the code's form, section 4.4):

    loss_s = max_{y in pool_s} [ CVaR_θ(y*_s) − CVaR_θ(y) ],
    CVaR_θ(y) = mean of the worst ceil(0.1 S) of L(y, d^(k)), d^(k) ~ p_θ(·|x_s)

Run `mean_cvar_allocation` forward only every k steps on detached samples to grow the pool.
- **Target y*_s in simulation:** the CVaR-optimal plan under the *true* conditional law, solved on about 1,000 or more true draws (q = p, so Theorem 5.1's error term is zero).
- **Target on real data:** there is no true law, and the hindsight plan is not unique when the fleet binds (every y ≤ d with Σ y = F is optimal). A proxy q is needed, for example the existing joint storm scenarios, and that is circular. Prefer the task loss instead.
- **Task loss (Donti et al. 2017):** the realized loss L(y_θ(x_s), d_s) with y_θ from the closed-form layer. It is well defined for the expected-loss allocation model and uses only the one realized outage vector per storm.

### 8.4 The three promised arms, the fixed allocation model, and one CVaR metric

1. **Distribution-fitted generator.** NLL only (β = 0). Feed S = 200 to 500 joint samples to the fixed allocation models, `expected_loss_dispatch` and the `cvar_90` LP.
2. **Decision-focused fine-tuning.** Same generator and the same allocation models, fine-tuned with ℓ = β · DFL + γ · NLL:
   - γ = 1, as in the paper (p. 6); β from a small grid {0.1, 1, 10} after scaling DFL to O(1), for example dividing by the storm's unconditional-to-perfect-foresight gap. The paper uses β = 10 (Table 2) and plots β ∈ {0, 0.1, 1, 10} (Fig. 3);
   - Adam at lr 1e-2 (linear) or 1e-3 (MLP); 30-100 full-batch steps over training storms;
   - early stopping with patience 5 on held-out *storms*, not random rows.
   - DFL is the contrastive CVaR surrogate (the code's variant) and/or the realized task loss through the common-quantile layer.
3. **Decision-focused point predictor (Ban and Rudin).** Quantile regression at the critical fractile, fed to the same allocation code as a one-scenario distribution, plus the fleet-aware common-τ variant (section 9).

The same metric for all arms:
- **Simulation:** for each test storm, draw M = 2,000 to 5,000 true outcome vectors and compute each plan's exact mean loss and CVaR_0.9 (project convention), plus Gen-DFL's CVaR regret against the true-law CVaR-optimal plan. Report paired differences over at least 200 test storms, with seeds.
- **Real data:** mean realized loss and empirical CVaR_0.9 over the 51 rolling test storms. The tail is about 5 storms, so label this exploratory.

### 8.5 How this fits the simulation study

These factors follow from the theory and from section 8.1. Vary one at a time from a base case:
- fleet scarcity: 25%, 50%, 100%, 150%;
- forecast noise, i.e. Var[c|x]: low, mid, high;
- surge type: storm-wide versus county-specific, and rare versus frequent;
- roster size: 5, 15, 50;
- tail level: CVaR 0.8, 0.9, 0.95;
- training storms: 30, 60, 120;
- within-storm dependence ρ: 0.2, 0.6;
- generator specification: the declared data-generating process *outside* the learned family (for example a lognormal-copula base plus a surge mixture and county-level zero inflation), with an in-family control.

The declared generator must stay separate from the learned one, as the proposal requires. The well-specified control shows the "maximum likelihood is already efficient" null.

### 8.6 What fits in about a week

The simulation harness should be shared with the main simulation study.

- **Day 1.** Generator module: linear μ and σ, scalar ρ, exact NLL, sampler. Tests: gradient check, and probability-integral-transform calibration on validation storms. Fit on the rolling splits and on simulated data.
- **Day 2.** Decision pieces:
  - port the common-quantile layer from `check_quantile_layer.py` (session scratchpad, not in the repository);
  - a forward-only CVaR pool wrapper around `mean_cvar_allocation`, with the contrastive loss from `check_cvar_pool2.py` (session scratchpad);
  - Ban and Rudin variants: customer weights and the common-τ grid.
- **Day 3.** Simulation runs on a small grid: 2 noise x 2 surge types x 3 fleets x 2 roster sizes x 3 seeds. Ablations: β = 0 versus β > 0, and expected-loss versus CVaR allocation.
- **Day 4.** Full simulation grid and the exploratory real rolling run. Freeze settings before the test runs.
- **Day 5.** Figures and write-up, with buffer.

**Stop rule.** If fine-tuning does not lower *validation* decision loss in the non-flat regimes by day 3, report the maximum-likelihood generator against Ban and Rudin, plus the mechanism (the loss identity and the flatness check), as the result. That is a legitimate methodological finding.

### 8.7 Main risks

1. **No signal under very scarce fleets.** CVaR can be flat and the gradient zero (section 8.1). Check the gradient at each fleet before fine-tuning there, and choose fleets where Idle > 0 is possible.
2. **Few storms.**
   - Fine-tuning overfits easily, and a 90% CVaR over 51 test storms rests on about 5 storms. The project already found that methods cannot be separated statistically.
   - Mitigations: tiny models, early stopping on held-out storms, and β fixed in advance on a short grid.
3. **Proxy circularity on real data.** Gen-DFL's regret needs q ≈ p. Theorem 5.1 only bounds the error by K_q · E_x[W1(p, q)], which cannot be checked, and whose constant grows like 1/α (section 2.6). Use q = p in simulation, and the realized task loss on real data.
4. **Sparse, high-variance gradients.**
   - Gradients pass only through a few order statistics.
   - Mitigations: S ≥ 200, common random numbers across steps, and optional soft sorting.
5. **Non-unique optimal plans.** With a binding fleet there are many optimal plans (the project already breaks CVaR ties toward the expected-loss plan), so the contrastive target can be ambiguous. Use a unique target: the true-law plan with the same tie rule.
6. **Convention mismatch.** Gen-DFL α is the tail fraction; the project's alpha is the confidence level.
7. **Porting code bugs** (section 7). Reimplement, do not import, since the repo pins older torch, PyEPO and Gurobi.
8. **Runtime.**
   - The CVaR LP takes up to about 0.75 s at n = 50, S = 200, and roughly 2.9 s at S = 500. Rosters reach 195 counties, so cap S at about 100 for large rosters and refresh the pool only every 5 steps.
   - The common-quantile layer is fast.
9. **Integer crews.** Train continuous, and evaluate with the integer solvers. Report the gap.

---

## 9. Ban and Rudin (2019): the decision-focused point-predictor baseline

Reference: Gah-Yi Ban and Cynthia Rudin, "The Big Data Newsvendor: Practical Insights from Machine Learning", *Operations Research* 67(1):90-108 (2019), https://doi.org/10.1287/opre.2018.1757 (working paper 2013; SSRN 2559116).

**Problem.** Choose an order quantity q after observing features x but before demand D. The cost is C(q; D) = b(D − q)^+ + h(q − D)^+. The full-information optimum is q*(x) = F^{-1}_{D|x}(r), with r = b/(b + h).

**Two one-step methods** skip estimating the demand distribution:
- **ERM over decision rules.** Rules linear in the features (optionally with transformed features), with optional ℓ1 or ℓ2 regularization:

      min_q (1/n) Σ_i C(q(x_i); d_i) + λ‖q‖

  This is a linear program (or a QP with ℓ2). The linear case is exactly linear quantile regression at level r; the paper notes its results also apply to quantile regression.
- **Kernel-weights optimization (KO).** q(x) = argmin_q Σ_i K_w(x − x_i) C(q; d_i), the r-quantile of the Nadaraya-Watson-weighted empirical demand distribution, in closed form by sorting.

**Theory (qualitative; exact statements not re-read here).**
- Sample average approximation that ignores features is inconsistent when demand depends on them.
- They give finite-sample out-of-sample performance bounds for both methods. ERM's in-sample cost is optimistic by an amount that grows with the number of features relative to n, which motivates regularization and feature selection. KO's bound depends on the bandwidth and degrades with feature dimension.

**Evidence.** Nurse staffing in the emergency department of a UK teaching hospital: the best ERM and the best KO cut out-of-sample cost by 23% and 24% against the best-practice benchmark, and the best KO is about three orders of magnitude faster than the best ERM.

**Mapping to this project** (b = 4, h = 1, so r = 0.8):
- **The existing `quantile` policy is Ban and Rudin ERM with ℓ1 on the fraction scale** (a per-customer loss; see the decision-scale point below).
  - storm_join/baselines.py:68-88: sklearn `QuantileRegressor(quantile=0.8, alpha)`, with the penalty chosen by storm-balanced validation pinball loss in customers.
  - It is fit on the *fraction* scale with storm weights (regression.storm_weights: equal total weight per storm).
  - `capped_dispatch` (baselines.py:45-53) scales plans down proportionally when they exceed the fleet.
- **Decision-scale ERM.** The pinball loss is positively homogeneous, so with d_i = N_i f_i/1000 and y_i = N_i f̂_i/1000,

      Σ_i w_i ρ_r(d_i − y_i) = Σ_i (w_i N_i/1000) ρ_r(f_i − f̂_i).

  So Ban and Rudin ERM in crews is quantile regression on fractions with weights w_i · N_i (storm weight times customers served). The current weights omit N_i, so large counties are under-weighted relative to the decision loss.
- **Fleet consistency.**
  - The KKT conditions of min Σ_i E[C_i] subject to Σ_i y_i ≤ F give y_i = Q_i(τ*), a common level τ* ≤ r.
  - A fleet-aware Ban and Rudin rule: fit quantile regression on a τ grid (0.05 to 0.80); sort each county's predictions across τ (monotone rearrangement, Chernozhukov, Fernández-Val and Galichon 2010); per storm, pick τ* by interpolation so that Σ_i N_i Q̂_{τ*}(x_i)/1000 = F.
  - Proportional scaling of the 0.8-quantiles matches this only when county quantile functions are proportional across τ.
  - With the 25% fleet, τ* is low, so the decision is driven by lower quantiles, which a single 0.8-quantile model never estimates.
- **KO corresponds to the existing kNN, CART and random-forest expected-loss policies.** Those are Bertsimas and Kallus weights plus SAA; Ban and Rudin's KO is the single-county, kernel-weight special case.
- **Why quantile regression and not SPO+** as the decision-focused point predictor: the project showed SPO+ is not Fisher-consistent for the 4:1 loss (it learns the median rule), whereas quantile regression at the critical fractile is consistent. That is the rationale the proposal gives.
- **"Holding the allocation model fixed" for a point predictor** means feeding a one-scenario distribution: the plan is the forecast capped to the fleet (existing), or the common-τ* plan (fleet-aware variant).

---

## 10. Related follow-ups worth citing or borrowing from

- **Diffusion-DFL** (Zhao, Yeh, Kong, Wang; arXiv 2510.11590, venue not checked; code github.com/GT-KOALA/Diffusion_DFL, read at commit 5f69e42).
  - Compares diffusion, *Gaussian* and deterministic predictors, each trained end to end with a KKT-differentiable SAA layer (local qpth and cvxpylayers copies).
  - Two gradient routes:
    - reparameterization through the sampler;
    - a score-function estimator. It weights each sample's log-likelihood (ELBO) gradient by w_j = −(dL/dz*)^T K^{-1} ∂g/∂z(z*, y_j), the sample's KKT influence on the decision (synthetic_example/solver_distribution_kkt.py), and never backpropagates through sampling.
  - The Gaussian reparameterized baseline is close to the generator recommended in 8.2.
  - A secondary source reports large memory savings for the score-function route [S].
  - It describes Gen-DFL as normalizing-flow based, limited by bijective architectures [S].
- **Decision-Weighted Flow Matching for contextual stochastic optimization** (arXiv 2606.16790): a newer generative-DFL alternative; not read.
- **Risk-Averse Decision-Focused Learning: Minimizing CVaR of Regret** (arXiv 2611.19575, Nov 2026): relevant to the "CVaR of regret" versus "regret of CVaR" distinction in 2.6, which the Gen-DFL paper itself mixes (main text versus the proof of Theorem 5.1); not read.
- **Global-Decision-Focused Neural ODEs** (Chen, Fioretto, Qiu, Zhu; arXiv 2502.18321): the group's outage-specific DFL, covering undergrounding and mobile generators with SAIDI. The Gen-DFL paper cites it as IEEE Transactions on Smart Grid, 2025 (p. 9).
- **Mulamba et al. (IJCAI 2021):** the contrastive and solution-caching losses that Gen-DFL's surrogate extends. The Gen-DFL paper cites the arXiv version (2011.05354, 2020; p. 10).

---

## 11. Reproducing my checks

The check scripts were in the session scratchpad and are not part of the repository. They import only project code (read-only), numpy, scipy and torch. They were run from the repository root, with `<scratchpad>` standing for the session's scratch folder:

    env PYTHONPATH=. uv run -q --python 3.13 --with-requirements storm_join/requirements.txt --with torch==2.9.1 \
        python <scratchpad>/checks/check_quantile_layer.py
    # max relative excess loss over expected_loss_dispatch, 200 instances: 4.44e-16
    # forward+backward n=30, S=200: about 43 ms; autograd vs finite differences: 1.07e-08

    ... check_cvar_pool.py    # CVaR LP timing: 0.066 s (n=10), 0.297 s (n=30), 0.745 s (n=50), 2.863 s (n=50, S=500)
                              # (its hinged loss learned nothing at a 0.4x fleet; see check_cvar_pool2.py)
    ... check_cvar_pool2.py   # the fleet-scarcity table in section 8.1 (un-hinged loss, as in the official code)

    env PYTHONPATH=. uv run -q --python 3.13 --with-requirements storm_join/requirements.txt \
        python -I <scratchpad>/review/gendfl_pdf/check_paper_claims.py
    # Table 1 arithmetic: reductions of 58.5% (Diff-DRO) and 48.6% (SPO+) at portfolio degree 8, 83.7% at
    #   shortest-path degree 8, 19.6% and 10.3% at knapsack degree 2; Gen-DFL third at knapsack degree 6, fifth on COVID
    # Theorem 5.1: |dCVaR| / W1 = 1/alpha in the two-point example; |A - B| = 2.0 against the stated 0.4 at alpha = 0.1
    # Appendix A.3 stability step: minimizers 0.1 apart against the printed bound 0.01; sqrt(2T/mu) = 0.1

The cloned repositories (gen_dfl at c90f80c, Diffusion_DFL at 5f69e42) were also kept in the session scratchpad. They were read only and never executed.
