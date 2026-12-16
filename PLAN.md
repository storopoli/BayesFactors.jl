# Plan for v0.1.0

This file tracks the work up to the first release. Each pull request updates it, and the
last pull request before the release deletes it.

Nothing below has been run in Julia yet unless a milestone is ticked. Statements about other
packages are marked **[R]** when read from source at the named tag (file and line given),
**[O]** when observed by running the named versions, and **[A]** when assumed.

## Milestones

One pull request each, in this order.

- [x] 0. Repository: licences, README, AGENTS.md, this file
- [x] 1. Package skeleton: `Project.toml`, module, test environments, Aqua, formatter, CI, docs scaffold
- [x] 2. Spike: chain to unconstrained draws to evidence on three conjugate Turing models (section 4)
- [x] 3. Evidence layer: proposal, iteration, NSE, diagnostics (section 3)
- [x] 4. Turing extension and extraction suite (section 4)
- [x] 5. Comparison layer: `bayesfactor`, `posterior_probabilities`, Savage-Dickey (sections 2, 5)
- [x] 6. Default tests: t, proportion, correlation, with R fixtures (section 6)
- [x] 7. Docs and README usage
- [x] 8. Textbook data sets in the R fixtures (section 7)
- [x] 9. Cross-check of the evidence layer against R's bridgesampling (section 7)
- [x] 10. Review fixes: evidence layer, comparison layer and Savage-Dickey
- [x] 11. Review fixes: default tests
- [x] 12. Review fixes: Turing extension
- [x] 13. API changes before the release (section 2)
- [x] 14. Bibliography in the docs: DocumenterCitations, `docs/src/refs.bib`
- [ ] 15. Release: delete this file, check the registration list in section 8

After the release, in other repositories: a companion script and a lecture section for
`storopoli/Bayesian-Statistics`, and a blog post (section 9).

## 1. Scope and dependencies

v0.1.0 contains:

- bridge sampling with a normal proposal, a numerical standard error (NSE) and diagnostics;
- a package extension for Turing models sampled into FlexiChains chains;
- Bayes factors, posterior model probabilities, and the Savage-Dickey density ratio for a
  null value inside the prior's support;
- the JZS t-test (one-sample, paired, two-sample; two-sided), a proportion test and a
  correlation test.

Later: warp-III proposal, Savage-Dickey at a boundary, MCMCChains extension, one-sided and
interval nulls, JZS regression and ANOVA, threaded evaluation, covariance between evidence
estimates.

Hard dependencies: `LinearAlgebra`, `Random`, `Statistics`, Distributions `0.25`,
LogDensityProblems `2`, LogExpFunctions `0.3, 1`, MCMCDiagnosticTools `0.3.15`, QuadGK `2`,
SpecialFunctions `2`. Each is added in the pull request whose code first uses it.
Milestone 3 added `LinearAlgebra`, `Random`, `Statistics` (compat `1`),
LogDensityProblems, LogExpFunctions and MCMCDiagnosticTools. With those bounds, Julia 1.10.14
and 1.13.5 both resolve LogDensityProblems 2.2.1, LogExpFunctions 1.0.6 and
MCMCDiagnosticTools 0.3.20, and the core tests also pass on 1.10.14 with
MCMCDiagnosticTools 0.3.15 **[O]**. Milestone 5 added Distributions (`UnivariateDistribution`,
`logpdf` and `extrema` for the Savage-Dickey prior). Milestone 6 added QuadGK (the quadrature
of all three default tests; 2.11.3 resolved) and SpecialFunctions (`logbeta`; 2.9.2).
HypergeometricFunctions `0.3` was planned for the correlation test and is not a dependency:
its `_₂F₁` is inaccurate or fails over part of the range the test accepts, and the test uses
Euler's integral with QuadGK instead (section 6). Test-only: StableRNGs `1`, Distributions
`0.25` (posterior sampling and reference densities), SpecialFunctions `2` (log-gamma in
reference values), QuadGK `2` (BigFloat reference quadratures) and TOML `1` (the R
fixtures).

- MCMCDiagnosticTools gives `ess` (bridge weights), `mcse` (NSE, Savage-Dickey) and `rhat`.
  Releases before 0.3.15 are not used because 0.3.0 accepts only 3-d arrays **[R: v0.3.0
  src/ess_rhat.jl L260; v0.3.15 L263]**. At v0.3.20 all three take `(draws, [chains[,
  parameters...]])`: a vector is one chain, a matrix is `(draws, chains)`, and a 3-d array
  returns one value per parameter while a matrix returns a scalar **[R: src/ess_rhat.jl
  L226-227, src/utils.jl L197-215]**. `ess(x; kind = :basic)`, `mcse(x; kind =
  Statistics.mean)` (which is `std / √ess`, src/mcse.jl L45-51) and `rhat(x; kind = :rank)`
  return `Float64` values as described **[O]**.
- QuadGK is for the default tests and SpecialFunctions for the correlation test only.

Weak dependencies: DynamicPPL `0.42.14` and FlexiChains `0.6, 0.7`, with one extension,
`BayesFactorsFlexiChainsExt = ["DynamicPPL", "FlexiChains"]`, added in milestone 4. FlexiChains
0.7 stays in compat because its test passes (section 4) **[O]**. The Turing test environment
adds Turing `0.49`, AbstractMCMC `5`, Aqua, LogDensityProblems, LogExpFunctions, Logging,
SpecialFunctions, StableRNGs, Statistics and MCMCChains `7` (only to check the error for
another chain type); the FlexiChains 0.7 environment has no Turing.

Julia `1.10`. The extension effectively needs 1.10.8, because DynamicPPL and FlexiChains do
**[R: their Project.toml at v0.42.14, v0.6.46, v0.7.5]**.

There is no MCMCChains extension. Turing 0.49.1 samples into FlexiChains by default and its
MCMCChains compat stops at 7 **[R: Turing v0.49.1 Project.toml, src/mcmc/Inference.jl L61]**.

## 2. Public API

Every comparison returns evidence for the first argument over the second, or the alternative
over the null. `inv` flips it. Errors are carried on the log scale.

### Evidence

```julia
bridgesampling([rng,] ℓ, draws; proposal = NormalProposal(), split = true,
               nproposal = nothing, ess = true, tol = 1e-10, maxiter = 1_000,
               logdensities = nothing, warn = true, overlap_limit = 0.01,
               weight_share_limit = 0.2, chain_discrepancy_limit = 4.0,
               rhat_limit = 1.05, nse_limit = 0.1) -> BridgeEstimate
bridgesampling([rng,] model::DynamicPPL.Model, chain; kwargs...)   # extension
logevidence(e)
nse(e)
LogEvidence(value, nse = 0.0)   # analytic values or other estimators
```

- `ℓ` implements the LogDensityProblems interface: `capabilities` not `nothing`, `dimension`
  and `logdensity` **[R: LogDensityProblems v2.2.1 src/LogDensityProblems.jl L67-120]**.
  `bridgesampling` checks the first two and calls only `logdensity` and `dimension`. It is the
  unnormalised log posterior on the unconstrained scale, log-Jacobian and every normalising
  constant included. The interface allows a log density to be shifted by a constant (same
  file, L105-118); here the constant ends up in the log evidence, and the docstring says so.
- `draws` is `(draws, chains, parameters)`, or a matrix `(draws, parameters)` for one chain.
  The matrix layout is this package's own: MCMCDiagnosticTools reads a matrix as
  `(draws, chains)`, so a one-chain matrix is reshaped to `(draws, 1, parameters)` before any
  diagnostic call **[R: v0.3.20 src/ess_rhat.jl L226-227]**.
- `proposal = NormalProposal()` is fitted to the draws. `NormalProposal(μ, Σ)` is a fixed
  proposal (checked symmetric and positive definite); it ignores `split` and every draw goes
  into the estimator. `split = false` with a fitted proposal uses every draw both to fit and in
  the estimator.
- `proposal::AbstractProposal` (milestone 13). `NormalProposal <: AbstractProposal` is the
  only subtype in v0.1, and `BridgeEstimate{P}` has `proposal::P`, so warp-III (v0.2) can be
  added without changing either. `bridgesampling` calls only internal functions that
  dispatch on the proposal type (`_isfitted`, `_dimension`, `_fit`, `_rand`, `_logpdf`, and
  `_proposal_flag` and `_summary` with defaults), described in a comment in
  `src/proposals.jl`. That interface is not public in v0.1; a test-only diagonal normal
  proposal runs through it.
- `nproposal` is `N₂`, the number of proposal draws; `nothing` means `N₁`, the number of
  posterior draws in the estimator.
- `logdensities` holds `logdensity(ℓ, θ)` at every posterior draw: size `(draws, chains)`, or
  a vector for a matrix of draws. It replaces the evaluation of `ℓ` at the posterior draws
  only; every value is checked, including the fitting half.
- Contract, stated in the docstring: the draws are stationary, equally weighted draws from
  the posterior of exactly this model and data.
- `BridgeEstimate <: AbstractEvidence` holds `logevidence`, `nse`, `failure` (the reason, or
  `nothing`), `converged`, `iterations`, `bisection`, `ndraws` (`N₁`), `nchains`, `nparams`,
  `nfit`, `nproposal`, `ess` (`N₁ₑ`), `s1`, `overlap`, `max_weight_share`,
  `chain_logevidence`, `chain_nse`, `chain_discrepancy`, `rhat_max`, `integer_params`, the
  proposal, the log ratios `l1` (a `(draws, chains)` matrix) and `l2`, and `flags`, the
  diagnostics that fired. Its docstring says which parts are stable (`logevidence`, `nse`,
  `flags`, `failure`, `converged`, `ndraws`, `nchains`, `nparams`, `ess` and the diagnostic
  values with threshold keywords) and that the rest, and its positional constructor, may
  change between minor versions (milestone 13).
- A failed estimate has `logevidence = NaN` and `bayesfactor` refuses it.

```
BridgeEstimate
  log evidence: -146.2931 ± 0.0042 (NSE)
  4000 posterior draws (ESS 3120) in 4 chains, 4000 proposal draws, 5 parameters
  converged in 9 iterations, estimated overlap 0.87
  proposal: full covariance from 4000 draws
```

A last line `flags: ...` lists the diagnostics that fired. The log evidence is rounded to the
NSE's second significant digit.

### Comparison

```julia
bayesfactor(e1, e2; models = ("first", "second"), warn = true) -> BayesFactor   # logbf, nse, inv
posterior_probabilities(es::NamedTuple; prior = nothing, warn = true) -> ModelProbabilities
savagedickey(draws, prior::UnivariateDistribution, θ0;
             support = extrema(prior), bandwidth = :silverman, warn = true,
             nse_limit = 0.1, kish_limit = 30, smoothing_limit = 8) -> SavageDickeyEstimate
savagedickey(draws, prior_draws, θ0; support, bandwidth = :silverman,
             prior_bandwidth = :silverman, kwargs...) -> SavageDickeyEstimate
```

Both propagation formulas assume independent evidence estimates, which holds when each comes
from its own chains and its own proposal draws. The docstrings say so.

- Types: `AbstractBayesFactor` with `logbf`, `nse`, `inv` and the fields `models` (the two
  names, numerator first) and `label` (what was computed; may be empty). `BayesFactor` holds
  `logbf`, `nse`, `abserr`, `models`, `label` and `flags`, the two estimates' flags as a
  tuple of two `Vector{Symbol}` (milestone 13; empty from `LogEvidence` and the default
  tests). `inv` swaps them with the models; `==` and `hash` compare by value. `SavageDickeyEstimate` (section 5) is the
  other subtype, so the diagnostics stay on the result and `inv` keeps them. This mirrors
  `AbstractEvidence`, `LogEvidence` and `BridgeEstimate`.
- Bayes factor: `log BF₁₂ = ℓ̂₁ − ℓ̂₂` with `nse = √(nse₁² + nse₂²)`. A failed estimate
  (`NaN`) is an `ArgumentError` that carries the `failure` of a `BridgeEstimate`; so is an
  NSE that is `NaN` or infinite and a log evidence of `+Inf`. `LogEvidence` and
  `BayesFactor` refuse an infinite NSE. `−Inf` is allowed (log BF `±Inf`), but
  both `−Inf` is an error.
- `show` prints the log Bayes factor ± NSE (rounded as for the log evidence) and the Bayes
  factor with the interval `exp(log BF ± 1.96·nse)`, labelled `95% numerical error`, to
  enough digits to show the error. Beyond `|log BF| = 700` it prints a power of ten,
  mantissa and exponent from `log BF / log 10`, checked against `BigFloat` at ±5000, 800 and
  −1e5. With `nse = 0` there is no interval; `abserr > 0` adds a `deterministic error` line,
  and the log BF is printed to the digits that `abserr` resolves, at most 6 significant
  digits, or 2 decimals when the integer part has more than 4 digits (milestone 7).
- Model probabilities: `pₖ = softmax(ℓ̂ₖ + log πₖ)` in log space, with the `ℓ̂ₖ` centred at
  their maximum before `log πₖ` is added, so shifts of ±1e5 change nothing and equal log
  evidences of −1e20 keep the prior odds. The prior weights are normalised without
  overflow, and `log πₖ` comes from the log weights when `πₖ` would underflow. The standard
  errors use a scaled norm, so their squares cannot underflow.
  First-order delta method, `Var(pₖ) = pₖ² [(1 − pₖ)² nseₖ² + Σ_{j≠k} pⱼ² nseⱼ²]`:
  checked by differentiating `softmax` (`∂pₖ/∂xⱼ = pₖ(δₖⱼ − pⱼ)`) and by simulation, where
  NSEs of 0.05 to 0.15 give the simulated standard deviations to 2%; with one NSE of 0.8 the
  formula overstates them by 13% **[O]**. `1 − pₖ` is summed from the other probabilities.
  A warning fires when any NSE exceeds 0.5. `prior`: `nothing` (equal), a named tuple with
  the same names in any order, or a vector or tuple in model order; positive and finite,
  normalised to sum to one (so weights are prior odds). Results: `p[:name]` and `p[i]` give
  a probability; the fields `probabilities`, `nse`, `prior`, `logevidence` and
  `logevidence_nse` are named tuples, so `p.nse.name` and `p.nse[i]` both work.
- `BayesFactor` keeps Monte Carlo error in `nse` and quadrature error in `abserr`.
- Flags (milestone 13): `bayesfactor` and `posterior_probabilities` copy each
  `BridgeEstimate`'s flags into the result, print them only when there are any (a line
  `flags (name): ...` per flagged model; `, flags: ...` on a model's line of
  `ModelProbabilities`), and emit one warning naming the flagged models. `warn = false`
  silences it, and for `posterior_probabilities` also the NSE warning. `ModelProbabilities`
  has `flags`, a named tuple of `Vector{Symbol}`, and `haskey`, `values` and `pairs`. The
  one-line `show` of `BayesFactor` ends with `models = (...)`. `SavageDickeyEstimate` keeps
  one `flags` vector for the estimate as a whole, and `inv` keeps it.
- For milestone 6: build results with `BayesFactor(logbf; abserr, label)`, which defaults to
  `nse = 0` and `models = ("alternative", "null")`, with a label such as `"JZS t-test,
  one-sample, rscale = 0.7071"`. `logbf` may be `±Inf` but not `NaN`; there is no failure field,
  so a quadrature that fails must throw. The constructor is documented in the type's
  docstring but not advertised to users.

```
BayesFactor: alt over null
  log BF: 3.214 ± 0.0058 (NSE)
  BF:     24.9 (24.6 to 25.2, 95% numerical error)
```

### Default tests

```julia
ttestbf(x; μ0 = 0, rscale = √2/2)                # one-sample
ttestbf(x, y; paired = false, μ0 = 0, rscale = √2/2)  # two-sample or paired
ttestbf(; t, n1, n2 = 0, rscale = √2/2)          # from summary statistics
proportionbf(y, n; p0 = 0.5, rscale = 1/2)
correlationbf(x, y; rscale = 1/3)
correlationbf(; r, n, rscale = 1/3)              # from summary statistics
```

Each returns a `BayesFactor` (alternative over null) with `nse = 0`, `abserr` from the
quadrature and rounding (0 only for an infinite result; the correlation test at r = 0 needs
no quadrature), and a label naming the test and scale: `"JZS t-test, one-sample, rscale =
0.7071"` (also `paired`, `two-sample`), `"proportion test, rscale = 0.5, p0 = 0.5"`, `"correlation test, rscale = 0.3333"`. The
labels say `rscale` because `r` is also the sample correlation. The paired test takes `μ0`
(milestone 13): the one-sample test on the exact differences less `μ0`. The one-sample
and paired labels end with `", μ0 = ..."` when `μ0 ≠ 0`; the two-sample test refuses a
nonzero `μ0`. The summary form of the
correlation test takes `r` and `n`, as `ttestbf` takes `t`, `n1` and `n2`; the proportion test
needs none, since `y` and `n` are already its summary statistics.

### End-to-end example for the README

```julia
using Turing, BayesFactors, StableRNGs

@model function null(y)
    σ ~ Exponential(1)
    for i in eachindex(y); y[i] ~ Normal(0, σ); end
end
@model function alt(y)
    μ ~ Normal(0, 1)
    σ ~ Exponential(1)
    for i in eachindex(y); y[i] ~ Normal(μ, σ); end
end

rng = StableRNG(1)
y = 0.4 .+ randn(rng, 30)
chain0 = sample(rng, null(y), NUTS(), MCMCThreads(), 2_000, 4)
chain1 = sample(rng, alt(y),  NUTS(), MCMCThreads(), 2_000, 4)

e0 = bridgesampling(rng, null(y), chain0)
e1 = bridgesampling(rng, alt(y),  chain1)
bayesfactor(e1, e0)
posterior_probabilities((; alt = e1, null = e0))
```

## 3. Bridge sampling

From Meng and Wong (1996), Gronau et al. (2017) and Frühwirth-Schnatter (2004). Notation:
`q` unnormalised posterior, `g` proposal density, `l = log q − log g`.

1. **Split.** The first `⌊n/2⌋` draws of every chain fit the proposal; the rest go into the
   estimator. Tests also use independent fitting and evaluation draws, because adjacent halves
   of a short chain are still dependent.
2. **Proposal.** Multivariate normal with the mean and covariance of the fitting draws, through
   a Cholesky factor; sampling and log density written by hand. Checks, and what each failure
   does:
   - Fewer than 2 fitting draws, a parameter that is constant in them (checked on the
     values, since the computed variance of a constant column can be positive), or a mean or
     variance that is not finite: error. A parameter constant over all draws, or over the
     draws that go into the estimator, is an error before that.
   - No more fitting draws than parameters: the diagonal, directly. A ridge on a rank-deficient
     estimate leaves directions with almost no variance, which ruins the overlap.
   - The condition number of the correlation matrix `R` of the fitting draws above `condlimit`
     (default `1e12`), or no Cholesky factor: a ridge `R + λI`, which is `Σ + λ diag(Σ)`, with
     `λ` the smallest value that gives condition number `max(condlimit/10, √condlimit)`
     (`condlimit/10` alone gave no ridge for `condlimit ≤ 10`). The ridge is scaled by
     each parameter's own variance rather than the mean variance, which would swamp parameters
     on small scales. If the ridged matrix still fails, the diagonal.
   - The result records `covariance` (`:full`, `:ridge`, `:diagonal`, `:fixed`), `ridge` and
     `cond`, and a fallback fires the `:proposal` flag.
   - A fixed covariance is converted to `Float64`, then checked finite, symmetric entry by
     entry on the correlation scale (`|Σᵢⱼ − Σⱼᵢ| ≤ 1e-10 √(ΣᵢᵢΣⱼⱼ)`) and positive definite.

   The limit is a numerical safeguard: the proposal is the normal defined by its own factor,
   so an inaccurate factor costs nothing, while the ridge widens the posterior's thinnest
   direction. Two parameters with correlation `1 − 1e-12` (condition number `2e12`), 2000
   draws in the estimator: the full covariance gives NSE 0.0005; the ridge at `condlimit =
   1e10` widens the thin direction 45-fold in standard deviation (NSE 0.093, overlap 0.10),
   at `1e12` 4.5-fold (NSE 0.028, overlap 0.56) **[O]**.
3. **Sizes and weights.** `N₂ = N₁` proposal draws by default. `s₁ = N₁ₑ/(N₁ₑ + N₂)`, with
   `N₁ₑ` the median over parameters of `ess(...; kind = :basic)` on the evaluation draws,
   capped at `N₁`. This is a heuristic for correlated draws; the estimator is consistent for
   any `s₁`. `ess = false` uses `N₁`. `ess` gives `NaN` with a warning when the draws per chain
   it is given, halved, are at most 4 **[R: MCMCDiagnosticTools v0.3.20 src/ess_rhat.jl
   L469-480]**, so each chain needs at least 10 draws in the estimator: 19 per chain with
   `split = true`, not 20 as written before **[O]**. The NSE needs the same through `mcse`, so
   `ess = false` does not lift the requirement, and fewer draws are an error.
4. **Iteration, in log space.** With `l* = median(l₁)` and `ρ = log r`:
   - `log num = logsumexp_j[(l₂ⱼ − l*) − logaddexp(log s₁ + l₂ⱼ − l*, log s₂ + ρ)] − log N₂`
   - `log den = logsumexp_i[−logaddexp(log s₁ + l₁ᵢ − l*, log s₂ + ρ)] − log N₁`
   - `ρ ← F(ρ) = log num − log den`, starting from `ρ = 0`; `log p̂(y) = ρ + l*`.
5. **Stopping rule.** Stop when `|Δρ| = |F(ρ) − ρ| < tol`. At `maxiter`, switch to bisection on
   `F(ρ) − ρ`: bracket by doubling steps from the last iterate, then halve until
   `|F(ρ) − ρ| < tol` or the bracket cannot be split. Checked, with a condition **[O]**: the
   derivative of each log-sum in `ρ` is minus a weighted mean of `s₂e^ρ/(s₁e^x + s₂e^ρ)`,
   which lies in (0, 1), so `F′ = B − A` with `A, B ∈ (0, 1)` and `F′ ∈ (−1, 1)`; `F(ρ) − ρ`
   is strictly decreasing. It has exactly one root when every `l₁` is finite and at least one
   `l₂` is finite: `F` then tends to `log mean(e^{l₂})` as `ρ → ∞` and to
   `log(#finite l₂ / N₂) − log mean(e^{−l₁})` as `ρ → −∞`, both finite. If every `l₂` is
   `−Inf`, `F ≡ −Inf` and there is no root (rule 6). A test evaluates `F` independently in
   `BigFloat` and confirms both properties and the root. Since `|F′| < 1` everywhere, the
   distance of the fixed-point iterate to the root strictly decreases, so the iteration
   converges in exact arithmetic and bisection is a safeguard for slow cases. A test forces
   the fallback with `maxiter = 3` and `maxiter = 0` and gets the same answer to `1e-8`.
6. **Non-finite and degenerate inputs.**
   - Non-finite draws are an error.
   - `-Inf` at a proposal draw is valid and contributes zero.
   - `NaN` or `+Inf` anywhere, or `-Inf` at a posterior draw, is an error with the count.
   - All proposal draws at `-Inf` is a failed estimate.
   - Constant bridge terms give a variance term of exactly 0, decided before any ESS call.
   - An NSE that is not finite, from an MCSE of `NaN`, is a failed estimate.
   - `tol` and the threshold keywords are converted to `Float64` and must be finite and ≥ 0.
7. **NSE.** With `p̂ = q/p̂(y)`, `f₁ = p̂/(s₁p̂ + s₂g)` at proposal draws and
   `f₂ = g/(s₁p̂ + s₂g)` at posterior draws,
   `RE² = Var(f₁)/(N₂ mean(f₁)²) + (mcse(f₂; kind = mean)/mean(f₂))²` and `nse = √RE²`.
   `mcse` runs on the `(draws, chains)` matrix of the `f₂` values, with the same `s₁` as the
   iteration. Both terms are invariant to scaling all `f₁`, or all `f₂`, so each set is
   computed in log space and divided by its largest value before exponentiating; otherwise
   they underflow for a proposal far from the posterior (to `NaN` or a spurious 0 **[O]**).
   The NSE is validated against the spread over replications (section 7), not
   against another package's error estimate. Checked: this is the first-order relative error of
   the bridge estimator with bridge function `1/(s₁q + s₂rg)`, the two terms independent
   because the proposal draws are independent of the posterior draws. For the iterated
   estimator, linearising `mean_g[q h_r] − r mean_p[g h_r] = 0` around the true `r`, the terms
   from the dependence of `h_r` on `r` cancel, so the same formula holds for any `s₁`. The
   calibration in section 7 passes **[O]**.

Detected, with a field in the result, a flag in `flags`, and a warning when `warn = true`:

| Failure | How | Threshold keyword, default |
|---------|-----|----------------------------|
| Non-convergence | `converged = false` after the bisection fallback | `tol` |
| Proposal fallback | `proposal.covariance` is `:ridge` or `:diagonal` | `condlimit` of `NormalProposal`, `1e12` |
| Poor overlap | `overlap`, the mean over proposal draws of `2p̂/(p̂ + g)`, an estimate of `∫ 2pg/(p + g) ≤ 1`. It can exceed 1 and is not clamped | `overlap_limit`, 0.01 |
| A few draws dominating | `max_weight_share`: the largest term's share of the numerator or the denominator sum | `weight_share_limit`, 0.2 |
| Sensitivity to the evaluation subset | Rerun the iteration per chain with the shared proposal draws (`chain_logevidence`, `chain_nse`); `chain_discrepancy = max_j \|ℓ̂ⱼ − ℓ̂\| / nseⱼ`. Needs two chains. It cannot see symmetric separated modes; a regression test documents that. A per-chain estimate or NSE that is not finite makes it `NaN`, which fires with two or more chains | `chain_discrepancy_limit`, 4 |
| Chains that disagree | `rhat_max`, the largest rank-normalised split R-hat over parameters, from all draws, over those where it is not `NaN`; a `NaN` R-hat fires as well | `rhat_limit`, 1.05 |
| Integer-valued column | `integer_params`; the extension rejects discrete latent variables | none |
| Large error | `nse` | `nse_limit`, 0.1 |

Changes from the earlier table, both **[O]**:

- The overlap was `mean(f₁)`, with the iteration's weights. As `s₁ → 0` that tends to
  `∫ p = 1` whatever the overlap; it equals 1 in the limit, because `p̂(y)` is then the
  importance sampling estimate. Observed: a two-mode target with one chain per mode has
  `N₁ₑ ≈ 5`, `s₁ = 0.0024` and `mean(f₁) = 0.999`, confirmed by quadrature. The same happens
  for `N₂ ≫ N₁`. Equal weights do not depend on the sample sizes.
- The per-chain rerun is compared through each chain's own NSE. The absolute spread grows with
  the NSE: 0.9 on a healthy five-parameter target with 4 × 20 draws, while the 0.3/0.7 mixture
  below gave only 0.22 to 0.4.

How the thresholds were set (`StableRNG`, iid draws unless stated) **[O]**:

- Healthy targets, t₅ and skew in 1, 5 and 20 parameters, 4 chains of 100 to 2000 iid draws,
  30 seeds each: `chain_discrepancy` at most 2.9, `max_weight_share` at most 0.14, `rhat_max`
  at most 1.043, `overlap` down to 0.066 on the 20-parameter skew target, whose estimates were
  still within 2.2 NSE. With 20 draws per chain these reach 5.8, 0.92, 1.17 and 0.006, with
  NSEs up to 1.2 in 20 parameters: too few draws, and the flags say so. Skew with AR(1) draws, ϕ = 0.9: with
  500 draws per chain (ESS about 25 per chain) `rhat_max` reaches 1.12 and fires, as it
  should for chains that short; with 2000 draws it is at most 1.03, and the other
  diagnostics stay quiet in both.
- Fixed proposal `N(δ, 1)` for `N(0, 1)`, 4000 draws, 50 seeds: the NSE stays calibrated
  (variance ratio 0.99 to 1.3) down to `δ = 6`, overlap 0.004 and weight share 0.12, and fails
  at `δ = 8` (overlap 5e-5, weight share 0.89, variance ratio 2.9). A proposal 16 times too
  wide in 5 dimensions fails the same way (overlap 2e-4, ratio 5.5, mean error −4.4 SE).
- Mixture of `N(±a, 1)`, one chain per mode: weights 0.3/0.7 give `chain_discrepancy` 5.5 to
  13 with 1000 draws per chain; equal weights give at most 1.6 (undetected), and R-hat is
  about 1.8 in both cases. With one chain per mode the ESS weighting drives `s₁` towards 0,
  and the pooled estimate stayed within 1.5 NSE of the truth in every case tried.
- The NSE limit 0.1 is the plan's. The nse flag fires before the NSE stops being calibrated.

Documented only: a mode no chain visited; modes with matching marginal moments; models whose
structure changes between draws **[R: DynamicPPL v0.42.14 src/logdensityfunction.jl
L172-177]**; improper priors; unnormalised terms added with `@addlogprob!`; models fitted to
different or differently transformed data.

## 4. Turing extension and the spike

Implemented in `ext/BayesFactorsFlexiChainsExt.jl` (milestone 4). Read at DynamicPPL v0.42.14
and FlexiChains v0.6.46 and v0.7.5. Run with Turing 0.49.1, DynamicPPL 0.42.14, FlexiChains
0.6.46, Bijectors 0.16.6 and ForwardDiff 1.5.1 on Julia 1.10.14 and 1.13.5, and with
FlexiChains 0.7.5 for the 0.7 test **[O]**.

```julia
# layout from the first draw: no prior draw, no use of the global RNG
v0 = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator(),
                     RawValueAccumulator(true))
_, v0 = init!!(model, v0, FromChain(chain, 1, 1), LinkAll())
# error if a prior in get_priors(v0) is discrete, or if the chain has a parameter that no
# name in get_raw_values(v0) subsumes or is subsumed by (`:=` names are included), or if a
# chain key holds another number of values than the tilde variables it subsumes, at any draw
ldf = LogDensityFunction(model, getlogjoint_internal, v0)

vi0 = OnlyAccsVarInfo(LogPriorAccumulator(), LogJacobianAccumulator(),
                      LogLikelihoodAccumulator(), VectorParamAccumulator(ldf))
for j in 1:nchains, i in 1:niters              # positional, whatever the chain's labels
    _, vi = init!!(model, vi0, FromChain(chain, i, j), LinkAll())
    θ[i, j, :] .= get_vector_params(vi)        # copy: the accumulator reuses its buffer
    lp[i, j]    = getlogjoint_internal(vi)
    # getlogjoint(vi) against the chain's stored logjoint, every draw
end
# logdensity(ldf, θ[i, j, :]) against lp[i, j] at 10 draws spread over the chains
bridgesampling(rng, CheckedLogDensity(ldf, model, vi0), θ; logdensities = lp, kwargs...)
# a caller's `logdensities` would override lp: every model-and-chain method rejects it first
```

`FromChain(chain, i, j)` wraps `InitFromParams(chain, i, j, nothing)`: it names the variable
when the chain has no value for it or stores `missing`, and converts continuous scalars and
vectors to the distribution's float type, at least `Float64` (cost, below; a `Float32`
prior rounded `Float64` draws before milestone 12). `CheckedLogDensity` evaluates a
proposal draw through `InitFromVector(x, ldf)` with the same accumulators, so that a draw at
which the model has other variables is an error.

| Call | Read at (DynamicPPL v0.42.14 unless stated) |
|------|---------|
| `LogDensityFunction(model, getlogdensity, oavi::OnlyAccsVarInfo)` | `src/logdensityfunction.jl` L359-376 |
| `LogDensityProblems.logdensity(ldf, x)`, `dimension(ldf)` | same file, L529-547, L567-569 |
| `InitFromVector(x, ldf)` | same file, L660-673 |
| `getlogjoint_internal(vi) = logprior + loglikelihood − logjac` | `src/abstract_varinfo.jl` L24-25 |
| `VectorParamAccumulator(ldf)`, `get_vector_params(vi)` | `src/accumulators/vector_params.jl` L19-26, L131-141 |
| `VectorValueAccumulator()`, `get_vector_values` | `src/accumulators/vector_values.jl` L58; `src/onlyaccs.jl` L77-79 |
| `RawValueAccumulator(include_colon_eq)`, `get_raw_values` | `src/accumulators/raw_values.jl` L17-33 |
| `PriorDistributionAccumulator()`, `get_priors(vi)` | `src/accumulators/priors.jl` L1-18 |
| `OnlyAccsVarInfo(accs...)` | `src/onlyaccs.jl` L23-25 |
| `init!!(model, vi, init_strategy, transform_strategy)` | `src/model.jl` L816-823 |
| `init(rng, vn, dist, strategy)`, `InitFromParams` on a `VarNamedTuple` | `src/contexts/init.jl` L13, L171-190 |
| `LinkAll()`, `requires_threadsafe` | `src/transformed_values.jl` L188-189; `src/model.jl` L103-107 |
| Exports | `src/DynamicPPL.jl` L90-176 |
| Chains store `logjoint` by default | `src/chains.jl` L77-90 |
| `InitFromParams(chain, iter, chain_index, fallback)` | FlexiChains v0.6.46 `ext/FlexiChainsDynamicPPLExt.jl` L282-289, L357-391 |

What the design depends on, each **[O]** unless marked:

- The fallback must be `nothing`. A variable missing from the chain then throws `Variable σ
  not found in chain and no fallback strategy provided.` (an `ErrorException`), which
  `FromChain` turns into an `ArgumentError` naming the variable and saying that the chain
  was not sampled from this model. The default fallback, `InitFromPrior()`, draws it from its
  prior without a message, and the `LogDensityFunction` gains a dimension.
- The converse is silent in DynamicPPL: a chain variable that the model does not have is
  ignored. A chain sampled with σ, used with `fix(model, (; σ = 1.0))`, gave numbers; only
  the stored `logjoint` differed. The extension compares `FlexiChains.parameters(chain)` with
  the names in `get_raw_values(v0)` using `subsumes` in both directions, so a chain key `x`
  matches model variables `x[1]` and `x[2]`. That alone let a chain key `x` with two values
  pass for a model that uses only `x[1]`. Since milestone 12 the number of values under each
  chain key is compared, at every draw, with the values of the tilde variables
  (`keys(get_priors(v0))`, which leaves out `:=` names) that it subsumes, read from
  `get_raw_values(v0)`; only real numbers and real arrays are counted (an `LKJCholesky`
  draw, a `Cholesky`, is not). Turing stores contiguous elements under one key (`x` for
  `x[1:2]`, `A` for `A[i, j]`) and a vector with gaps under one key per element (`x[1]`,
  `x[3]`), so the counts match for chains that Turing produced **[O]**.
- FlexiChains' own `reevaluate` cannot be used. It hard-codes `UnlinkAll()` (L424), so
  `logjoint(model, chain)` gives constrained-space densities without the Jacobian **[R]**.
- `get_vector_params` returns the accumulator's own buffer and `reset` keeps it
  (`vector_params.jl` L89-92, L140), so each row is copied.
- Stored `logjoint`: Turing stores it under `FlexiChains.Extra(:logjoint)`. The recomputed
  `getlogjoint(vi)` is compared at every draw, since it costs nothing extra, with
  `|r − s| ≤ min(1e-8 max(1, |s|), 1e-4)`; draws whose stored value is `missing` are
  skipped, and a chain without the key is not checked. A stored value that is not finite is
  an error before any comparison (`Inf ≤ Inf` let `+Inf` pass). The cap is from milestone 12:
  without it a log joint near 1e9 admitted a difference of 10. The difference was exactly 0
  in the spike and on NUTS chains of 500 draws with log joints from −40 to −28,000 **[O]**,
  so the cap rejects no honest chain unless one rounding unit of `s` exceeds `1e-4`
  (`|s|` above about 1e12) and Turing's computation of `s` differs from the extension's. A
  change of `1e-6` at one draw fires, a relative change of `1e-10` does not, and at a log
  joint near −1e9 a change of `1e-3` fires. With one data point changed, every draw differs.
- Spot check: `logdensity(ldf, θ[i, j, :])` against `lp[i, j]` at 10 draws spread over all
  chains, same tolerance. It fires for a model that calls `rand` outside a tilde statement
  when the chain has no stored `logjoint`; with one, the `logjoint` check fires first.
- Discrete latent variables: a `Poisson` latent is extracted silently as θ = 2.0 (its
  `DynamicLink` is the identity). `d isa Distribution{<:Any,Discrete}` on
  `values(get_priors(v0))` finds it, and `Bernoulli` in a `filldist`; the error names all of
  them.
- Thread-safe models: `setthreadsafe(model, true)` evaluates to the same draws when no
  tilde statement runs in a thread. Rejected anyway, as planned, because threaded tilde
  statements were not tested; the error points to `@addlogprob!` outside the threaded loop.
- Models whose variables depend on parameter values (`if a > c; b ~ Normal(); end`), the
  case DynamicPPL warns about (`src/logdensityfunction.jl` L172-177): a variable absent at a
  later draw makes `get_vector_params` throw ("Some indices ... were not set"), one present
  at a later draw is a `KeyError` from the ranges, and a chain that stores `missing` for it
  at the first draw fails the variable check. At a proposal draw, `logdensity(ldf, x)`
  silently drops the variable's prior term. `CheckedLogDensity` makes each of these an
  `ArgumentError`, tested with posterior draws on one side of `c` and proposal draws on the
  other. Sizes (milestone 12): a vector whose length changes between posterior draws fails
  the count check above; a `DimensionMismatch` from a distribution, at a posterior draw (a
  chain value of another size than the model's distribution) or at a proposal draw (a size
  that depends on a parameter), becomes an `ArgumentError` too. Not detected: a model whose
  variables stay the same but whose supports change with a parameter.
- Empty chains (no iterations or no chains) are an `ArgumentError`; they were a
  `BoundsError` before milestone 12.
- Every DynamicPPL name used is exported by DynamicPPL 0.42.14. `using DynamicPPL` clashes
  with `Base.split` (`src/DynamicPPL.jl` L81), so the extension imports names explicitly.
  Distributions, a dependency of the package since milestone 5, is loaded with
  `using Distributions: Distributions`.
- Cost: FlexiChains stores values as `Matrix{<:Any}`, so with `InitFromParams(chain, …)` the
  rest of the model runs with dynamic dispatch. A model with 300 observations in a loop,
  4 × 2000 NUTS draws: the extraction loop took 1.2 s warm (NUTS itself 0.5 s); with a
  `NamedTuple` of the same values, 0.03 s. Converting each value to a type inferred from its
  distribution (`float(eltype(d))` promoted to at least `Float64`, or a `Vector` of it)
  brings the whole extraction to 0.11 s
  warm, 1.1 s on the first call. The same model with `y ~ MvNormal(...)` takes 0.12 s.
  Proposal draws through `CheckedLogDensity` cost about 1.2 times `logdensity(ldf, x)`.
- Ambiguities: methods for `(model, ::AbstractArray{<:Real})` exist only to resolve
  ambiguities with the core methods and throw an `ArgumentError`. Aqua checks ambiguities in
  a fresh process that does not load the extension, so `test/turing` runs
  `Test.detect_ambiguities(BayesFactors, ext)` (empty) and Aqua's piracy check on the
  extension with `bridgesampling` treated as its own.

`using Turing, BayesFactors` loads the extension: in an environment whose only dependencies
are Turing and BayesFactors it loads, and `using DynamicPPL` fails ("Package DynamicPPL not
found in current path") **[O]**. `test/turing/Project.toml` lists DynamicPPL and
FlexiChains because the tests name them; the loading test runs `using Turing, BayesFactors`
in a fresh process, so the test file's own imports do not load the extension for it.

The keyword `logdensities` is an `ArgumentError` on every model-and-chain method (milestone
12), the FlexiChains 0.7 one included: the core method's keywords come after
`logdensities = lp`, so a caller's value replaced the recomputed log densities after every
check. The chain's stored `logjoint` lacks the log-Jacobian; as `logdensities` it gave a
log evidence of 0.23 for `x ~ Exponential()` (exact 0) **[O]**.

Other chain types are an `ArgumentError` that names the type: an `MCMCChains.Chains`, which
Turing 0.49.1 still returns with `chain_type = MCMCChains.Chains` once MCMCChains 7.8.1 is
loaded, a `FlexiChain{Symbol}`, or anything else **[O]**.

Turing test models that put a Beta-distributed probability into `Binomial(n, p)` need
`Binomial(n, p; check_args = false)`. Without it NUTS threw a `DomainError` on each of five
seeds: a linked `p` saturates to 1.0 as a ForwardDiff `Dual` with a non-zero partial, for which
`p <= one(p)` is `false`, and the argument check throws. The density is unchanged
**[O: ForwardDiff 1.5.1, Distributions 0.25.136, Bijectors 0.16.6]**.

FlexiChains 0.6 and 0.7, kept in compat as `0.6, 0.7`:

- 0.6 is what every Turing 0.49 user has. There `VNChain === FlexiChain{AbstractPPL.VarName}`
  **[R: v0.6.46 src/FlexiChains.jl L87]**.
- In 0.7, `VNChain` is `FlexiChain{VarNames.VarName}`, and `InitFromParams(chain, …)` exists
  only for the old key type **[R: v0.7.5 ext L348-355, L384-385]**.
- The extension dispatches on `FlexiChain{<:DynamicPPL.VarName}`. A second method, defined
  only when `FlexiChains.VNChain` is not covered by the first (that is, under 0.7), accepts
  the 0.7 `VNChain` and calls `FlexiChains.downgrade` **[R: v0.7.5 ext L73-88]**.
- `test/flexichains07` has no Turing. It builds an old-key chain from exact posterior draws
  of the Gamma-Poisson model with `ParamsWithStats` and
  `AbstractMCMC.from_samples(FlexiChain{DynamicPPL.VarName}, …)`, upgrades it with
  `FlexiChains.upgrade`, checks that the key type changed, and gets bit-identical evidence
  from both, within `5·nse + 0.01` of the exact value, on Julia 1.10.14 and 1.13.5 with
  FlexiChains 0.7.5 and DynamicPPL 0.42.14 **[O]**. CI runs it on Julia `1`.

For the Turing docs page (milestone 7):

- The method is documented in a "Turing models" section of the `bridgesampling` docstring,
  so the docs build does not load Turing. A Turing page should use plain `julia` blocks, not
  `@example`, unless Turing is added to `docs/Project.toml`. Milestone 10 updated that
  section for milestone 12: `logdensities` is an error there and the tolerance is capped
  at `1e-4`.
- The README example in section 2 runs as written; both evidences are finite with no flags
  and NSE below 0.02. With one thread `MCMCThreads()` warns that chains run serially. On
  Julia 1.10.14 it gives log evidences −41.785 ± 0.0015 (null) and −42.341 ± 0.0025 (alt),
  so log BF₁₀ ≈ −0.56: these data slightly favour the null. A README that wants to show
  evidence for an effect needs a larger shift or more data **[O]**.
- Points for users: pass the model object that was sampled, with the same data; a chain of
  another type, discrete latent variables and `setthreadsafe` are errors; fixed variables
  have no prior term; `:=` quantities are ignored; relabelling does not matter, and a
  thinned chain is accepted as another set of draws; `logdensities` is an error;
  `Binomial(n, p; check_args = false)` for a Beta-distributed `p` under NUTS.
- Done in milestone 7: `docs/src/turing.md` shows the example with static output pasted
  from a run on Julia 1.10.14, and adds `savagedickey(Array(chain1[@varname(μ)]),
  Normal(0, 1), 0.0)`, log BF −0.537 ± 0.050 against −0.556 ± 0.003 from bridge sampling.
  The "README example" test in `test/turing/evidence.jl` runs the same code, Savage-Dickey
  included; the output is the same with 1 and 4 threads **[O]**.
- Milestone 12: the test also checks both evidences against quadrature over `log σ`, with
  `μ` integrated out analytically for the alternative: −41.785655 (null) and −42.344239
  (alt), log BF −0.558584; a two-dimensional grid over `(μ, log σ)` agrees to 2e-12. The
  estimates are within 0.5 and 1.4 NSE of these **[O]**.

### Spike (milestone 2)

Turing 0.49.1, NUTS, four chains of 2000 draws after warm-up; a throwaway bridge sampler
without NSE and with `s₁ = N₁/(N₁ + N₂)`. Each exact log evidence agrees with quadrature of
likelihood times prior to 2e-14. All criteria pass **[O]**:

| Criterion | Beta-binomial | Gamma-Poisson | Normal, unknown mean and variance |
|-----------|---------------|---------------|-----------------------------------|
| 1. max `\|logdensity(ldf, θ[i, j, :]) − lp[i, j]\|`, every draw, after filling (≤ 1e-8) | 8.0e-15 | 0 | 0 |
| 2. `\|log p̂(y) − exact\|` (≤ 0.05) | 0.0011 | 0.00042 | 0.0038 |
| 3. distinct rows = distinct chain draws; max relative error of the inverse link | 6757; 1.1e-16 | 7039; 0 | 7064; 0 |
| 4. variable absent from the chain throws | yes | | |
| 5. max `\|getlogjoint(vi) − stored\|`; draws that differ after changing one data point | 0; 100% | 0; 100% | 0; 100% |

Criterion 4 was run on the Beta-binomial with an added `z ~ Normal(0, 1)`. The fallbacks F1
(`to_vector_params(get_vector_values(vi), ldf)`) and F2 (`InitFromParams` on
`FlexiChains.parameters_at(chain; iter = i, chain = j)`) were not needed and not run. The
spike's models and closed forms are now the end-to-end tests in `test/turing/evidence.jl`.

Registry name: AutoMerge is now a package of its own. With AutoMerge 2.0.0,
`meets_name_match_check` and `meets_distance_check` pass for `BayesFactors` against General
(registry tree `ab0d30c9`) **[O]**.

### Extraction suite (milestone 4)

`test/turing/extraction.jl`. Chains of known draws are built as Turing builds them
(`ParamsWithStats` on `InitFromParams` of the values, then `AbstractMCMC.from_samples`), with
no sampler. Each working case is checked at every draw against a hand-computed transform
and a hand-written unconstrained log density, through the extracted `lp`,
`logdensity(ldf, θ)` and `CheckedLogDensity`. No case gave wrong numbers silently **[O]**.

| Case | Outcome |
|------|---------|
| `x[i] ~ Exponential` elementwise, stored by Turing as one key `x` | correct |
| the same model, chain keyed `x[1]`, `x[2]` | correct; needs FlexiChains' skeleton `structures` (a `MethodError` inside FlexiChains without it), and DynamicPPL warns that it guesses the size of `x` |
| `x ~ filldist(Exponential, 2)`, keyed `x`, and keyed `x[1]`, `x[2]` | correct |
| `w ~ Dirichlet(3)`: stick-breaking, `θₖ = logit(zₖ) + log(K − k)`, 2 coordinates | correct |
| prefixed submodels `a ~ to_submodel(inner())`, keys `a.s`, `b.s` | correct |
| `d := 2μ`: stored in the chain, not a parameter | correct |
| `model \| (; y)` conditioned; `fix(model, (; σ))`, no prior term for σ | correct |
| `y = [1.0, missing]`: `y[2]` is a parameter, stored as `y[2]` | correct |
| chain storing `missing` for a parameter | `ArgumentError` naming the variable and draw (was a `MethodError` in Bijectors) |
| thinned, chains swapped, iterations and chains relabelled | correct; evidence bit-identical to the unrelabelled chain |
| `k ~ Poisson`, `j ~ filldist(Bernoulli)` | `ArgumentError` naming k and j |
| `setthreadsafe(model, true)` | `ArgumentError`; `setthreadsafe(model, false)` works |
| variables that depend on a parameter, at posterior or proposal draws | `ArgumentError` |
| milestone 12: `Normal(0f0, 1f0)` and `filldist` of it, `Float64` draws | correct; draws not rounded |
| milestone 12: `@addlogprob!` with and without its normalising constant | correct; without it, `lp` and the log evidence are higher by `log(2π)/2`, no error |
| milestone 12: chain `x` with two values, model uses `x[1]`; three values for two | `ArgumentError` |
| milestone 12: vector length changes between posterior draws, or at proposal draws | `ArgumentError` |
| milestone 12: `MvNormal` of size 2 against a chain value of size 3, and the reverse | `ArgumentError` |

Each guard has a firing and a quiet test in the same file: missing variable, extra chain
variable, value counts, stored `logjoint` (including non-finite and `missing` entries and
the cap at a log joint near −1e9), spot check, empty chain, `logdensities`, unsupported
chain types. End to end
(`test/turing/evidence.jl`): NUTS, 4 × 2000 draws, on the three spike models and a
normal-inverse-gamma regression with three coefficients and 30 observations, each within
`5·nse + 0.01` of the exact value with `nse ≤ 0.02` and no flags; and the README example
**[O]**.

## 5. Savage-Dickey

`BF₁₀ = p(θ₀ | M₁) / p(θ₀ | y, M₁)`, returned as a `SavageDickeyEstimate`: `logbf`, `nse`,
`failure`, `models = ("alternative", "null")`, `label`, `θ0`, `support`, `transform`,
`logprior`, `logposterior`, `posterior` and `prior` (named tuples with `logdensity`, `nse`,
`bandwidth`, `sensitivity`, `kish`, `ndraws`, `nchains`; `prior` is `nothing` for an exact
prior) and `flags`.

- Domain: a continuous prior and a null value strictly inside the support, where the prior
  density is finite and positive. A null on a boundary is an error that points to bridge
  sampling two models; a null outside the support, a discrete prior, and a prior density of
  0 or `Inf` at `θ₀` are errors.
- Support: `extrema(prior)` is a sound default **[O: Distributions 0.25.136]**. It gives
  closed endpoints, `(−Inf, Inf)`, `(0, Inf)`, `(0, 1)`, `(a, b)`, and for one-sided
  truncation `(0.5, Inf)` or `(−Inf, 1)`, for `Pareto` `(xₘ, Inf)`, for a mixture the hull of
  the components. `insupport(d, minimum(d))` is `true` for every one of them, so the check is
  `lo < θ₀ < hi`, not `insupport`. Interior zero density (a mixture of `Uniform(0, 1)` and
  `Uniform(2, 3)` at 1.5) and infinite density (a mixture with `Beta(0.5, 0.5)` at 0) occur
  and are caught by `logpdf`. Draws on the boundary, as from a censored prior, are an error.
  The bounds are converted to `Float64` first; a finite bound outside its range is an error.
- Prior: a `UnivariateDistribution`, so the prior density is exact. Draws are accepted for
  derived quantities, as a vector or a `(draws, chains)` matrix, and then `support` is
  required. Both log densities are estimated, each with its own bandwidth, and their NSEs
  combine in quadrature, since the two sets of draws are independent.
- Posterior density at one point: Gaussian kernel on the unconstrained scale (`log(θ − lo)`,
  `log(hi − θ)` or logit for bounded support), times the Jacobian at `θ₀`. Bandwidth
  `h = 0.9·min(sd, IQR/1.34)·n^(−1/5)`, `n` the number of draws; zero (constant draws, or
  more than half equal) is an error. A positive number overrides it, converted to `Float64`
  before it is checked; constant draws are an error whatever the bandwidth. The kernel sum
  uses `logsumexp`. `draws` may be a `(draws, chains)` matrix, and each chain needs 10 draws.
- NSE: `mcse(k)/mean(k)` with `kᵢ` the kernel values, on the `(draws, chains)` layout. The
  constants cancel because `mcse` is scale-equivariant: `1/h`, `1/√(2π)`, the factor
  `exp(−max)` applied to avoid underflow, and the Jacobian, which is evaluated at `θ₀` only.
  It covers Monte Carlo error only. With iid draws it is close to `1/√kish`. It is calibrated
  while the Kish number is above about 40 (variance ratio 0.89 to 1.17, mean error within
  2.2 SE, 400 replications per case), but when a handful of draws dominate it understates
  the error: at a Kish number near 12 the mean error is −3.5 SE, near 1 to 5 the variance
  ratio is 2 to 17 for iid draws and up to 10 for AR(1) draws **[O]**.
- Smoothing bias is reported separately: `sensitivity = log f̂(h/2) − log f̂(2h)` and `kish`,
  the Kish effective number of draws under the kernel. The bias grows as `h²` for small `h`,
  so `sensitivity ≈ (1/4 − 4)·bias(h)` and the bias of `log f̂` at `h` is about
  `−sensitivity/3.75`. Against the exact density of a
  normal posterior, the estimate is 0.64 to 0.93 of the bias for `h` from 0.2 to 0.4 posterior
  standard deviations; at `h = 0.8` it is only 0.3 two standard deviations out **[O]**. One
  realisation of `sensitivity` is noisy, with standard deviation about 1.3 to 1.6 NSE.
- Failure: no draw within 4 bandwidths of `θ₀` on the unconstrained scale. The kernel sum is
  then the kernel's own tail, so `logbf` and `nse` are `NaN` with the distance in `failure`.
  Also a failure: an NSE that is not finite, as when all draws but the middle one of an
  odd-length chain are equal (MCMCDiagnosticTools drops that draw) **[O]**.
- The estimates at `h/2` and `2h` compute the log kernel sum only, without the MCSE.
- Validity, in the docstring: the same likelihood under the restriction; the nuisance prior
  under M₁ given `θ₀` equal to the prior under M₀; densities finite and positive at `θ₀`,
  and continuous there, since the kernel estimate tends to the mean of the one-sided limits.
  Continuity is not checked.

Flags, each with a warning when `warn = true` **[O]**, from 200 replications per case:

| Flag | Fires when | Default |
|------|------------|---------|
| `:nse` | NSE above `nse_limit` | 0.1, as for bridge sampling |
| `:kish`, `:prior_kish` | Kish number below `kish_limit`, where the NSE stops being calibrated | 30 |
| `:smoothing`, `:prior_smoothing` | `\|sensitivity\|` above `smoothing_limit` × that density's NSE and above 0.05: a bias of more than about twice the NSE | 8 |
| `:failed` | no draw within 4 bandwidths | |

- Healthy cases (normal at 0 to 2.5 SD from the mean with 4 × 250 and 4 × 1000 iid or AR(1)
  draws; Beta on the logit scale; Gamma on the log scale, also near 0): the 99th percentile
  of `|sensitivity|/NSE` is at most 5.2 and `:smoothing` never fired in 2400 runs. A bandwidth
  of one posterior SD, and two modes of SD 0.3 at ±2 (null at a peak or between them), give
  medians of 22 to 111 and fire in every run.
- Prior draws and the rule-of-thumb bandwidth: the rule scales with each sample's own spread,
  so a prior much wider than the posterior is no problem. Shape is: at the centre of a
  Cauchy(0, 0.7) prior with 20000 draws the IQR-based bandwidth (0.13) is about twice too
  wide for the peak, and the bias of the log prior density is −0.031 against an NSE of 0.014
  (the NSE itself is calibrated), while `:prior_smoothing` fires on only 19% of the sets of
  draws (30% with 100000 draws). Half the bandwidth gives bias −0.008 and NSE 0.021. The
  default is kept, since a lower threshold would fire on healthy targets; the docstring
  recommends the exact prior or half the bandwidth for heavy-tailed priors, and a test
  documents the bias.

## 6. Default tests

Default scales follow R's BayesFactor: √2/2 for the t-tests, 1/2 for the proportion test,
1/3 for the correlation test. R's named scales, observed by running each test with the name
and with the number **[O]**: `"medium"`, `"wide"`, `"ultrawide"` are √2/2, 1, √2 for the
t-tests; 1/2, √2/2, 1 for the proportion test; 1/3, √3/3, 1 for the correlation test.

| Test | Prior | Bayes factor |
|------|-------|--------------|
| t | δ ~ Cauchy(0, r), as δ \| g ~ N(0, r²g), g ~ InvGamma(½, ½) | Rouder et al. (2009) eq. 1, inverted and with scale r: `∫₀^∞ (1 + N g r²)^(−½) [1 + t²/((1 + N g r²)ν)]^(−(ν+1)/2) (2π)^(−½) g^(−3/2) e^(−1/(2g)) dg ÷ (1 + t²/ν)^(−(ν+1)/2)` |
| proportion | logit(p) ~ Logistic(logit p₀, r) | `∫ Binomial(y; n, logistic(λ)) Logistic(λ; logit p₀, r) dλ ÷ Binomial(y; n, p₀)` |
| correlation | ρ ~ stretched Beta(1/κ, 1/κ) on (−1, 1), κ = r | Ly et al. (2016) eq. 25: `2^(1−2/κ) √π / B(1/κ, 1/κ) · Γ((n + 2/κ − 1)/2) / Γ((n + 2/κ)/2) · ₂F₁((n−1)/2, (n−1)/2; (n + 2/κ)/2; r²)` |

`N = n`, `ν = n − 1` one-sample or paired; `N = n₁n₂/(n₁ + n₂)`, `ν = n₁ + n₂ − 2` two-sample.

Each formula checked **[O]**:

- t: with `r` inside `1 + N g r²` and these `N` and `ν`, the formula matches R's `ttestBF`
  (one-sample with `μ0` of 0, 0.5 and −1, paired, two-sample with unequal groups) and
  `ttest.tstat` on every fixture where R is right (section 7), and an independent `BigFloat`
  quadrature of the same integral over `g`.
- Proportion: the logistic prior on the log-odds centred at `logit(p₀)` with scale `r`
  matches `proportionBF` on all 240 fixtures, `p₀` from 0.01 to 0.9, `y = 0` and `y = n`,
  `n` up to 1e5. At `p₀ = ½`, `r = 1` it gives the closed form `2ⁿ B(y + 1, n − y + 1)`.
- Correlation: eq. 25 with `κ = rscale` matches `correlationBF` on all 293 fixtures where R
  returns a value; `κ = 1/rscale` does not (0.092 against −0.671 on the first probe). R
  evaluates the same series, `genhypergeo_series_pos(U = c((n − 1)/2, (n − 1)/2), L = (n +
  2/kappa)/2, z = r^2, ..., maxiter = 2000)` **[R: BayesFactor 0.9.12-4.8, `.bf10Exact`,
  read with `deparse`]**. Eq. 25 also agrees to 3e-15 with first principles: the prior
  integrated against the ρ-dependence of the exact density of `r`,
  `(1 − ρ²)^((n−1)/2) ∫₀^∞ (cosh w − ρr)^(−(n−1)) dw`.

Numerics, as implemented:

- Each log Bayes factor is `log ∫ exp(f)` over the real line, by `quadgk` with `rtol =
  1e-12`, with `f` centred on its highest mode before exponentiating. Breakpoints go at every
  mode and, on each side of each mode, where `f` has fallen by 0.25, 1, 2, 4, …, 256 and
  750 (a doubling step, then bisection); past the 750 drop the integrand underflows, so the
  integral ends at the outermost such points. A narrow peak on a long plateau is then seen
  however narrow it is. Milestone 11 added these: with breakpoints only at the modes and a
  width from the curvature, `t = 1e6` with n = 2 was off by 0.42, and 2 of 100 at
  `p₀ = 1e-15` by 1.07, each with an estimated error of 1e-12 **[O]**. The integral is
  computed twice, all breakpoints with the 7-point Gauss-Kronrod rule and every other one
  with the 9-point rule, one `quadgk` call per segment so that one method is compiled
  whatever the number of breakpoints. An integral that is not finite and positive, or an
  error estimate above 1e-8 relative, throws an `ErrorException`: there is no failure
  field. The module runs each test once while it is precompiled: in a new session the first
  call takes 1.0 s, whichever test it is, and the other tests then 0.01 s or less, the same
  before and after milestone 11 **[O: Julia 1.10.14]**.
- `abserr` is the larger of the first pass's error estimate and the difference of the two
  passes, relative to the integral (the error of the log), plus `4 eps` times the sum of the
  absolute values of the terms of the log integrand, taken at the largest over the points
  that carry the mass (breakpoints up to the drop of 64), and of the constants. The
  correlation from data adds `n · 8 eps/√(1 − r²)` for the rounding of `1 − r²`.
  `E/I` alone was below the actual error by up to 9 times (t), 33 times (proportion) and 2
  times (correlation), where rounding in large terms dominates: `y log p₀` at n = 1e5, log
  Bayes factors of 1e5. The scans in `test/defaulttests.jl` assert actual error ≤ `abserr`
  against brute-force references (section 7).
- Input types: every number is converted to `Float64` first and then validated, so a
  `BigFloat` or `Rational` gives the answer for the stored double, and a value outside the
  `Float64` range is an error rather than `Inf` or 0. The one exception is the summary `r`
  of the correlation test, whose `1 − r²` is computed at the input's own precision.
- t-test: over `u = log g`, Jacobian included, with `x = t²/ν` and `s = u + log(N r²)`:
  `h(u) = −log1pexp(s)/2 + (ν + 1)/2 · log1pexp(q) − log(2π)/2 − u/2 − e^(−u)/2`, the
  denominator folded in through `q = log x − log1pexp(−s) − log1pexp(log x − log1pexp(s))`,
  with `log x` from `log |t|`, so that `h` is finite for every finite `t` (`t = 1e300`
  included). `N` and `ν` are `Float64`, so `n₁n₂` cannot overflow. The integrand is bimodal
  for small `ν` with large `t` or a small scale **[O]**: a prior mode near `g = 1` and a
  likelihood mode at large `g` (for example `t ≥ 5` with `n ≤ 10` at `r = 0.05`, `t = 300`
  with `n = 10` at `r = √2/2`). Every stationary point lies in `(−log 2, log(1 + (ν +
  1)x/(N r²)))`: below it `h′ > −1 + e^(−u)/2 > 0`, above it `h′ < −1/2 + e^(−u)(1 + (ν +
  1)x/(N r²))/2 < 0`. The code scans that interval in steps of at most 0.05 (at most 4000
  points), bisects each sign change of `h′` from + to −, and makes every local maximum a
  breakpoint. `h′` is written as `(ν − 1)/2 · σ(s) − (ν + 1)/2 · σ(s)σ(−w) + σ(−s)(e^(−u) +
  N r² − 1)/2`, `w = log x − log1pexp(s)`: the plain form cancels on the plateau that `h`
  has for n = 2 and large `t`, and lost its sign there.
- t-test from data: the statistic is computed from exact differences (`x − μ0`, the paired
  differences, or each value minus the first, by TwoSum), scaled by a power of two and
  centred, with the sums of squares in log space. So `ttestbf(c .* x)` and `ttestbf(x .+ b)`
  with `μ0` moved accordingly give the result for `x`, to rounding, whenever the scaled or
  shifted data are exact, the data may range from 1e-300 to 1e300, and data that are
  constant compare with `==` (so `[0.0, -0.0, 0.0]` is constant).
- Proportion: over `z = (λ − μ)/r`, `μ = log p₀ − log1p(−p₀)`: `y(−log1pexp(−λ) − log p₀) +
  (n − y)(−log1pexp(λ) − log1p(−p₀)) − |z| − 2 log1pexp(−|z|)`, with `λ = μ + rz`; a zero
  count contributes 0, never `0 · (−Inf)`. The logistic density in this form has no
  `1 − tanh²` cancellation, and `z` keeps a scale of order 1 when `r` is tiny (1e-300
  included). Subnormal `p₀` is accepted. The log integrand is concave, so its one mode is
  found by bisection.
- Correlation: HypergeometricFunctions 0.3.31 was checked against `BigFloat` over n from 3
  to 1e6, r from 0 to 1 − 1e-12, κ from 0.05 to 30 **[O]**. `_₂F₁(a, a, c, r²)` with the
  default method returns `NaN` for every n ≥ 500 with r ≥ 0.9 (past its radius it applies
  Euler's transformation and then a `1 − z` transformation whose `gamma(c)` overflows for
  c > 171), `Inf` at n = 100, r = 1 − 1e-8, and is off by up to 1.6e-9 relative at κ = 0.1,
  n = 20 to 50, r = 0.9. `method = :positive`, the plain Maclaurin series, needs about
  `1/(1 − r²)` terms and did not finish within 5 minutes at r = 1 − 1e-8 when `c` is close
  to `2a` (n near 2/κ + 2). So the code uses Euler's integral with `quadgk`, on the form that
  stays bounded as `r² → 1`: `₂F₁(a, a; c; z)` itself when `c > 2a` (n < 2/κ + 2), otherwise
  `(1 − z)^(c − 2a) ₂F₁(c − a, c − a; c; z)`; either way `₂F₁(β, β; c; z)` with
  `β = min(a, c − a)`, and with `t = logistic(w)` the log integrand
  `−(c − β) log1pexp(w) − β log(1 − z + e^(−w))` is concave. `c − 2a` is `fma(−κ, a − ½,
  1)/κ`, set to 0 when within `4 eps` of it, so that the boundary n = 2/κ + 2 is recognised
  for the default κ = 1/3, whose double is not exactly 1/3. The constant is
  `log B(c − ½, ½) − log B(1/κ, ½)`, by the duplication formula `B(α, α) = 2^(1−2α) B(α, ½)`,
  checked against `BigFloat` to 1e-137 **[O]**; `logbeta` is within 1.1e-13 of `BigFloat`,
  where a difference of two `loggamma` values loses 4.5e-7 at c = 1e6. At `r = 0` the result
  is the constant, with no integral.
- `1 − r²` is `log1p(−r²)` for `|r| < ½` and `log1p(−|r|) + log1p(|r|)` above. From data,
  it is the squared residual of the unit centred `y` on the unit centred `x` (each scaled by
  a power of two and centred twice), which keeps its relative accuracy as `|r| → 1`; below a
  residual of 1e-3 it is computed exactly from the data as integers (`BigInt`), so exactly
  collinear data give `|r| = 1` and nearly collinear data the right finite value. A summary
  `r` within rounding of ±1 is used as given: `r = 1 − 1e-17` in `BigFloat` gives its own
  answer, a `Float64` cannot.
- The Bayes factor overflows `Float64` but its log stays accurate: `t = 50` with n = 5000
  (log BF 1013), 9000 successes in 10000 (3674), r = 0.99 with n = 2000 (3898), r = 0.999999
  with n = 1e6. `t = 40` with n = 5000 gives log BF 689.6, just inside the range. BF₁₀
  cannot underflow in these tests: at the null value it is of order `1/√n`.

Accuracy against independent `BigFloat` evaluations (t: eq. 1 integrated over `g` at 128
bits; proportion: the integral over `λ` at 128 bits; correlation: the series of eq. 25
summed directly) **[O]**: 384 t cases (t 0 to 300, n 2 to 1e5, one- and two-sample, r 0.2 to
√2), 144 proportion cases (n 1 to 1e5, `y = 0` and `y = n`, p₀ 0.1 to 0.97, r 0.1 to 3) and
280 correlation cases (|r| 0 to 0.999, n 3 to 2000, κ 0.1 to 3). Largest errors 7.3e-12,
5.8e-11 and 9.1e-13, at log Bayes factors of about 1e5, 2.3e5 and 6e3, where one Float64
spacing is 1.5e-11, 2.9e-11 and 9.1e-13; below 1e-13 at moderate magnitudes.
After milestone 11, a sweep run once against brute-force and `BigFloat` references: 162 t
cases (n 2 to 300, t to 1e100, r 0.05 to 3), 196 proportion cases (n to 1000, p₀ 1e-300 to
1 − 1e-12, r 1e-3 to 10) and 150 correlation cases (n 3 to 1000, r 0 to 1 − 1e-9, κ 1e-8
to 5). None throws, and the actual error is at most 0.08, 0.12 and 0.71 of `abserr` **[O]**.

Input policy, each case tested; an error is an `ArgumentError` that says why unless stated:

| Input | Result |
|-------|--------|
| t-test, one-sample or paired, n < 2 | error |
| t-test, two-sample, an empty group or fewer than 3 in all | error. One observation in a group is accepted (ν ≥ 1); R refuses it |
| proportion, n < 1 | error. R returns 1.75e-9 for n = 0 instead of 0 |
| correlation, n < 3 | error, as in R |
| constant data: `x` one-sample, both groups two-sample, differences paired, `x` or `y` correlation | error. Tested with `==` on the values (the differences exactly, by TwoSum), not a zero standard deviation: `fill(0.1, 3)` has a mean that is not 0.1 and would give t ≈ 1e16. Data not constant whose computed deviations all round to 0 are a separate error |
| data, or `t`, `r`, `p₀`, `rscale`, that do not fit in `Float64` | error; other real types are converted to `Float64` first and then checked |
| two-sample sizes with `n₁n₂` past `typemax(Int)` | ordinary results: `N` and `ν` are formed in `Float64`. A count that does not fit in `Int` is an error |
| `NaN`, `±Inf` or `missing` in the data | error naming the problem |
| `x` and `y` of different lengths (paired, correlation) | `DimensionMismatch` |
| t = ±Inf | `logbf = Inf`, the limit as \|t\| → ∞, `abserr = 0`; R errors ("data are essentially constant") |
| t `NaN`, μ0 not finite | error |
| \|r\| = 1 | the limit as \|r\| → 1: finite for n < 2/κ + 2 (`₂F₁(a, a; c; 1) = Γ(c)Γ(c − 2a)/Γ(c − a)²`), `Inf` from there on, the boundary taken within `4 eps` of `c − 2a = 0` (so n = 8 at κ = 1/3 gives `Inf`); R returns `NA`. Exactly collinear data give the same |
| r = 0 | the constant alone, no integral |
| \|r\| > 1, r `NaN` | error |
| y = 0, y = n | ordinary finite results |
| p₀ ≤ 0, p₀ ≥ 1, `NaN` | error: `logit(p₀)`, the prior's centre, is infinite. R errors too |
| `rscale` ≤ 0, `Inf`, `NaN` | error. R warns and fails in `integrate` |
| non-integer counts (`n1`, `n2`, `y`, `n`) | error |

This settles the open question on `|r| = 1`.

R calls for the fixtures (BayesFactor 0.9.12-4.8 on CRAN), as run **[O]**:

- `ttestBF(x = x, mu = mu, rscale = r)`, `ttestBF(x = x, y = y, paired = TRUE, rscale = r)`,
  `ttestBF(x = x, y = y, rscale = r)`, `proportionBF(y, N, p, rscale = r)` and
  `correlationBF(y, x, rscale = r)`: values through `extractBF(bf, logbf = TRUE)`, which
  returns a data frame with columns `bf` (natural log), `error`, `time` and `code`, and no
  method. The fixture's `method` for these is the model type, `bf@numerator[[1]]@type`
  (`"JZS"`, `"logistic"`, `"Jeffreys-beta*"`).
- `ttest.tstat(t, n1, n2, rscale = r, simple = FALSE)` for a grid. It returns a list with
  `bf` (natural log), `properror` and `method` (`"quadrature"`), read directly.
- R's correlation series stops at 2000 terms and returns `NA` with the warning "Series not
  converged" much more widely than assumed before: at r = 0.99 from n = 20, at r = 0.95
  from n = 500, at |r| ≥ 0.9 at n = 2000, and at n ≥ 3 with collinear data. The generator
  records those as failures, with R's message; the reference is a direct `BigFloat`
  summation of the series.
- R's `error` is not a usable accuracy measure: 7e-18 where its value is off by 0.043, and
  18088 for a proportion that is right to 1e-8 (`y = 1`, `n = 1`, `p₀ = 0.01`, `r = 0.2`).

## 7. Testing

Analytic evidence:

- A multivariate t₅ and a skew target with known normalising constants, in 1, 5 and 20
  dimensions, sampled iid, with a fitted proposal and with a fixed, deliberately mismatched
  normal proposal (mean moved by half a standard deviation, covariance scaled by 0.8² for t₅
  and 1.3² for skew). The skew target is a sinh-arcsinh transform of a standard normal
  followed by a linear map, normalised by the change of variables. Each reference is checked
  once by another route in `test/bridge.jl`: the t₅ density against Distributions'
  `MvTDist`, both targets in one dimension by trapezoidal quadrature after `x = sinh(t)`
  (to 1e-12), Beta-binomial, Gamma-Poisson and normal-normal by the same quadrature, and the
  regression by `log q(θ) − log p(θ | y)` with the posterior density from Distributions.
- Conjugate models: normal-normal, Beta-binomial, Gamma-Poisson, normal-inverse-gamma
  regression; in the core with hand-written transforms (milestone 3, `test/testmodels.jl`),
  and in the extension as Turing models sampled with NUTS, with the normal model of unknown
  mean and variance in place of normal-normal (milestone 4, `test/turing/evidence.jl`)
  **[O]**.
- Invariance: adding ±1000 to the log density shifts the log evidence by that amount to
  rounding (difference 0.0 in the test case; asserted to 1e-10) and leaves the diagnostics
  unchanged to about 1e-14 relative, ESS and R-hat identical **[O]**. Unequal `N₁` and `N₂`
  (`N₂` = 200 and 20000 for `N₁` = 2000), and ESS weights far from ½ (`s₁ < 0.05` from AR(1)
  draws with ϕ = 0.98, `s₁ > 0.95` with 100 proposal draws).
- Failure targets, each chosen to trigger one diagnostic: no overlap; a two-mode mixture with
  one chain per mode, asymmetric (detected) and symmetric (documented as undetected); a
  forced bisection fallback; a constant parameter. `test/diagnostics.jl` has a firing and a
  quiet case for every diagnostic in section 3.

Tolerances:

- Every stochastic test uses `StableRNG`. No hard-coded stochastic values.
- Accuracy: `|estimate − exact| ≤ 5·nse + 0.01`, and `nse` below a cap set per case.
- NSE calibration, over 200 replications on cheap targets with iid and AR(1) (ρ = 0.9)
  draws: the variance of the estimates divided by the mean squared NSE lies in 0.6 to 1.6,
  and the mean error is within 3 standard errors of zero. Implemented on the two-parameter
  skew target, iid 4 × 500 draws and AR(1) 4 × 1000 draws (AR(1) on the normal scale, then
  the transform, so the chain is stationary with the target as its margin), each with the
  proposal fitted to the first halves and fitted to an independent second set of draws
  **[O]**:

  | Draws | Fitting draws | Variance ratio | Mean error / SE | RMS NSE |
  |-------|---------------|----------------|-----------------|---------|
  | iid | first halves | 0.91 | 1.02 | 0.024 |
  | iid | independent | 0.93 | −1.82 | 0.017 |
  | AR(1) | first halves | 0.82 | −2.23 | 0.025 |
  | AR(1) | independent | 0.85 | −1.39 | 0.017 |

  The same on 1000 other seeds, first halves: iid 0.89 and 0.74, AR(1) 1.06 and −0.29, so
  the −2.23 is chance, not bias.
- Bayes factor NSE: 200 replications of two independent bridge estimates (the two-parameter
  skew target above and a two-parameter t₅, iid 4 × 500 draws each): variance ratio 1.02,
  mean error −0.54 SE, RMS NSE 0.025 **[O]**.
- Savage-Dickey: Monte Carlo error and smoothing bias are tested separately. The NSE is
  calibrated against the expected kernel estimate at each replication's own bandwidth (for a
  normal posterior the `N(m, s² + h²)` density, for the Beta case quadrature on the logit
  scale), which removes the bias, over 200 replications **[O]**:

  | Posterior, draws | Variance ratio | Mean error / SE | RMS NSE |
  |------------------|----------------|-----------------|---------|
  | normal, iid 4 × 500 | 0.91 | 2.79 | 0.040 |
  | normal, AR(1) ϕ = 0.9, 4 × 1000 | 1.15 | −0.19 | 0.058 |
  | Beta(9, 16), logit scale, iid 4 × 500 | 0.88 | −0.58 | 0.042 |

  On 1000 other seeds the first row gives 1.03 and −0.85, so the 2.79 is chance. The bias
  tests use 500000 draws and fixed bandwidths against the exact smoothed density, a tail null
  and a small sample (mean `|sensitivity|` 0.056 at the centre with 4 × 1000 draws, 0.24 at
  2.5 SD, 0.18 with 4 × 50 draws), and the Cauchy prior above. Exact posterior densities:
  normal mean (unbounded), Beta-binomial (logit), Gamma-Poisson (log, and negated for an
  upper bound).
- Three routes to one Bayes factor: normal data with unknown mean and variance, M₁ with
  `μ | σ² ~ N(0, σ²)` and `σ² ~ InvGamma(2, 2)`, M₀ with `μ = 0` and `σ² ~ InvGamma(2.5, 2)`,
  the conditional prior, so that Savage-Dickey is exact. Closed form 0.3829; `bayesfactor` of
  two bridge estimates 0.3712 ± 0.0049; Savage-Dickey on the μ draws with the marginal t
  prior 0.309 ± 0.076 **[O]**.
- Fixtures: `|log BF − R| ≤ 1e-6`. A fixture that fails is compared with a `BigFloat`
  reference; if Julia matches that and R does not, the fixture is flagged in the file with
  the reason and excluded. R's `error` and `method` are stored as metadata only.
- References that do not involve R: three `BigFloat` cases per test to 1e-10, and the closed
  form for the proportion test at `p₀ = ½`, `r = 1`, where the marginal likelihood is
  `1/(n + 1)`.

Fixtures live in `test/fixtures/bayesfactor_r.toml`, read with the `TOML` standard library.
A header records the R version, the BayesFactor version and the date. `test/fixtures/generate.R`
is run by hand.

As built (milestone 6) **[O]**:

- The file has R 4.5.3, BayesFactor 0.9.12-4.8, and three tables, `ttest`, `proportion` and
  `correlation`. Each fixture has an `id`, the R function in `source`, its inputs (and the
  data when the call took data), and `status`. `"ok"` carries R's `logbf`, `error` and
  `method`; `"failure"` carries `r_said`, R's error or `NA` with its warnings, and no value.
  A flagged fixture adds `flagged = true`, `flag_reason` and `reference_logbf`, the
  `BigFloat` value. The generator uses no random numbers (data come from fixed formulas),
  so a rerun gives the same file apart from the date. Flags are listed in the generator, keyed
  by `id`. The tests check that every `ok` value is finite and every failure has a message.
- 1243 fixtures: 675 t (560 `ttest.tstat`, 63 one-sample, 23 paired and 29 two-sample
  `ttestBF`), 242 proportion, 326 correlation (data recorded for n ≤ 50, and for the
  textbook cases). 1180 have a value from R; 1060 are compared with R, 120 are flagged, and
  63 are failures: 32 two-sample `ttest.tstat` calls with a group of one ("not enough
  observations") and 31 correlations where the series did not converge.
- Textbook cases (milestone 8): 19 of the fixtures, each with `dataset` and the R `call`,
  appended after the correlation table so that the earlier fixtures are unchanged. From R's
  datasets package: `sleep` paired (the example in `?ttestBF`), two-sample and one-sample on
  the differences; `ToothGrowth` `len` by `supp`; `chickwts` horsebean against linseed (the
  vignette's two-sample example); each at `"medium"`, `"wide"` and `"ultrawide"`. `iris`
  Sepal.Length with Sepal.Width (`?correlationBF`) and `mtcars` mpg with wt at the default
  scale. Proportions at the default scale: 15 of 25 at p₀ = ½ (`?proportionBF`) and the
  vignette's 682 of 925 at p₀ = ¾. Julia is within 1.8e-10 of R on all 19.
- Largest `|Julia − R|` over the compared fixtures: t 8.1e-7 (`t = 8`, n = 2, r = √2), so
  1e-6 holds with little room; proportion 8.1e-9; correlation 1.8e-11.
- The 120 flagged fixtures are all `ttest.tstat`: R is off by 3.6e-6 to 0.043, Julia is within
  4.5e-13 of a 128-bit quadrature over `g`. 94 are at `t = ±40` and `t = 20`, at every scale
  (0.05 to √2) and most sample sizes; 4 at `t = 300`; the other 22 at n = 1e5 with `t` from
  0.5 to 8. Three are recomputed in `BigFloat` in the tests; all are compared with the stored
  reference to 1e-10. The 63 failures are compared with `BigFloat` instead: within 4.4e-16
  (t) and 9.1e-13 (correlation).
- `BigFloat` cases in the tests: 5 t, 5 proportion, 4 correlation to 1e-10, each also within
  its `abserr`; the proportion closed form above for several (y, n); the |r| = 1 closed form
  for the correlation; eq. 25 against the density of `r` to 1e-9. The wider sweeps of
  section 6 (808 cases) were run once and are not in the suite.
- Milestone 11 asserts the fixture counts and unique ids, replaces the positivity checks of
  the overflow cases with references, and adds scans against brute-force references (fixed
  grids of 16-point Gauss-Legendre cells, summed in log space): t for n = 2, 3, 5 and 30 with
  t from 1 to 1e8, proportion with p₀ from 0.1 to 1e-17, the correlation at c = 2a; each
  within 1e-10 and within its `abserr`. Also closed forms at extreme statistics (n = 2 up to
  t = `floatmax`, the uniform prior with p₀ down to the smallest subnormal, the small-scale
  expansion `π²r²/6 · ((y − np₀)² − np₀(1 − p₀))` of the proportion test, Gauss's formula
  near |r| = 1), sizes past the `Int` range of n₁n₂, scaled and shifted data, data within
  rounding of a line against `BigInt` arithmetic, a narrow correlation prior and inputs of
  other real types. Every new group fails on the code before the milestone except the
  correlation plateau scan and the large-sample references. The default tests grow from 236
  to 660 and from 27 s to 31 s; `Pkg.test()` from 976 to 1400 tests.
- Bridge sampling end-to-end: the two t-test models are sampled from their exact posteriors
  and `bayesfactor` of the two bridge estimates matches `ttestbf` within `5·nse + 0.01`
  (prototype: difference 0.0025, NSE 0.003). Both models put the improper prior `1/σ²` on
  the variance; its constant is the same in both and cancels in the ratio, so each evidence
  is computed as if the prior were that density.
- The milestone adds 212 tests and 17 to 19 s to `Pkg.test()` on Julia 1.10 (74 s before,
  91 s and 93 s in two runs after); 92 s on Julia 1.13.

Cross-check against R's bridgesampling (milestone 9) **[O]**. `test/fixtures/generate_bridge.R`,
run by hand, writes `test/fixtures/bridgesampling_r.toml` (736 KB) with R 4.5.3 and
bridgesampling 1.2.1. For five models it makes 4 × 1000 posterior draws in R, rounds them to
7 significant digits, and runs `bridge_sampler` (matrix interface, `method = "normal"`) 30
times on them; the repetitions differ only in R's proposal draws. `test/rbridge.jl` moves the
draws to the unconstrained scale (log for a lower bound of 0, logit for (0, 1)), checks that
each Julia model minus its log-Jacobian is R's log posterior at five draws (to 3e-14), and
asserts `|estimate − mean of R| ≤ 5·nse + 0.001`, an NSE cap per model (0.003 to 0.02), a cap
on the SD of R's repetitions (0.002 to 0.012), and no flags. Where a reference exists, both
estimates are compared with it on the scale of the Julia NSE.

| Model | d | Draws | Reference | R mean (SD of 30) | R `mcse_logml` | Julia (NSE) | (Julia − R)/NSE |
|-------|---|-------|-----------|-------------------|----------------|-------------|-----------------|
| regression, known variance | 3 | exact | −56.51328, closed form | −56.51281 (0.0009) | 0.0013 | −56.51254 (0.0013) | 0.20 |
| gamma-Poisson | 1 | exact | −27.32980, closed form | −27.32824 (0.0008) | 0.0013 | −27.32939 (0.0010) | −1.13 |
| zero-inflated Poisson | 2 | exact | −72.56961, finite sum | −72.56998 (0.0012) | 0.0019 | −72.56999 (0.0023) | −0.01 |
| logistic regression | 4 | random-walk Metropolis | none | −49.18682 (0.0039) | 0.0043 | −49.19100 (0.0048) | −0.87 |
| hierarchical normal | 7 | Gibbs | −16.85999, quadrature | −16.86627 (0.0062) | 0.0086 | −16.86462 (0.0088) | 0.19 |

- Largest `|Julia − R|` 0.0042 (logistic). Against the references, Julia is within 0.0046 and
  R within 0.0063, both on the hierarchical model. For the logistic model, importance
  sampling with a t₄ proposal and 10⁶ draws, run once outside the suite, gave −49.1892 ±
  0.0007.
- R's `mcse_logml` (median over repetitions) is between 0.8 and 1.25 times the Julia NSE. It
  is metadata and not tested. The SD of R's repetitions is smaller than either, as it leaves
  out the posterior draws.
- R's `as.numeric` is not correctly rounded: 16 of the 68000 seven-digit draws came out one
  unit in the last place off the nearest double. The generator builds each draw from an
  integer mantissa and an exact power of ten instead; every draw in the file then parses in
  Julia to the double R used. Two runs on the same day give byte-identical files.
- 103 tests; 6.5 s after `test/bridge.jl` has run, 17 s on their own in a fresh session.

## 8. Repository, CI and registration

```
BayesFactors.jl/
├── Project.toml  LICENSE-MIT  LICENSE-APACHE  README.md  AGENTS.md  .JuliaFormatter.toml
├── .github/workflows/{CI,Docs,Format,TagBot,CompatHelper}.yml
├── src/BayesFactors.jl
├── src/{evidence,proposals,bridge,nse,diagnostics,comparison,savagedickey}.jl
├── src/tests/{ttest,proportion,correlation}.jl
├── ext/BayesFactorsFlexiChainsExt.jl
├── test/{Project.toml,runtests,aqua,bridge,nse,diagnostics,comparison,defaulttests,testmodels}.jl
├── test/fixtures/{generate.R,bayesfactor_r.toml}
├── test/turing/{Project.toml,runtests.jl,extraction.jl,evidence.jl}
├── test/flexichains07/{Project.toml,runtests.jl}
└── docs/{Project.toml,make.jl,src/refs.bib,src/{index,bridgesampling,turing,comparison,savagedickey,tests,diagnostics,method,api}.md}
```

- Licence: MIT OR Apache-2.0.
- CI: core tests, which never load Turing, on Julia `1.10` and `1` on Ubuntu and `1` on
  macOS and Windows. Turing tests in their own environment on Julia `1.10` and `1`, Ubuntu
  only. One FlexiChains 0.7 job, Julia `1`. No coverage service.
- Formatting: JuliaFormatter, Blue style, checked in CI.
- Docs: Documenter, deployed to `gh-pages`, with a `DOCUMENTER_KEY` for tagged builds.
  `checkdocs = :exports` counts the module itself as exported, so the module docstring must
  appear in an `@docs` block.
- `docs/`, `test/turing/` and `test/flexichains07/` cannot name the package by path, because
  `[sources]` is not allowed. CI and local builds run `Pkg.develop` on the package in that
  environment first. Newer Julia versions (seen on 1.13.5) then write a `[sources]` section
  into the environment's `Project.toml`, which must not be committed. The core
  `test/Project.toml` does not need this: `Pkg.test()` adds the package itself.

Registration list for milestone 15:

1. Upper-bounded compat for every dependency, weak dependency and extra.
2. The registry's licence check finds an OSI licence in `LICENSE-MIT` or `LICENSE-APACHE`.
   Its name list does not include those file names, so it relies on the scan of all
   top-level files **[R: LicenseCheck.jl src/find_licenses.jl L9-19, L113]**. Confirm with
   `LicenseCheck.find_licenses(".")` before registering.
3. The owner comments `@JuliaRegistrator register` on the release commit. No tag is created
   by hand; TagBot tags after the merge.
4. New packages wait at least three days from the opening of the registry pull request
   **[R: JuliaRegistries/General README L74-78]**.

## 9. After the release

In `storopoli/Bayesian-Statistics`:

- `turing/21-bayes_factors-roaches.jl`, with the four models of script 20. Add the package
  under `[deps]` and `[compat]` in `turing/Project.toml`. Add `21` to `SLOW` in
  `.github/scripts/test-turing.sh` and to the matrix in `.github/workflows/models.yml`.
  Start at 4 × 5000 draws and stop when every NSE is below 0.1.
- A Bayes factor section in `slides/14-model_comparison.typ`, after the PSIS-LOO slides.

A blog post comparing LOO with Bayes factors on those four models. The effect of the prior on
the dispersion and zero-inflation parameters is the experiment's question, not a known
result: script 20's posterior means suggest that changing the dispersion prior shifts each
negative binomial evidence by about 3 log units and that most of it cancels between the two
negative binomial models.

## Open questions

| Question | Current answer |
|----------|----------------|
| FlexiChains 0.7 in compat | Kept: the upgrade-based job passes (section 4) |
| Models that need thread-safe evaluation | Rejected in v0.1 (section 4) |
| Policy for `|r| = 1` in the correlation test | The limit as `|r| → 1` (section 6) |
| Diagnostic thresholds | Evidence layer set in milestone 3 (section 3); Savage-Dickey in milestone 5 |
