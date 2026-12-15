"""
    BridgeEstimate{P<:AbstractProposal} <: AbstractEvidence

The result of [`bridgesampling`](@ref). Use [`logevidence`](@ref) and [`nse`](@ref) for the
estimate and its numerical standard error.

Fields:

- `logevidence`, `nse`: the estimate of log p(y) and its numerical standard error. Both are
  `NaN` for a failed estimate, and `failure` then holds the reason (otherwise `nothing`).
- `converged`, `iterations`, `bisection`: whether the iteration met `tol`, the number of
  iteration and bisection steps, and whether the bisection fallback ran.
- `ndraws`, `nchains`, `nparams`: posterior draws that went into the estimator, chains,
  parameters. `nfit`: draws used to fit the proposal (0 for a fixed proposal).
- `nproposal`: proposal draws `N₂`.
- `ess`: the effective number of posterior draws `N₁ₑ` used for the weights, and `s1`, the
  weight `N₁ₑ / (N₁ₑ + N₂)`.
- `overlap`, `max_weight_share`, `chain_discrepancy`, `rhat_max`, `integer_params`: the
  diagnostics described in [`bridgesampling`](@ref). `chain_logevidence` and `chain_nse`
  hold the per-chain estimates and their NSEs.
- `proposal`: the proposal that was used, fitted to the draws if it was not fixed, of type
  `P`, the type of the `proposal` keyword.
- `l1`: `log q − log g` at the posterior draws, a (draws, chains) matrix; `l2`: the same at
  the proposal draws.
- `flags`: the diagnostics that fired, as symbols, whether or not `warn` was set.

# Stability

Stable API: the accessors [`logevidence`](@ref) and [`nse`](@ref); the fields `flags`,
`failure`, `converged`, `ndraws`, `nchains`, `nparams` and `ess`; and the diagnostic values
that have a threshold keyword: `overlap`, `max_weight_share`, `chain_discrepancy`,
`rhat_max` and `nse`. The other fields are for inspection and may change between minor
versions, among them the log ratios `l1` and `l2`, the internals of `proposal`, the
per-chain values `chain_logevidence` and `chain_nse`, the iteration details `iterations`
and `bisection`, and the weight `s1`. The positional constructor of `BridgeEstimate` is
not public.
"""
struct BridgeEstimate{P<:AbstractProposal} <: AbstractEvidence
    logevidence::Float64
    nse::Float64
    failure::Union{Nothing,String}
    converged::Bool
    iterations::Int
    bisection::Bool
    ndraws::Int
    nchains::Int
    nparams::Int
    nfit::Int
    nproposal::Int
    ess::Float64
    s1::Float64
    overlap::Float64
    max_weight_share::Float64
    chain_logevidence::Vector{Float64}
    chain_nse::Vector{Float64}
    chain_discrepancy::Float64
    rhat_max::Float64
    integer_params::Vector{Int}
    proposal::P
    l1::Matrix{Float64}
    l2::Vector{Float64}
    flags::Vector{Symbol}
end

logevidence(e::BridgeEstimate) = e.logevidence
nse(e::BridgeEstimate) = e.nse

function Base.show(io::IO, e::BridgeEstimate)
    print(io, "BridgeEstimate(", e.logevidence, ", nse = ", e.nse, ")")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", e::BridgeEstimate)
    print(io, "BridgeEstimate\n  log evidence: ")
    if e.failure !== nothing
        print(io, "NaN (failed: ", e.failure, ")")
    else
        print(io, _value_string(e.logevidence, e.nse))
    end
    print(io, "\n  ", e.ndraws, " posterior draws (ESS ", round(Int, e.ess), ") in ")
    print(io, e.nchains, e.nchains == 1 ? " chain, " : " chains, ")
    print(io, e.nproposal, " proposal draws, ", e.nparams)
    print(io, e.nparams == 1 ? " parameter" : " parameters")
    if e.failure === nothing
        print(io, "\n  ", e.converged ? "converged" : "did not converge", " in ")
        print(io, _plural(e.iterations, "iteration"))
        e.bisection && print(io, " (bisection)")
        print(io, ", estimated overlap ", round(e.overlap; sigdigits=2))
    end
    print(io, "\n  proposal: ", _summary(e.proposal))
    e.nfit > 0 && print(io, " from ", e.nfit, " draws")
    isempty(e.flags) || print(io, "\n  flags: ", join(e.flags, ", "))
    return nothing
end

"""
    bridgesampling([rng,] ℓ, draws; proposal = NormalProposal(), split = true,
                   nproposal = nothing, ess = true, tol = 1e-10, maxiter = 1_000,
                   logdensities = nothing, warn = true, overlap_limit = 0.01,
                   weight_share_limit = 0.2, chain_discrepancy_limit = 4.0,
                   rhat_limit = 1.05, nse_limit = 0.1) -> BridgeEstimate
    bridgesampling([rng,] model::DynamicPPL.Model, chain; kwargs...) -> BridgeEstimate

Estimate the log marginal likelihood log p(y) by bridge sampling with a normal proposal
(Meng and Wong 1996; Gronau et al. 2017), with the numerical standard error of
Frühwirth-Schnatter (2004).

`ℓ` implements the LogDensityProblems interface (`capabilities`, `dimension` and
`logdensity`). `logdensity(ℓ, θ)` must be the unnormalised log posterior on the scale of
the draws, normally the unconstrained scale: `log p(y | θ) + log p(θ)` plus the
log-Jacobian of the transform, with every normalising constant of the prior and the
likelihood included. The LogDensityProblems interface allows a log density to be off by a
constant; here that constant ends up in the log evidence. On a bounded scale, `ℓ` must
return `-Inf` outside the support; the estimate is valid but less precise.

`draws` is an array of size `(draws, chains, parameters)`, or a matrix of size
`(draws, parameters)` for one chain. They must be stationary, equally weighted draws from
the posterior of exactly this model and data. Each chain needs at least 10 draws in the
estimator, so at least 19 draws with `split = true`.

# Keywords

- `proposal`: an [`AbstractProposal`](@ref). `NormalProposal()` is fitted to the draws;
  `NormalProposal(μ, Σ)` is fixed.
- `split`: for a fitted proposal, `true` fits it to the first half of every chain and uses
  the second half in the estimator; `false` uses every draw for both, so the estimator
  reuses the draws the proposal was fitted to. A fixed proposal ignores `split`: every
  draw goes into the estimator.
- `nproposal`: the number of proposal draws `N₂`. `nothing` means as many as there are
  posterior draws in the estimator.
- `ess`: `true` uses the effective number of posterior draws `N₁ₑ` in the weight
  `s₁ = N₁ₑ / (N₁ₑ + N₂)`: the median over parameters of
  `MCMCDiagnosticTools.ess(...; kind = :basic)`, capped at their number. `false` uses their
  number. The estimator is consistent for any weight; this one suits correlated draws.
- `tol`, `maxiter`: the fixed-point iteration stops when `|Δ log r| < tol`. After `maxiter`
  steps it switches to bisection. `tol` must be finite and ≥ 0.
- `logdensities`: `logdensity(ℓ, θ)` at every posterior draw, precomputed, of size
  `(draws, chains)`, or a vector for a matrix of draws. It replaces the evaluation of `ℓ`
  at the posterior draws; `ℓ` is still evaluated at the proposal draws.
- `warn`: emit a warning for each diagnostic that fires. The `flags` field records them
  either way.

# Diagnostics

Each diagnostic has a field in the result, a flag in `flags` and, except the first two
and `:integer`, a threshold keyword, which must be finite and ≥ 0. The thresholds are
heuristics, set against deliberately broken targets in the test suite.

| Flag | Field | Fires when |
|:-----|:------|:-----------|
| `:convergence` | `converged` | the iteration did not meet `tol`, even after the bisection fallback |
| `:proposal` | `proposal.covariance` | a fitted `NormalProposal` used the ridge or diagonal fallback |
| `:overlap` | `overlap` | below `overlap_limit`; it estimates ∫ 2pg / (p + g), which is at most 1 |
| `:weight_share` | `max_weight_share` | one term carries more than `weight_share_limit` of either sum |
| `:chain_discrepancy` | `chain_discrepancy` | some chain's estimate differs from the pooled one by more than `chain_discrepancy_limit` of its own NSE, or some chain's estimate or NSE is not finite (`chain_discrepancy` is then `NaN`) |
| `:rhat` | `rhat_max` | the largest rank-normalised split R-hat over parameters, from all draws, exceeds `rhat_limit`, or R-hat is `NaN` for some parameter (`rhat_max` is then the largest over the others) |
| `:integer` | `integer_params` | a parameter takes only integer values |
| `:nse` | `nse` | above `nse_limit` |

A failed estimate has the single flag `:failed`.

The per-chain estimates in `chain_logevidence` use one chain's posterior draws and all the
proposal draws. They need at least two chains.

Not detected: a mode that no chain visited; separated modes of the same shape and weight,
one per chain (the per-chain estimates agree; `rhat_max` fires); models whose structure
changes between draws; improper priors; terms of the log density that are not normalised.

# Errors and failures

Non-finite draws, a constant parameter, `NaN` or `+Inf` from `ℓ` anywhere, and `-Inf` at a
posterior draw are errors. `-Inf` at a proposal draw is valid and contributes nothing. If
it occurs at every proposal draw, the estimate fails: `logevidence` and `nse` are `NaN` and
`failure` says why. The estimate also fails when the iteration or the NSE gives a value that
is not finite.

# Turing models

With Turing loaded, `bridgesampling([rng,] model, chain; kwargs...)` takes a model and the
chain that `sample` returned for it, and passes the keywords on, except `logdensities`,
which is an `ArgumentError`: the chain's stored `logjoint` is on the constrained scale
without the log-Jacobian. The chain must be of the type Turing returns by default, a
FlexiChains `VNChain`. Each draw is moved to the unconstrained scale of DynamicPPL's
`LogDensityFunction`, log-Jacobian included. Draws are read by position, so relabelling a
chain does not change the estimate.

The model must be the one that was sampled, with the same data. Conditioned variables and
data arguments are observations; fixed variables (`fix`) are constants with no prior term;
`:=` quantities are not parameters. An `ArgumentError` is thrown when:

- the model has a discrete latent variable, or is marked with `setthreadsafe`;
- a variable of the model has no value in the chain, the chain has a variable that the
  model does not, or the chain stores `missing` for a parameter;
- a variable in the chain holds more or fewer values than the model reads from it;
- the chain has no draws, or stores a `logjoint` that is not finite;
- the log joint recomputed from the model differs from the stored `logjoint` `s` by more
  than `min(1e-8 max(1, |s|), 1e-4)` at any draw;
- the model's variables at some draw, or at some proposal draw, differ from those at the
  first draw;
- the log density does not reproduce the recorded values at ten draws spread over the
  chain, as for a model that calls `rand` outside a tilde statement.

Any other chain type is an `ArgumentError` as well.
"""
function bridgesampling(ℓ, draws::AbstractArray{<:Real}; kwargs...)
    return bridgesampling(Random.default_rng(), ℓ, draws; kwargs...)
end

function bridgesampling(
    rng::AbstractRNG,
    ℓ,
    draws::AbstractArray{<:Real};
    proposal::AbstractProposal=NormalProposal(),
    split::Bool=true,
    nproposal::Union{Nothing,Integer}=nothing,
    ess::Bool=true,
    tol::Real=1e-10,
    maxiter::Integer=1_000,
    logdensities::Union{Nothing,AbstractArray{<:Real}}=nothing,
    warn::Bool=true,
    overlap_limit::Real=DEFAULT_LIMITS.overlap_limit,
    weight_share_limit::Real=DEFAULT_LIMITS.weight_share_limit,
    chain_discrepancy_limit::Real=DEFAULT_LIMITS.chain_discrepancy_limit,
    rhat_limit::Real=DEFAULT_LIMITS.rhat_limit,
    nse_limit::Real=DEFAULT_LIMITS.nse_limit,
)
    tol = Float64(tol)
    (isfinite(tol) && tol >= 0) ||
        throw(ArgumentError("`tol` must be finite and ≥ 0, got $tol"))
    maxiter >= 0 || throw(ArgumentError("`maxiter` must be ≥ 0, got $maxiter"))
    limits = _check_limits((;
        overlap_limit, weight_share_limit, chain_discrepancy_limit, rhat_limit, nse_limit
    ))

    θ = _draws_array(draws)
    n, m, d = size(θ)
    _check_logdensity(ℓ, d)
    _check_constant(θ, "posterior draws")

    # Fitting and evaluation draws.
    if _isfitted(proposal)
        _dimension(proposal) == d || throw(
            DimensionMismatch(
                "the proposal has $(_dimension(proposal)) parameters, the draws have $d"
            ),
        )
        g, fitrows, evalrows = proposal, 1:0, 1:n
    else
        h = split ? n ÷ 2 : n
        fitrows, evalrows = 1:h, split ? ((h + 1):n) : (1:n)
        g = _fit(proposal, reshape(θ[fitrows, :, :], :, d))
    end
    neval = length(evalrows)
    neval >= 10 || throw(
        ArgumentError(
            "each chain needs at least 10 draws in the estimator, got $neval " *
            "($n draws per chain" *
            (split && !_isfitted(proposal) ? ", split in half)" : ")"),
        ),
    )
    θ1 = θ[evalrows, :, :]
    _check_constant(θ1, "posterior draws that go into the estimator")
    N1 = neval * m
    N2 = nproposal === nothing ? N1 : Int(nproposal)
    N2 >= 2 || throw(ArgumentError("`nproposal` must be ≥ 2, got $N2"))

    # Log densities at the posterior draws.
    lq1 = if logdensities === nothing
        X = permutedims(reshape(θ1, :, d))
        [_logdensity(ℓ, X[:, k]) for k in axes(X, 2)]
    else
        vec(_logdensities_array(logdensities, draws, n, m)[evalrows, :])
    end
    _check_posterior_values(lq1)

    # Proposal draws.
    ξ = _rand(rng, g, N2)
    lq2 = [_logdensity(ℓ, ξ[:, k]) for k in axes(ξ, 2)]
    _check_proposal_values(lq2)

    l1 = reshape(lq1 .- _logpdf(g, permutedims(reshape(θ1, :, d))), neval, m)
    l2 = lq2 .- _logpdf(g, ξ)

    # Weights.
    N1e = ess ? _effective_draws(θ1) : Float64(N1)
    isnan(N1e) && throw(ArgumentError("the effective sample size could not be computed"))
    logs1 = log(N1e) - log(N1e + N2)
    logs2 = log(N2) - log(N1e + N2)

    integer_params = _integer_params(θ)
    (; rhat_max, rhat_undefined) = _rhat_max(θ)
    nfit = length(fitrows) * m

    r = if all(==(-Inf), l2)
        _failed("the log density is -Inf at all $N2 proposal draws", m)
    else
        _estimate(θ1, l1, l2, logs1, logs2, N2, ess; tol, maxiter)
    end

    partial = (;
        r...,
        ndraws=N1,
        nchains=m,
        nparams=d,
        nfit,
        nproposal=N2,
        ess=N1e,
        s1=exp(logs1),
        rhat_max,
        rhat_undefined,
        integer_params,
        proposal=g,
    )
    flags, msgs = _flags(partial, limits)
    if warn
        for msg in msgs
            @warn msg
        end
    end
    return BridgeEstimate(
        partial.logevidence,
        partial.nse,
        partial.failure,
        partial.converged,
        partial.iterations,
        partial.bisection,
        N1,
        m,
        d,
        nfit,
        N2,
        N1e,
        exp(logs1),
        partial.overlap,
        partial.max_weight_share,
        partial.chain_logevidence,
        partial.chain_nse,
        partial.chain_discrepancy,
        rhat_max,
        integer_params,
        g,
        l1,
        l2,
        flags,
    )
end

function _failed(failure, m; iterations=0, bisection=false)
    return (;
        logevidence=NaN,
        nse=NaN,
        failure,
        converged=false,
        iterations,
        bisection,
        overlap=NaN,
        max_weight_share=NaN,
        chain_logevidence=fill(NaN, m),
        chain_nse=fill(NaN, m),
        chain_discrepancy=NaN,
    )
end

# Estimate, NSE, overlap, weight share and per-chain estimates.
function _estimate(θ1, l1, l2, logs1, logs2, N2, ess; tol, maxiter)
    x1 = vec(l1)
    lstar = median(x1)
    sol = _solve(x1 .- lstar, l2 .- lstar, logs1, logs2; tol, maxiter)
    isfinite(sol.ρ) || return _failed(
        "the iteration produced a non-finite value",
        size(l1, 2);
        sol.iterations,
        sol.bisection,
    )
    logz = sol.ρ + lstar
    (; nse, overlap) = _nse_overlap(l1, l2, logz, logs1, logs2)
    isfinite(nse) || return _failed(
        "the numerical standard error is $nse: the Monte Carlo standard error of the " *
        "bridge terms at the posterior draws could not be computed",
        size(l1, 2);
        sol.iterations,
        sol.bisection,
    )
    share = _max_weight_share(x1 .- lstar, l2 .- lstar, logs1, logs2, sol.ρ)

    # Per chain: that chain's draws with the shared proposal draws.
    neval, m = size(l1)
    chains = map(1:m) do j
        m == 1 && return (logz, nse)
        θj = θ1[:, j:j, :]
        # A chain stuck at one value has no ESS; its weight then uses the number of
        # draws. The per-chain estimates are diagnostics only.
        Nje = ess ? _effective_draws(θj) : Float64(neval)
        isnan(Nje) && (Nje = Float64(neval))
        ls1 = log(Nje) - log(Nje + N2)
        ls2 = log(N2) - log(Nje + N2)
        xj = l1[:, j]
        lj = median(xj)
        s = _solve(xj .- lj, l2 .- lj, ls1, ls2; tol, maxiter)
        # A failed per-chain solve leaves the chain undefined, which `_flags` reports.
        isfinite(s.ρ) || return (NaN, NaN)
        lzj = s.ρ + lj
        return (lzj, _nse_overlap(l1[:, j:j], l2, lzj, ls1, ls2).nse)
    end
    chain_logz = first.(chains)
    chain_nse = last.(chains)
    return (;
        logevidence=logz,
        nse,
        failure=nothing,
        converged=sol.converged,
        iterations=sol.iterations,
        bisection=sol.bisection,
        overlap,
        max_weight_share=share,
        chain_logevidence=chain_logz,
        chain_nse,
        chain_discrepancy=_chain_discrepancy(logz, chain_logz, chain_nse),
    )
end

# Median over parameters of the basic ESS, capped at the number of draws.
function _effective_draws(θ::Array{Float64,3})
    e = MCMCDiagnosticTools.ess(θ; kind=:basic)
    return min(median(e), Float64(size(θ, 1) * size(θ, 2)))
end

# The iteration of Meng and Wong (1996) in log space, centred at l* (already subtracted
# from x1 and x2). With ρ = log r,
#   F(ρ) = log mean_j[exp(x2ⱼ) / (s₁ exp(x2ⱼ) + s₂ exp(ρ))]
#        − log mean_i[1 / (s₁ exp(x1ᵢ) + s₂ exp(ρ))].
# F′(ρ) lies in (−1, 1), so F(ρ) − ρ is strictly decreasing; it has exactly one root when
# every x1 is finite and at least one x2 is finite.
function _solve(x1, x2, logs1, logs2; tol, maxiter)
    b1 = similar(x1)
    b2 = similar(x2)
    logN1 = log(length(x1))
    logN2 = log(length(x2))
    function F(ρ)
        @. b2 = x2 - logaddexp(logs1 + x2, logs2 + ρ)
        @. b1 = -logaddexp(logs1 + x1, logs2 + ρ)
        return (logsumexp(b2) - logN2) - (logsumexp(b1) - logN1)
    end
    ρ = 0.0
    iterations = 0
    while iterations < maxiter
        ρnew = F(ρ)
        iterations += 1
        isfinite(ρnew) || return (; ρ=NaN, converged=false, iterations, bisection=false)
        abs(ρnew - ρ) < tol &&
            return (; ρ=ρnew, converged=true, iterations, bisection=false)
        ρ = ρnew
    end
    return _bisect(ρ -> F(ρ) - ρ, ρ, tol, iterations)
end

# Bisection on the strictly decreasing h(ρ) = F(ρ) − ρ, from ρ0.
function _bisect(h, ρ0, tol, iterations)
    fail = (; ρ=NaN, converged=false, iterations, bisection=true)
    h0 = h(ρ0)
    iterations += 1
    isfinite(h0) || return (; fail..., iterations)
    abs(h0) < tol && return (; ρ=ρ0, converged=true, iterations, bisection=true)
    # Bracket: step away from ρ0 in the direction of the root, doubling the step.
    dir = h0 > 0 ? 1.0 : -1.0
    a, step = ρ0, 1.0
    b, hb = a, h0
    for _ in 1:1_100
        b = a + dir * step
        hb = h(b)
        iterations += 1
        isfinite(hb) || return (; fail..., iterations)
        abs(hb) < tol && return (; ρ=b, converged=true, iterations, bisection=true)
        dir * hb < 0 && break
        a = b
        step *= 2
    end
    dir * hb < 0 || return (; fail..., iterations)
    lo, hi = minmax(a, b)
    for _ in 1:2_200
        mid = (lo + hi) / 2
        (lo < mid < hi) || break
        hm = h(mid)
        iterations += 1
        isfinite(hm) || return (; fail..., iterations)
        abs(hm) < tol && return (; ρ=mid, converged=true, iterations, bisection=true)
        hm > 0 ? (lo = mid) : (hi = mid)
    end
    # The bracket cannot be split further: the root is located to floating-point
    # resolution, but |F(ρ) − ρ| < tol was not met.
    return (; ρ=(lo + hi) / 2, converged=false, iterations, bisection=true)
end

# Input handling.

function _draws_array(draws::AbstractArray{<:Real})
    θ = if ndims(draws) == 3
        Array{Float64,3}(draws)
    elseif ndims(draws) == 2
        reshape(Matrix{Float64}(draws), size(draws, 1), 1, size(draws, 2))
    else
        throw(
            ArgumentError(
                "draws must be (draws, chains, parameters) or (draws, parameters), got " *
                "$(ndims(draws)) dimensions",
            ),
        )
    end
    size(θ, 3) >= 1 || throw(ArgumentError("the draws have no parameters"))
    nbad = count(!isfinite, θ)
    nbad == 0 || throw(ArgumentError("$nbad draw values are not finite"))
    return θ
end

function _check_logdensity(ℓ, d)
    LogDensityProblems.capabilities(ℓ) === nothing && throw(
        ArgumentError(
            "the log density does not implement the LogDensityProblems interface: " *
            "`LogDensityProblems.capabilities` returned `nothing`",
        ),
    )
    dℓ = LogDensityProblems.dimension(ℓ)
    dℓ == d || throw(
        DimensionMismatch(
            "the log density has dimension $dℓ, the draws have $d parameters"
        ),
    )
    return nothing
end

function _check_constant(θ, what)
    constant = [k for k in axes(θ, 3) if allequal(view(θ, :, :, k))]
    isempty(constant) || throw(
        ArgumentError(
            "parameter(s) $constant are constant in the $what; remove constant " *
            "parameters before bridge sampling",
        ),
    )
    return nothing
end

_logdensity(ℓ, x) = Float64(LogDensityProblems.logdensity(ℓ, x))

function _logdensities_array(lp, draws, n, m)
    expected = ndims(draws) == 2 ? (n,) : (n, m)
    size(lp) == expected ||
        throw(DimensionMismatch("`logdensities` has size $(size(lp)), expected $expected"))
    v = reshape(Array{Float64}(lp), n, m)
    _check_posterior_values(v; what="`logdensities`")
    return v
end

function _check_posterior_values(v; what="the log density at the posterior draws")
    nnan = count(isnan, v)
    npinf = count(==(Inf), v)
    nminf = count(==(-Inf), v)
    nnan + npinf + nminf == 0 || throw(
        ArgumentError(
            "$what has $nnan NaN, $npinf +Inf and $nminf -Inf values; every posterior " *
            "draw must have a finite log density",
        ),
    )
    return nothing
end

function _check_proposal_values(v)
    nnan = count(isnan, v)
    npinf = count(==(Inf), v)
    nnan + npinf == 0 || throw(
        ArgumentError(
            "the log density at the proposal draws has $nnan NaN and $npinf +Inf values"
        ),
    )
    return nothing
end
