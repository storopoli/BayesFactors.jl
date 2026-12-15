# Milestone 2 spike: Turing chain -> unconstrained draws -> bridge sampling evidence.
# Run with: julia --project=spike --threads=auto spike/spike.jl
# Exits non-zero if any criterion fails.

using Turing
using DynamicPPL:
    DynamicPPL,
    OnlyAccsVarInfo,
    VectorValueAccumulator,
    PriorDistributionAccumulator,
    VectorParamAccumulator,
    LogPriorAccumulator,
    LogJacobianAccumulator,
    LogLikelihoodAccumulator,
    init!!,
    InitFromParams,
    LinkAll,
    LogDensityFunction,
    getlogjoint_internal,
    getlogjoint,
    get_vector_params,
    get_vector_values,
    get_priors,
    get_range_and_transform
using FlexiChains
using LogDensityProblems
using Distributions
using StableRNGs
using QuadGK
using SpecialFunctions: loggamma, logbeta
using LogExpFunctions: logsumexp, logaddexp, logistic
using LinearAlgebra: Symmetric
using Statistics: mean, median, cov
using Random: AbstractRNG

const NITERS = 2000
const NCHAINS = 4
const RESULTS = Tuple{String,String,String,String}[]

line(r) = println(rpad(r[1], 17), rpad(r[2], 33), rpad(r[3], 6), r[4])
function record!(model, criterion, pass, detail)
    push!(RESULTS, (model, criterion, pass ? "PASS" : "FAIL", detail))
    line(last(RESULTS))
    return pass
end
function info(model, item, detail)
    push!(RESULTS, (model, item, "INFO", detail))
    line(last(RESULTS))
    return nothing
end
fmt(x) = string(round(x; sigdigits=4))

#############
# Models    #
#############

# 1. Beta-binomial, p ~ Beta(a, b), y ~ Binomial(n, p).
#    log p(y) = log C(n, y) + log B(a + y, b + n - y) - log B(a, b)
# `check_args = false`: with ForwardDiff 1.x, a logit-linked p that saturates to 1.0 is a
# Dual whose comparison with one(p) is false, so the argument check throws during NUTS.
# The density is unchanged.
@model function betabinomial(y, n, a, b)
    p ~ Beta(a, b)
    y ~ Binomial(n, p; check_args=false)
    return nothing
end
const BB = (; y=7, n=20, a=2.0, b=3.0)
function exact_bb(d)
    return loggamma(d.n + 1) - loggamma(d.y + 1) - loggamma(d.n - d.y + 1) +
           logbeta(d.a + d.y, d.b + d.n - d.y) - logbeta(d.a, d.b)
end
function quad_bb(d)
    f(p) = logpdf(Beta(d.a, d.b), p) + logpdf(Binomial(d.n, p), d.y)
    return logquad(f, 0.0, 1.0)
end

# 2. Gamma-Poisson, λ ~ Gamma(α, θ) with shape α and scale θ (rate β = 1/θ),
#    y_i ~ Poisson(λ), i = 1..n, S = Σ y_i.
#    log p(y) = -Σ log(y_i!) + α log β - log Γ(α) + log Γ(α + S) - (α + S) log(β + n)
@model function gammapoisson(y, α, θ)
    λ ~ Gamma(α, θ)
    for i in eachindex(y)
        y[i] ~ Poisson(λ)
    end
    return nothing
end
const GP = (; y=[2, 1, 0, 3, 2, 4, 1, 2, 3, 1, 0, 2], α=3.0, θ=0.5)
function exact_gp(d)
    β = 1 / d.θ
    n = length(d.y)
    S = sum(d.y)
    return -sum(loggamma.(d.y .+ 1)) + d.α * log(β) - loggamma(d.α) + loggamma(d.α + S) -
           (d.α + S) * log(β + n)
end
function quad_gp(d)
    f(λ) = logpdf(Gamma(d.α, d.θ), λ) + sum(logpdf.(Poisson(λ), d.y))
    return logquad(f, 0.0, Inf)
end

# 3. Normal with unknown mean and variance, normal-inverse-gamma prior:
#    σ² ~ InverseGamma(a0, b0) with shape a0 and scale b0, μ | σ² ~ Normal(m0, √(σ²/κ0)),
#    y_i ~ Normal(μ, √σ²), i = 1..n.
#    κn = κ0 + n, an = a0 + n/2, bn = b0 + (Σ(y_i - ȳ)² + κ0 n (ȳ - m0)² / κn) / 2,
#    log p(y) = -(n/2) log(2π) + (1/2) log(κ0/κn) + a0 log b0 - an log bn
#               + log Γ(an) - log Γ(a0)
@model function normalinvgamma(y, m0, κ0, a0, b0)
    σ² ~ InverseGamma(a0, b0)
    μ ~ Normal(m0, sqrt(σ² / κ0))
    for i in eachindex(y)
        y[i] ~ Normal(μ, sqrt(σ²))
    end
    return nothing
end
const NIG = (;
    y=[1.21, 0.43, 2.05, 1.67, 0.12, 1.38, 0.95, 2.41, 1.02, 0.66, 1.83, 1.29],
    m0=0.0,
    κ0=1.0,
    a0=3.0,
    b0=2.0,
)
function exact_nig(d)
    n = length(d.y)
    ȳ = mean(d.y)
    κn = d.κ0 + n
    an = d.a0 + n / 2
    bn = d.b0 + (sum(abs2, d.y .- ȳ) + d.κ0 * n * (ȳ - d.m0)^2 / κn) / 2
    return -(n / 2) * log(2π) + log(d.κ0 / κn) / 2 + d.a0 * log(d.b0) - an * log(bn) +
           loggamma(an) - loggamma(d.a0)
end
# Two-dimensional quadrature over (μ, t = log σ²), Jacobian exp(t) included.
function quad_nig(d)
    function f(μ, t)
        σ² = exp(t)
        v =
            logpdf(InverseGamma(d.a0, d.b0), σ²) +
            t +
            logpdf(Normal(d.m0, sqrt(σ² / d.κ0)), μ) +
            sum(logpdf.(Normal(μ, sqrt(σ²)), d.y))
        return isnan(v) ? -Inf : v
    end
    c = maximum(f(μ, t) for μ in range(-5, 5; length=201), t in range(-6, 4; length=201))
    inner(t) = quadgk(μ -> exp(f(μ, t) - c), -Inf, Inf; rtol=1e-12)[1]
    return log(quadgk(inner, -Inf, Inf; rtol=1e-10)[1]) + c
end

# log ∫ exp(f), shifted by the maximum of f on a grid so nothing over- or underflows.
function logquad(f, lo, hi)
    grid = if isfinite(hi)
        range(lo, hi; length=1002)[2:(end - 1)]
    else
        range(1e-6, 50; length=2000)
    end
    c = maximum(f, grid)
    function g(x)
        v = f(x)
        return isnan(v) ? 0.0 : exp(v - c)
    end
    return log(quadgk(g, lo, hi; rtol=1e-12)[1]) + c
end

################
# Extraction   #
################

# PLAN.md section 4, as written.
function extract(model, chain)
    niters, nchains = size(chain)
    v0 = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator())
    _, v0 = init!!(model, v0, InitFromParams(chain, 1, 1, nothing), LinkAll())
    ldf = LogDensityFunction(model, getlogjoint_internal, v0)
    dim = LogDensityProblems.dimension(ldf)
    vi0 = OnlyAccsVarInfo(
        LogPriorAccumulator(),
        LogJacobianAccumulator(),
        LogLikelihoodAccumulator(),
        VectorParamAccumulator(ldf),
    )
    θ = Array{Float64}(undef, niters, nchains, dim)
    lp = Matrix{Float64}(undef, niters, nchains)
    lj = Matrix{Float64}(undef, niters, nchains)
    for j in 1:nchains, i in 1:niters
        _, vi = init!!(model, vi0, InitFromParams(chain, i, j, nothing), LinkAll())
        θ[i, j, :] .= get_vector_params(vi)
        lp[i, j] = getlogjoint_internal(vi)
        lj[i, j] = getlogjoint(vi)
    end
    return (; v0, ldf, θ, lp, lj)
end

# Constrained log joint only, for the changed-data check.
function recompute_logjoint(model, chain)
    niters, nchains = size(chain)
    vi0 = OnlyAccsVarInfo(LogPriorAccumulator(), LogLikelihoodAccumulator())
    lj = Matrix{Float64}(undef, niters, nchains)
    for j in 1:nchains, i in 1:niters
        _, vi = init!!(model, vi0, InitFromParams(chain, i, j, nothing), LinkAll())
        lj[i, j] = getlogjoint(vi)
    end
    return lj
end

#########################
# Throwaway bridge      #
#########################

# PLAN.md section 3 iteration, s1 = N1/(N1+N2), no NSE.
function bridge(rng::AbstractRNG, ldf, θ, lp; tol=1e-10, maxiter=10_000)
    niters, nchains, dim = size(θ)
    h = niters ÷ 2
    fit = reshape(θ[1:h, :, :], :, dim)
    post = reshape(θ[(h + 1):end, :, :], :, dim)
    lpost = vec(lp[(h + 1):end, :])
    g = MvNormal(vec(mean(fit; dims=1)), Symmetric(cov(fit)))
    N1 = size(post, 1)
    N2 = N1
    ξ = rand(rng, g, N2)
    l1 = [lpost[k] - logpdf(g, post[k, :]) for k in 1:N1]
    l2 = [LogDensityProblems.logdensity(ldf, ξ[:, k]) - logpdf(g, ξ[:, k]) for k in 1:N2]
    lstar = median(l1)
    ls1 = log(N1 / (N1 + N2))
    ls2 = log(N2 / (N1 + N2))
    ρ = 0.0
    for it in 1:maxiter
        lnum = logsumexp((l2 .- lstar) .- logaddexp.(ls1 .+ l2 .- lstar, ls2 + ρ)) - log(N2)
        lden = logsumexp(.-logaddexp.(ls1 .+ l1 .- lstar, ls2 + ρ)) - log(N1)
        ρnew = lnum - lden
        if abs(ρnew - ρ) < tol
            return ρnew + lstar, it
        end
        ρ = ρnew
    end
    return NaN, maxiter
end

#############
# Run       #
#############

# Criterion 4: the Beta-binomial with a variable `z` that its chain does not contain.
@model function withextra(y, n, a, b)
    p ~ Beta(a, b)
    z ~ Normal(0, 1)
    y ~ Binomial(n, p; check_args=false)
    return nothing
end

# A discrete latent variable, to see it through `get_priors`.
@model function withdiscrete()
    k ~ Poisson(3.0)
    x ~ Normal(k, 1.0)
    return nothing
end

chainvalues(chain, vn) = Array(chain[vn])

function run_model(name, model, altmodel, exact, quad, invlinks, seed)
    println("\n== ", name)
    q = quad()
    record!(
        name,
        "exact vs quadrature",
        abs(q - exact) <= 1e-6,
        "exact $(exact), quadrature $(q), diff $(fmt(abs(q - exact)))",
    )

    chain = sample(
        StableRNG(seed), model, NUTS(), MCMCThreads(), NITERS, NCHAINS; progress=false
    )
    info(name, "chain", "$(typeof(chain).name.name), size $(size(chain))")
    size(chain) == (NITERS, NCHAINS) || error("unexpected chain size $(size(chain))")

    t = @elapsed ex = extract(model, chain)
    (; ldf, θ, lp, lj) = ex
    info(
        name, "extraction time", "$(fmt(t)) s for $(NITERS * NCHAINS) draws (incl. compile)"
    )

    # Criterion 1, after the whole array is filled.
    err1 = maximum(
        abs(LogDensityProblems.logdensity(ldf, θ[i, j, :]) - lp[i, j]) for
        i in 1:NITERS, j in 1:NCHAINS
    )
    record!(name, "1 logdensity(ldf, θ) == lp", err1 <= 1e-8, "max abs diff $(fmt(err1))")

    # Criterion 2.
    est, iters = bridge(StableRNG(seed + 100), ldf, θ, lp)
    err2 = abs(est - exact)
    record!(
        name,
        "2 bridge vs exact",
        err2 <= 0.05,
        "estimate $(fmt(est)), exact $(fmt(exact)), diff $(fmt(err2)), $(iters) iterations",
    )

    # Criterion 3.
    rows = unique(eachrow(reshape(θ, :, size(θ, 3))))
    stored = [chainvalues(chain, vn) for (vn, _) in invlinks]
    ndistinct = length(unique(zip((vec(s) for s in stored)...)))
    err3 = 0.0
    for (k, (vn, f)) in enumerate(invlinks)
        r = get_range_and_transform(ldf, vn).range
        length(r) == 1 || error("expected a scalar range for $vn")
        back = f.(θ[:, :, only(r)])
        err3 = max(err3, maximum(abs.(back .- stored[k]) ./ max.(abs.(stored[k]), 1)))
    end
    pass3 = length(rows) > 1 && length(rows) == ndistinct && err3 <= 1e-10
    record!(
        name,
        "3 rows differ, inverse link",
        pass3,
        "$(length(rows)) distinct rows, $(ndistinct) distinct chain draws, " *
        "max rel diff $(fmt(err3))",
    )

    # Criterion 5.
    stored_lj = Array(chain[FlexiChains.Extra(:logjoint)])
    err5 = maximum(abs.(lj .- stored_lj))
    lj_alt = recompute_logjoint(altmodel, chain)
    d5 = abs.(lj_alt .- stored_lj)
    frac = count(>(1e-8), d5) / length(d5)
    record!(
        name, "5 logjoint stored == recomputed", err5 <= 1e-8, "max abs diff $(fmt(err5))"
    )
    record!(
        name,
        "5 changed data point differs",
        frac > 0,
        "$(round(100 * frac; digits=2))% of draws differ by > 1e-8, " *
        "median abs diff $(fmt(median(d5)))",
    )

    # Three-argument constructor.
    ldf3 = LogDensityFunction(model, getlogjoint_internal, LinkAll())
    dim3 = LogDensityProblems.dimension(ldf3)
    samedim = dim3 == LogDensityProblems.dimension(ldf)
    err3arg = if samedim
        maximum(
            abs(LogDensityProblems.logdensity(ldf3, θ[i, j, :]) - lp[i, j]) for
            i in 1:NITERS, j in 1:NCHAINS
        )
    else
        NaN
    end
    record!(
        name,
        "extra: 3-arg LogDensityFunction",
        samedim && err3arg <= 1e-8,
        "dimension $(dim3) vs $(LogDensityProblems.dimension(ldf)), " *
        "max abs diff $(fmt(err3arg))",
    )

    return (; chain, ex, est)
end

function criterion4(chain)
    name = "beta-binomial"
    model = withextra(BB.y, BB.n, BB.a, BB.b)
    msg = try
        v = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator())
        init!!(model, v, InitFromParams(chain, 1, 1, nothing), LinkAll())
        nothing
    catch e
        sprint(showerror, e)
    end
    record!(
        name,
        "4 missing variable throws",
        msg !== nothing,
        msg === nothing ? "no error" : "error: " * first(split(msg, '\n')),
    )

    # Default fallback, for the record: z is drawn from its prior without any message.
    zs = Float64[]
    ljs = Float64[]
    for s in (1, 2)
        v = OnlyAccsVarInfo(
            VectorValueAccumulator(), LogPriorAccumulator(), LogLikelihoodAccumulator()
        )
        _, v = init!!(StableRNG(s), model, v, InitFromParams(chain, 1, 1), LinkAll())
        push!(zs, only(DynamicPPL.get_internal_value(get_vector_values(v)[@varname(z)])))
        push!(ljs, getlogjoint(v))
    end
    ldfd = LogDensityFunction(
        model,
        getlogjoint_internal,
        last(
            init!!(
                StableRNG(3),
                model,
                OnlyAccsVarInfo(VectorValueAccumulator()),
                InitFromParams(chain, 1, 1),
                LinkAll(),
            ),
        ),
    )
    info(
        name,
        "4 default fallback (danger)",
        "no error; z drawn as $(fmt(zs[1])) and $(fmt(zs[2])) with two RNGs, logjoint " *
        "$(fmt(ljs[1])) / $(fmt(ljs[2])) vs stored " *
        "$(fmt(chain[FlexiChains.Extra(:logjoint)][1, 1])), " *
        "LogDensityFunction dimension $(LogDensityProblems.dimension(ldfd))",
    )
    return nothing
end

function discrete_check()
    name = "discrete"
    model = withdiscrete()
    chain = sample(StableRNG(7), model, Prior(), 20; progress=false)
    v0 = OnlyAccsVarInfo(VectorValueAccumulator(), PriorDistributionAccumulator())
    _, v0 = init!!(model, v0, InitFromParams(chain, 1, 1, nothing), LinkAll())
    priors = get_priors(v0)
    found = [d for d in values(priors) if d isa Distribution{<:Any,Discrete}]
    record!(
        name,
        "extra: discrete via get_priors",
        length(found) == 1,
        "priors $(collect(values(priors))), discrete $(found)",
    )
    return nothing
end

function main()
    info(
        "versions",
        "packages",
        "Julia $(VERSION), Turing $(pkgversion(Turing)), " *
        "DynamicPPL $(pkgversion(DynamicPPL)), FlexiChains $(pkgversion(FlexiChains)), " *
        "$(Threads.nthreads()) threads",
    )
    nig = run_model(
        "normal-invgamma",
        normalinvgamma(NIG.y, NIG.m0, NIG.κ0, NIG.a0, NIG.b0),
        normalinvgamma([NIG.y[1] + 0.5; NIG.y[2:end]], NIG.m0, NIG.κ0, NIG.a0, NIG.b0),
        exact_nig(NIG),
        () -> quad_nig(NIG),
        [@varname(σ²) => exp, @varname(μ) => identity],
        3,
    )
    bb = run_model(
        "beta-binomial",
        betabinomial(BB.y, BB.n, BB.a, BB.b),
        betabinomial(BB.y + 1, BB.n, BB.a, BB.b),
        exact_bb(BB),
        () -> quad_bb(BB),
        [@varname(p) => logistic],
        1,
    )
    run_model(
        "gamma-poisson",
        gammapoisson(GP.y, GP.α, GP.θ),
        gammapoisson([GP.y[1] + 1; GP.y[2:end]], GP.α, GP.θ),
        exact_gp(GP),
        () -> quad_gp(GP),
        [@varname(λ) => exp],
        2,
    )
    criterion4(bb.chain)
    discrete_check()

    # Wall time of the extraction loop on model 3, after compilation.
    model3 = normalinvgamma(NIG.y, NIG.m0, NIG.κ0, NIG.a0, NIG.b0)
    t = @elapsed extract(model3, nig.chain)
    info(
        "normal-invgamma",
        "extraction time (warm)",
        "$(fmt(t)) s for $(NITERS * NCHAINS) draws",
    )

    println("\n== Summary")
    foreach(line, RESULTS)
    nfail = count(r -> r[3] == "FAIL", RESULTS)
    println(nfail == 0 ? "ALL PASS" : "$(nfail) FAILED")
    return nfail
end

exit(main() == 0 ? 0 : 1)
