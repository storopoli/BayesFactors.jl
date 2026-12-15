# Cross-check against R's bridgesampling package. The fixture holds posterior draws made in
# R, the draws exactly as R's bridge_sampler used them, and R's log marginal likelihood
# from each of its repetitions, which differ only in R's proposal draws. Each model is
# written here on the unconstrained scale with its log-Jacobian, and the stored draws are
# moved to that scale. R's own error estimates are metadata and are not tested.

using Distributions: Distributions, MvNormal
using LogExpFunctions: logistic, logit, log1pexp, logaddexp, logsumexp
using QuadGK: quadgk
using SpecialFunctions: loggamma, logbeta, logabsbinomial
using TOML: TOML

const RBRIDGE = TOML.parsefile(joinpath(@__DIR__, "fixtures", "bridgesampling_r.toml"))

normlogpdf(x, m, s) = -LOG2π / 2 - log(s) - (x - m)^2 / (2 * s^2)

# Normal linear regression with known σ: y ~ N(X β, σ² I), β_k ~ N(0, s0²).
struct KnownVarianceRegression <: Target
    y::Vector{Float64}
    X::Matrix{Float64}
    σ::Float64
    s0::Float64
end
LogDensityProblems.dimension(t::KnownVarianceRegression) = size(t.X, 2)
function LogDensityProblems.logdensity(t::KnownVarianceRegression, β)
    μ = t.X * β
    return sum(normlogpdf.(t.y, μ, t.σ)) + sum(normlogpdf.(β, 0.0, t.s0))
end
function exact_logz(t::KnownVarianceRegression)
    n = length(t.y)
    Σ = Symmetric(t.σ^2 * Matrix(1.0I, n, n) + t.s0^2 * t.X * t.X')
    return Distributions.logpdf(MvNormal(zeros(n), Σ), t.y)
end

# Zero-inflated Poisson on (logit π, log λ): y_i = 0 with probability π, otherwise
# Poisson(λ); π ~ Beta(a, b), λ ~ Gamma(α, rate β). Jacobian π (1 − π) λ.
struct ZeroInflatedPoisson <: Target
    y::Vector{Int}
    a::Float64
    b::Float64
    α::Float64
    β::Float64
end
LogDensityProblems.dimension(::ZeroInflatedPoisson) = 2
function LogDensityProblems.logdensity(t::ZeroInflatedPoisson, x)
    logπ, log1mπ = -log1pexp(-x[1]), -log1pexp(x[1])
    logλ = x[2]
    λ = exp(logλ)
    ll = sum(t.y) do yi
        return if yi == 0
            logaddexp(logπ, log1mπ - λ)
        else
            log1mπ + yi * logλ - λ - loggamma(yi + 1)
        end
    end
    lp =
        (t.a - 1) * logπ + (t.b - 1) * log1mπ - logbeta(t.a, t.b) + t.α * log(t.β) -
        loggamma(t.α) + (t.α - 1) * logλ - t.β * λ
    return ll + lp + logπ + log1mπ + logλ
end
# Expanding (π + (1 − π) e^(−λ))^n0 over the n0 zeros: a finite sum of beta and gamma
# integrals.
function exact_logz(t::ZeroInflatedPoisson)
    n, n0, S = length(t.y), count(iszero, t.y), sum(t.y)
    terms = map(0:n0) do k
        return logabsbinomial(n0, k)[1] + logbeta(t.a + k, t.b + n - k) -
               (t.α + S) * log(t.β + n - k)
    end
    return logsumexp(terms) - logbeta(t.a, t.b) + t.α * log(t.β) - loggamma(t.α) +
           loggamma(t.α + S) - sum(yi -> loggamma(yi + 1), t.y)
end

# Logistic regression: y_i ~ Bernoulli(logistic(xᵢᵀ β)), β_k ~ N(0, s0²).
struct LogisticRegression <: Target
    y::Vector{Int}
    X::Matrix{Float64}
    s0::Float64
end
LogDensityProblems.dimension(t::LogisticRegression) = size(t.X, 2)
function LogDensityProblems.logdensity(t::LogisticRegression, β)
    η = t.X * β
    return sum(t.y .* η .- log1pexp.(η)) + sum(normlogpdf.(β, 0.0, t.s0))
end

# Hierarchical normal on (θ₁, …, θ_J, μ, log τ²): y_j ~ N(θ_j, s_j²), θ_j ~ N(μ, τ²),
# μ ~ N(m0, s0²), τ² ~ InverseGamma(a, scale b). Jacobian τ².
struct HierarchicalNormal <: Target
    y::Vector{Float64}
    s::Vector{Float64}
    m0::Float64
    s0::Float64
    a::Float64
    b::Float64
end
LogDensityProblems.dimension(t::HierarchicalNormal) = length(t.y) + 2
function loginvgamma(x, a, b)
    return a * log(b) - loggamma(a) - (a + 1) * log(x) - b / x
end
function LogDensityProblems.logdensity(t::HierarchicalNormal, x)
    J = length(t.y)
    θ, μ, u = x[1:J], x[J + 1], x[J + 2]
    τ = exp(u / 2)
    return sum(normlogpdf.(t.y, θ, t.s)) +
           sum(normlogpdf.(θ, μ, τ)) +
           normlogpdf(μ, t.m0, t.s0) +
           loginvgamma(exp(u), t.a, t.b) +
           u
end
# θ and μ integrated out in closed form, y | τ² ~ N(m0 1, diag(s² + τ²) + s0² 1 1ᵀ), then
# τ² by quadrature on u = log τ².
function reference_logz(t::HierarchicalNormal)
    J = length(t.y)
    function f(u)
        Σ = Symmetric(Matrix(Diagonal(t.s .^ 2 .+ exp(u))) .+ t.s0^2)
        return Distributions.logpdf(MvNormal(fill(t.m0, J), Σ), t.y) +
               loginvgamma(exp(u), t.a, t.b) +
               u
    end
    us = -15:0.01:25
    fs = f.(us)
    fmax, k = findmax(fs)
    # The integrand is negligible at both ends of the interval.
    @assert fs[1] < fmax - 40 && fs[end] < fmax - 40
    I, _ = quadgk(u -> exp(f(u) - fmax), first(us), us[k], last(us); rtol=1e-12)
    return fmax + log(I)
end
exact_logz(t::HierarchicalNormal) = reference_logz(t)

intvec(v) = Int.(v)
floatvec(v) = Float64.(v)

function rbridge_target(m)
    d = m["data"]
    name = m["name"]
    return if name == "regression"
        n = length(d["y"])
        X = [ones(n) floatvec(d["x1"]) floatvec(d["x2"])]
        KnownVarianceRegression(floatvec(d["y"]), X, d["sigma"], d["s0"])
    elseif name == "gamma_poisson"
        GammaPoisson(intvec(d["y"]), d["alpha"], d["beta"])
    elseif name == "zip"
        ZeroInflatedPoisson(intvec(d["y"]), d["a"], d["b"], d["alpha"], d["beta"])
    elseif name == "logistic"
        n = length(d["y"])
        X = [ones(n) floatvec(d["x1"]) floatvec(d["x2"]) floatvec(d["x3"])]
        LogisticRegression(intvec(d["y"]), X, d["s0"])
    elseif name == "hierarchical"
        HierarchicalNormal(
            floatvec(d["y"]), floatvec(d["s"]), d["m0"], d["s0"], d["a"], d["b"]
        )
    else
        error("unknown model $name")
    end
end

# A parameter with bounds (lb, ub) on the unconstrained scale, and the log-Jacobian of the
# inverse map: the identity on the real line, u = log(x − lb) with a lower bound, and
# u = logit((x − lb)/(ub − lb)) with both.
function unconstrain(x, lb, ub)
    isinf(lb) && isinf(ub) && return x
    isinf(ub) && return log(x - lb)
    return logit((x - lb) / (ub - lb))
end
function logjacobian(u, lb, ub)
    isinf(lb) && isinf(ub) && return 0.0
    isinf(ub) && return u
    return log(ub - lb) - log1pexp(-u) - log1pexp(u)
end

# The stored draws as (draws, chains, parameters), on the constrained scale.
function rbridge_draws(m)
    n, c = m["ndraws"], m["nchains"]
    θ = Array{Float64}(undef, n, c, length(m["params"]))
    for (k, p) in enumerate(m["params"])
        θ[:, :, k] = reshape(floatvec(m["draws"][p]), n, c)
    end
    return θ
end

# Per model: Julia's NSE cap, the cap on the standard deviation of R's repetitions, and
# the seed of the proposal draws. Both caps are about twice the values observed.
const RBRIDGE_CASES = Dict(
    "regression" => (nse_cap=0.003, rsd_cap=0.002, seed=61),
    "gamma_poisson" => (nse_cap=0.003, rsd_cap=0.002, seed=62),
    "zip" => (nse_cap=0.005, rsd_cap=0.003, seed=63),
    "logistic" => (nse_cap=0.01, rsd_cap=0.008, seed=64),
    "hierarchical" => (nse_cap=0.02, rsd_cap=0.012, seed=65),
)
const RBRIDGE_FLOOR = 0.001

@testset "R bridgesampling" begin
    @test startswith(RBRIDGE["r_version"], "R version")
    @test RBRIDGE["bridgesampling_version"] isa String
    models = RBRIDGE["model"]
    @test sort([m["name"] for m in models]) == sort(collect(keys(RBRIDGE_CASES)))
    for m in models
        name = m["name"]
        case = RBRIDGE_CASES[name]
        @testset "$name" begin
            t = rbridge_target(m)
            lb, ub = floatvec(m["lb"]), floatvec(m["ub"])
            x = rbridge_draws(m)
            d = size(x, 3)
            @test LogDensityProblems.dimension(t) == d == length(lb) == length(ub)
            @test all(
                lb[k] < x[i, j, k] < ub[k] for i in axes(x, 1), j in axes(x, 2), k in 1:d
            )
            θ = similar(x)
            for k in 1:d
                θ[:, :, k] .= unconstrain.(x[:, :, k], lb[k], ub[k])
            end

            # The Julia model is R's log posterior plus the log-Jacobian. R's draws are
            # stacked chain after chain, so its first draws are the first of chain 1.
            for (i, lr) in enumerate(m["check_logpost"])
                u = θ[i, 1, :]
                lj = sum(logjacobian(u[k], lb[k], ub[k]) for k in 1:d)
                @test LogDensityProblems.logdensity(t, u) - lj ≈ lr atol = 1e-9
            end

            # R's reference: its repetitions, with their spread capped.
            logml = floatvec(m["logml"])
            @test length(logml) == m["repetitions"]
            @test all(isfinite, logml)
            @test mean(logml) ≈ m["logml_mean"] atol = 1e-12
            @test std(logml) <= case.rsd_cap
            R = mean(logml)

            e = bridgesampling(StableRNG(case.seed), t, θ; warn=false)
            @test isempty(e.flags)
            @test e.converged
            test_accuracy(e, R; cap=case.nse_cap, floor=RBRIDGE_FLOOR)

            # Where the evidence is known, both against it. R's own error over posterior
            # draws is not in its repetitions, so the scale is Julia's NSE on the same draws.
            if haskey(m, "reference_logml")
                ref = m["reference_logml"]
                @test exact_logz(t) ≈ ref atol = 1e-8
                test_accuracy(e, ref; cap=case.nse_cap, floor=RBRIDGE_FLOOR)
                @test abs(R - ref) <= 5 * nse(e) + RBRIDGE_FLOOR
            end
        end
    end
end
