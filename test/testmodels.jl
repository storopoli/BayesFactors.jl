# Targets with known normalising constants, written by hand. Each implements the
# LogDensityProblems interface on the unconstrained scale, and `exact_logz` gives its log
# evidence. Each closed form is checked once by an independent route in `bridge.jl`.

using Distributions: Distributions, Beta, Gamma, InverseGamma, Poisson, Binomial, Normal
using LinearAlgebra:
    LinearAlgebra, Diagonal, I, LowerTriangular, cholesky, logdet, Symmetric
using LogDensityProblems: LogDensityProblems
using LogExpFunctions: logistic, logit, log1pexp, logaddexp
using Random: AbstractRNG, randn
using SpecialFunctions: erf, loggamma, logbeta
using StableRNGs: StableRNG

abstract type Target end
LogDensityProblems.capabilities(::Type{<:Target}) = LogDensityProblems.LogDensityOrder{0}()

const LOG2π = log(2π)

# Multivariate t with ν degrees of freedom, location μ and scale L Lᵀ, times exp(logc).
struct MvT <: Target
    μ::Vector{Float64}
    L::LowerTriangular{Float64,Matrix{Float64}}
    ν::Int
    logc::Float64
end
LogDensityProblems.dimension(t::MvT) = length(t.μ)
function lognormconst(t::MvT)
    d = length(t.μ)
    return loggamma((t.ν + d) / 2) - loggamma(t.ν / 2) - d / 2 * log(t.ν * π) -
           sum(log, LinearAlgebra.diag(t.L))
end
function LogDensityProblems.logdensity(t::MvT, x)
    d = length(t.μ)
    z = t.L \ (x - t.μ)
    return t.logc + lognormconst(t) - (t.ν + d) / 2 * log1p(sum(abs2, z) / t.ν)
end
exact_logz(t::MvT) = t.logc
function sample(rng::AbstractRNG, t::MvT, n)
    d = length(t.μ)
    w = vec(sum(abs2, randn(rng, t.ν, n); dims=1)) ./ t.ν
    return permutedims(t.μ .+ (t.L * randn(rng, d, n)) ./ sqrt.(w)')
end

# Skew target: x = μ + L y, with y_k = sinh((asinh(z_k) + ε) / δ) and z ~ N(0, I)
# (sinh-arcsinh, Jones and Pewsey 2009). Normalised by the change of variables:
# p(x) = Π_k φ(z_k) |dz_k/dy_k| / |det L| with z_k = sinh(δ asinh(y_k) − ε) and
# dz/dy = δ cosh(δ asinh(y) − ε) / √(1 + y²).
struct Skew <: Target
    μ::Vector{Float64}
    L::LowerTriangular{Float64,Matrix{Float64}}
    ε::Float64
    δ::Float64
    logc::Float64
end
LogDensityProblems.dimension(t::Skew) = length(t.μ)
function LogDensityProblems.logdensity(t::Skew, x)
    y = t.L \ (x - t.μ)
    s = 0.0
    for yk in y
        a = t.δ * asinh(yk) - t.ε
        z = sinh(a)
        s += -z^2 / 2 - LOG2π / 2 + log(t.δ) + log(cosh(a)) - log1p(yk^2) / 2
    end
    return t.logc + s - sum(log, LinearAlgebra.diag(t.L))
end
exact_logz(t::Skew) = t.logc
function sample_y(t::Skew, z)
    return sinh.((asinh.(z) .+ t.ε) ./ t.δ)
end
function sample(rng::AbstractRNG, t::Skew, n)
    z = randn(rng, length(t.μ), n)
    return permutedims(t.μ .+ t.L * sample_y(t, z))
end

# Gaussian AR(1) with coefficient ϕ and N(0, 1) margins, `n` draws by `m` chains by `d`
# coordinates, started from the stationary distribution.
function ar1(rng::AbstractRNG, n, m, d, ϕ)
    z = Array{Float64}(undef, n, m, d)
    s = sqrt(1 - ϕ^2)
    for k in 1:d, j in 1:m
        z[1, j, k] = randn(rng)
        for i in 2:n
            z[i, j, k] = ϕ * z[i - 1, j, k] + s * randn(rng)
        end
    end
    return z
end

# AR(1) draws from a Skew target: the transform keeps the chain stationary with the
# target as its marginal distribution.
function sample_ar1(rng::AbstractRNG, t::Skew, n, m, ϕ)
    d = length(t.μ)
    z = ar1(rng, n, m, d, ϕ)
    θ = similar(z)
    for j in 1:m, i in 1:n
        θ[i, j, :] = t.μ .+ t.L * sample_y(t, z[i, j, :])
    end
    return θ
end

# Draws as (n, m, d) from a sampler that returns (n * m, d).
function chains(rng, t, n, m)
    X = sample(rng, t, n * m)
    return reshape(X, n, m, size(X, 2))
end

# Normal-normal: y_i ~ N(μ, σ²) with σ known, μ ~ N(m0, s0²).
struct NormalNormal <: Target
    y::Vector{Float64}
    σ::Float64
    m0::Float64
    s0::Float64
end
LogDensityProblems.dimension(::NormalNormal) = 1
function LogDensityProblems.logdensity(t::NormalNormal, x)
    μ = x[1]
    lp = -LOG2π / 2 - log(t.s0) - (μ - t.m0)^2 / (2 * t.s0^2)
    ll = sum(yi -> -LOG2π / 2 - log(t.σ) - (yi - μ)^2 / (2 * t.σ^2), t.y)
    return lp + ll
end
function posterior(t::NormalNormal)
    n = length(t.y)
    v = 1 / (1 / t.s0^2 + n / t.σ^2)
    m = v * (t.m0 / t.s0^2 + sum(t.y) / t.σ^2)
    return Normal(m, sqrt(v))
end
# y ~ N(m0 1, σ² I + s0² 1 1ᵀ): Sherman-Morrison inverse and the matrix determinant lemma.
function exact_logz(t::NormalNormal)
    n = length(t.y)
    r = t.y .- t.m0
    a = t.s0^2 / t.σ^2
    q = (sum(abs2, r) - a * sum(r)^2 / (1 + n * a)) / t.σ^2
    return -n / 2 * LOG2π - n * log(t.σ) - log1p(n * a) / 2 - q / 2
end
draws(rng, t::NormalNormal, n, m) = reshape(rand(rng, posterior(t), n * m), n, m, 1)

# Beta-binomial on θ = logit(p): p ~ Beta(a, b), y ~ Binomial(n, p). Jacobian p (1 − p).
struct BetaBinomial <: Target
    y::Int
    n::Int
    a::Float64
    b::Float64
end
LogDensityProblems.dimension(::BetaBinomial) = 1
function LogDensityProblems.logdensity(t::BetaBinomial, x)
    θ = x[1]
    logp = -log1pexp(-θ)
    log1mp = -log1pexp(θ)
    lc = loggamma(t.n + 1) - loggamma(t.y + 1) - loggamma(t.n - t.y + 1)
    return (t.a + t.y) * logp + (t.b + t.n - t.y) * log1mp - logbeta(t.a, t.b) + lc
end
function exact_logz(t::BetaBinomial)
    lc = loggamma(t.n + 1) - loggamma(t.y + 1) - loggamma(t.n - t.y + 1)
    return lc + logbeta(t.a + t.y, t.b + t.n - t.y) - logbeta(t.a, t.b)
end
function draws(rng, t::BetaBinomial, n, m)
    p = rand(rng, Beta(t.a + t.y, t.b + t.n - t.y), n * m)
    return reshape(logit.(p), n, m, 1)
end

# Gamma-Poisson on θ = log λ: λ ~ Gamma(α, rate β), y_i ~ Poisson(λ). Jacobian λ.
struct GammaPoisson <: Target
    y::Vector{Int}
    α::Float64
    β::Float64
end
LogDensityProblems.dimension(::GammaPoisson) = 1
function LogDensityProblems.logdensity(t::GammaPoisson, x)
    θ = x[1]
    λ = exp(θ)
    lp = t.α * log(t.β) - loggamma(t.α) + (t.α - 1) * θ - t.β * λ
    ll = sum(t.y) * θ - length(t.y) * λ - sum(yi -> loggamma(yi + 1), t.y)
    return lp + ll + θ
end
function exact_logz(t::GammaPoisson)
    S = sum(t.y)
    n = length(t.y)
    return -sum(yi -> loggamma(yi + 1), t.y) + t.α * log(t.β) - loggamma(t.α) +
           loggamma(t.α + S) - (t.α + S) * log(t.β + n)
end
function draws(rng, t::GammaPoisson, n, m)
    λ = rand(rng, Gamma(t.α + sum(t.y), 1 / (t.β + length(t.y))), n * m)
    return reshape(log.(λ), n, m, 1)
end

# Normal-inverse-gamma regression on (β, log σ²): σ² ~ InvGamma(a0, b0),
# β | σ² ~ N(m0, σ² V0), y ~ N(X β, σ² I). Jacobian σ².
struct NIGRegression <: Target
    y::Vector{Float64}
    X::Matrix{Float64}
    m0::Vector{Float64}
    V0::Matrix{Float64}
    a0::Float64
    b0::Float64
end
LogDensityProblems.dimension(t::NIGRegression) = size(t.X, 2) + 1
function LogDensityProblems.logdensity(t::NIGRegression, x)
    k = size(t.X, 2)
    β = x[1:k]
    s = x[k + 1]
    σ² = exp(s)
    n = length(t.y)
    lσ = t.a0 * log(t.b0) - loggamma(t.a0) - (t.a0 + 1) * s - t.b0 / σ²
    C = cholesky(Symmetric(t.V0))
    r = C.L \ (β - t.m0)
    lβ = -k / 2 * (LOG2π + s) - logdet(C) / 2 - sum(abs2, r) / (2σ²)
    ll = -n / 2 * (LOG2π + s) - sum(abs2, t.y - t.X * β) / (2σ²)
    return lσ + lβ + ll + s
end
function posterior_params(t::NIGRegression)
    P0 = inv(t.V0)
    Vn = Symmetric(inv(P0 + t.X' * t.X))
    mn = Vn * (P0 * t.m0 + t.X' * t.y)
    an = t.a0 + length(t.y) / 2
    bn = t.b0 + (t.y' * t.y + t.m0' * P0 * t.m0 - mn' * (P0 + t.X' * t.X) * mn) / 2
    return (; mn, Vn, an, bn)
end
function exact_logz(t::NIGRegression)
    (; Vn, an, bn) = posterior_params(t)
    n = length(t.y)
    return -n / 2 * LOG2π + (logdet(Vn) - logdet(t.V0)) / 2 + t.a0 * log(t.b0) -
           an * log(bn) + loggamma(an) - loggamma(t.a0)
end
function draws(rng, t::NIGRegression, n, m)
    (; mn, Vn, an, bn) = posterior_params(t)
    L = cholesky(Vn).L
    k = length(mn)
    θ = Array{Float64}(undef, n, m, k + 1)
    for j in 1:m, i in 1:n
        σ² = rand(rng, InverseGamma(an, bn))
        θ[i, j, 1:k] = mn + sqrt(σ²) * (L * randn(rng, k))
        θ[i, j, k + 1] = log(σ²)
    end
    return θ
end

# Zero-mean normal with unknown variance on s = log σ²: σ² ~ InvGamma(a0, b0),
# y ~ N(0, σ² I). Jacobian σ². The null model of the nested pair in `comparison.jl`.
struct NullVariance <: Target
    y::Vector{Float64}
    a0::Float64
    b0::Float64
end
LogDensityProblems.dimension(::NullVariance) = 1
function LogDensityProblems.logdensity(t::NullVariance, x)
    s = x[1]
    σ² = exp(s)
    n = length(t.y)
    lσ = t.a0 * log(t.b0) - loggamma(t.a0) - (t.a0 + 1) * s - t.b0 / σ²
    ll = -n / 2 * (LOG2π + s) - sum(abs2, t.y) / (2σ²)
    return lσ + ll + s
end
posterior_params(t::NullVariance) = (t.a0 + length(t.y) / 2, t.b0 + sum(abs2, t.y) / 2)
posterior(t::NullVariance) = InverseGamma(posterior_params(t)...)
function exact_logz(t::NullVariance)
    an, bn = posterior_params(t)
    return -length(t.y) / 2 * LOG2π + t.a0 * log(t.b0) - loggamma(t.a0) + loggamma(an) -
           an * log(bn)
end
function draws(rng, t::NullVariance, n, m)
    return reshape(log.(rand(rng, posterior(t), n * m)), n, m, 1)
end

# Two-component normal mixture in d dimensions, weights w and 1 − w, means ±a e₁, unit
# covariance, times exp(logc).
struct Mixture <: Target
    d::Int
    a::Float64
    w::Float64
    logc::Float64
end
LogDensityProblems.dimension(t::Mixture) = t.d
function LogDensityProblems.logdensity(t::Mixture, x)
    r = sum(abs2, @view x[2:end])
    l1 = log(t.w) - ((x[1] - t.a)^2 + r) / 2
    l2 = log1p(-t.w) - ((x[1] + t.a)^2 + r) / 2
    return t.logc - t.d / 2 * LOG2π + logaddexp(l1, l2)
end
exact_logz(t::Mixture) = t.logc
# One chain in each mode: chain 1 at +a, chain 2 at −a.
function draws_by_mode(rng, t::Mixture, n)
    θ = randn(rng, n, 2, t.d)
    θ[:, 1, 1] .+= t.a
    θ[:, 2, 1] .-= t.a
    return θ
end

# The unnormalised log density of N(μ, Σ) plus logc, for exact-proposal cases.
struct Gaussian <: Target
    μ::Vector{Float64}
    L::LowerTriangular{Float64,Matrix{Float64}}
    logc::Float64
end
LogDensityProblems.dimension(t::Gaussian) = length(t.μ)
function LogDensityProblems.logdensity(t::Gaussian, x)
    z = t.L \ (x - t.μ)
    d = length(t.μ)
    return t.logc - d / 2 * LOG2π - sum(log, LinearAlgebra.diag(t.L)) - sum(abs2, z) / 2
end
exact_logz(t::Gaussian) = t.logc
function chains(rng, t::Gaussian, n, m)
    d = length(t.μ)
    X = permutedims(t.μ .+ t.L * randn(rng, d, n * m))
    return reshape(X, n, m, d)
end

# A log density shifted by a constant.
struct Shifted{T} <: Target
    t::T
    c::Float64
end
LogDensityProblems.dimension(s::Shifted) = LogDensityProblems.dimension(s.t)
LogDensityProblems.logdensity(s::Shifted, x) = LogDensityProblems.logdensity(s.t, x) + s.c

# A random lower-triangular scale with unit-scale diagonal, for correlated targets.
function random_scale(rng, d; scale=1.0)
    A = randn(rng, d, d) ./ sqrt(d)
    S = Symmetric(A * A' + I(d)) .* scale^2
    return cholesky(S).L
end

# log ∫ exp(f(x)) dx over the real line by the trapezoidal rule after x = sinh(t), which
# makes polynomial tails decay exponentially. The rule converges geometrically for smooth
# integrands of this kind.
function logquad(f; lo=-30.0, hi=30.0, h=1e-3, centre=0.0, scale=1.0)
    ts = lo:h:hi
    vals = [f(centre + scale * sinh(t)) + log(scale * cosh(t)) for t in ts]
    m = maximum(vals)
    return m + log(h * sum(v -> exp(v - m), vals))
end

# A standard normal truncated to [−h, h]: -Inf outside. With `pinf`, +Inf to the right of
# the interval instead, which only proposal draws reach.
struct Box <: Target
    h::Float64
    pinf::Bool
end

LogDensityProblems.dimension(::Box) = 1
function LogDensityProblems.logdensity(t::Box, x)
    x[1] > t.h && return t.pinf ? Inf : -Inf
    x[1] < -t.h && return -Inf
    return -LOG2π / 2 - x[1]^2 / 2
end
exact_logz(t::Box) = log(erf(t.h / sqrt(2)))
# Rejection sampling from the truncated standard normal on [−1, 1], 500 draws by 4 chains.
function boxdraws(seed)
    rng = StableRNG(seed)
    x = Float64[]
    while length(x) < 2000
        z = randn(rng)
        abs(z) <= 1 && push!(x, z)
    end
    return reshape(x, 500, 4, 1)
end

# Fixed instances of the conjugate models.
const NN = NormalNormal([1.21, 0.43, 2.05, 1.67, 0.12, 1.38, 0.95, 2.41], 1.3, 0.5, 2.0)
const BB = BetaBinomial(7, 20, 2.0, 3.0)
const GP = GammaPoisson([2, 1, 0, 3, 2, 4, 1, 2, 3, 1, 0, 2], 3.0, 2.0)
const NIG = let
    x = collect(range(-1, 1; length=20))
    y = 0.5 .+ 1.2 .* x .+ 0.3 .* sin.(7 .* x)
    NIGRegression(y, [ones(20) x], [0.0, 0.0], [4.0 0.0; 0.0 4.0], 3.0, 2.0)
end
