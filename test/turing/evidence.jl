# End to end: NUTS chains of conjugate models, against their exact log evidence. The models
# and closed forms are those of the milestone 2 spike; the regression is the core tests'.

# Beta-binomial: p ~ Beta(a, b), y ~ Binomial(n, p).
# `check_args = false`: with ForwardDiff, a linked p that saturates to 1.0 is a Dual for
# which `p <= one(p)` is false, and the argument check throws during NUTS. The density is
# unchanged.
@model function betabinomial(y, n, a, b)
    p ~ Beta(a, b)
    return y ~ Binomial(n, p; check_args=false)
end
const BB = (; y=7, n=20, a=2.0, b=3.0)
function exact_bb(d)
    return loggamma(d.n + 1) - loggamma(d.y + 1) - loggamma(d.n - d.y + 1) +
           logbeta(d.a + d.y, d.b + d.n - d.y) - logbeta(d.a, d.b)
end

# Gamma-Poisson: λ ~ Gamma(α, θ) (shape, scale), y_i ~ Poisson(λ).
@model function gammapoisson(y, α, θ)
    λ ~ Gamma(α, θ)
    for i in eachindex(y)
        y[i] ~ Poisson(λ)
    end
end
const GP = (; y=[2, 1, 0, 3, 2, 4, 1, 2, 3, 1, 0, 2], α=3.0, θ=0.5)
function exact_gp(d)
    β = 1 / d.θ
    n = length(d.y)
    S = sum(d.y)
    return -sum(loggamma.(d.y .+ 1)) + d.α * log(β) - loggamma(d.α) + loggamma(d.α + S) -
           (d.α + S) * log(β + n)
end

# Normal with unknown mean and variance: σ² ~ InverseGamma(a0, b0) (shape, scale),
# μ | σ² ~ Normal(m0, √(σ²/κ0)), y_i ~ Normal(μ, √σ²).
@model function normalinvgamma(y, m0, κ0, a0, b0)
    σ² ~ InverseGamma(a0, b0)
    μ ~ Normal(m0, sqrt(σ² / κ0))
    for i in eachindex(y)
        y[i] ~ Normal(μ, sqrt(σ²))
    end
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

# Normal-inverse-gamma regression: σ² ~ InverseGamma(a0, b0), β | σ² ~ MvNormal(m0, σ² V0),
# y ~ MvNormal(X β, σ² I).
@model function regression(y, X, m0, V0, a0, b0)
    σ² ~ InverseGamma(a0, b0)
    β ~ MvNormal(m0, σ² * V0)
    return y ~ MvNormal(X * β, σ² * I)
end
const REG = let rng = StableRNG(41)
    n = 30
    X = hcat(ones(n), randn(rng, n), randn(rng, n))
    y = X * [0.5, -1.0, 0.3] + 0.7 * randn(rng, n)
    (; y, X, m0=zeros(3), V0=Matrix(4.0I, 3, 3), a0=2.0, b0=1.0)
end
function exact_reg(d)
    P0 = inv(d.V0)
    Pn = P0 + d.X' * d.X
    Vn = Symmetric(inv(Pn))
    mn = Vn * (P0 * d.m0 + d.X' * d.y)
    n = length(d.y)
    an = d.a0 + n / 2
    bn = d.b0 + (d.y' * d.y + d.m0' * P0 * d.m0 - mn' * Pn * mn) / 2
    return -n / 2 * log(2π) + (logdet(Vn) - logdet(d.V0)) / 2 + d.a0 * log(d.b0) -
           an * log(bn) + loggamma(an) - loggamma(d.a0)
end

@testset "Evidence from NUTS chains" begin
    cases = [
        ("beta-binomial", betabinomial(BB...), exact_bb(BB), 1),
        ("gamma-Poisson", gammapoisson(GP...), exact_gp(GP), 2),
        ("normal-inverse-gamma", normalinvgamma(NIG...), exact_nig(NIG), 3),
        ("regression", regression(REG...), exact_reg(REG), 4),
    ]
    for (name, model, exact, seed) in cases
        @testset "$name" begin
            rng = StableRNG(seed)
            chain = sample(rng, model, NUTS(), MCMCSerial(), 2_000, 4)
            @test chain isa VNChain
            e = bridgesampling(rng, model, chain)
            test_accuracy(e, exact; cap=0.02)
            @test isempty(e.flags)
            @test e.ndraws == 4 * 1_000
        end
    end

    @testset "Draws match the chain through the inverse link" begin
        # Criterion 3 of the spike, on a model with a constrained scalar (σ²) and an
        # unconstrained vector (β): each row of θ maps back to the stored draw.
        model = regression(REG...)
        chain = sample(StableRNG(7), model, NUTS(), 200)
        ex = extract(model, chain)
        β = parent(chain[@varname(β)])
        σ² = parent(chain[@varname(σ²)])
        for i in 1:200
            @test ex.θ[i, 1, 1] ≈ log(σ²[i]) rtol = 1e-12
            @test ex.θ[i, 1, 2:4] ≈ β[i] rtol = 1e-12
        end
    end
end

# The end-to-end example in PLAN.md section 2, as written. The Turing models page of the
# manual (docs/src/turing.md) shows this code and its output: keep the two identical.
@model function null(y)
    σ ~ Exponential(1)
    for i in eachindex(y)
        y[i] ~ Normal(0, σ)
    end
end
@model function alt(y)
    μ ~ Normal(0, 1)
    σ ~ Exponential(1)
    for i in eachindex(y)
        y[i] ~ Normal(μ, σ)
    end
end

# The log evidence of each README model by quadrature over u = log σ, written without the
# package. Null: y_i ~ Normal(0, σ). Alternative: with μ ~ Normal(0, 1) integrated out,
# y ~ MvNormal(0, σ²I + 11ᵀ), whose determinant is σ^(2(n−1)) (σ² + n) and whose quadratic
# form is Σ(y_i − ȳ)²/σ² + nȳ²/(σ² + n). The prior density e^(−σ) and the Jacobian σ
# complete the integrand, which is smooth and decays fast at both ends, so the trapezoidal
# rule with step h is accurate far below the Monte Carlo error.
function readme_logevidence(y, alternative; h=1e-3)
    n = length(y)
    ȳ = mean(y)
    ss = sum(abs2, y .- ȳ)
    function logf(u)
        σ² = exp(2u)
        ll = if alternative
            -n / 2 * log(2π) - (n - 1) * u - log(σ² + n) / 2 -
            (ss / σ² + n * ȳ^2 / (σ² + n)) / 2
        else
            -n / 2 * log(2π) - n * u - sum(abs2, y) / (2σ²)
        end
        return ll - exp(u) + u
    end
    return logsumexp(logf.(-10:h:5)) + log(h)
end

@testset "README example" begin
    rng = StableRNG(1)
    y = 0.4 .+ randn(rng, 30)
    chain0 = sample(rng, null(y), NUTS(), MCMCThreads(), 2_000, 4)
    chain1 = sample(rng, alt(y), NUTS(), MCMCThreads(), 2_000, 4)

    e0 = bridgesampling(rng, null(y), chain0)
    e1 = bridgesampling(rng, alt(y), chain1)
    for e in (e0, e1)
        @test isfinite(logevidence(e))
        @test isempty(e.flags)
        @test nse(e) < 0.02
    end

    # Each evidence against quadrature, and the direction of the Bayes factor: these
    # data favour the null, as the manual says.
    ref0 = readme_logevidence(y, false)
    ref1 = readme_logevidence(y, true)
    for (r, alternative) in ((ref0, false), (ref1, true))
        @test abs(r - readme_logevidence(y, alternative; h=2e-3)) < 1e-10
    end
    test_accuracy(e0, ref0; cap=0.02)
    test_accuracy(e1, ref1; cap=0.02)
    @test ref1 < ref0

    bf = bayesfactor(e1, e0)
    @test logbf(bf) == logevidence(e1) - logevidence(e0)
    @test nse(bf) ≈ hypot(nse(e1), nse(e0))
    @test nse(bf) < 0.03
    @test logbf(bf) < 0
    @test abs(logbf(bf) - (ref1 - ref0)) <= 5 * nse(bf) + 0.01
    p = posterior_probabilities((; alt=e1, null=e0))
    @test p[:alt] + p[:null] ≈ 1
    @test p[:alt] ≈ 1 / (1 + exp(-logbf(bf)))
    @test all(<(0.01), values(p.nse))

    # Savage-Dickey on the same chain estimates the same Bayes factor: the null model is
    # the alternative with μ fixed at 0, and σ has the same prior in both.
    sd = savagedickey(Array(chain1[@varname(μ)]), Normal(0, 1), 0.0)
    @test isempty(sd.flags)
    @test nse(sd) < 0.1
    @test abs(logbf(sd) - logbf(bf)) <= 5 * hypot(nse(sd), nse(bf))
end
