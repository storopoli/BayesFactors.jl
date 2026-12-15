using Distributions: Distributions, MvNormal, MvTDist
using Random: Random

# Logdensity as a plain function of a vector.
logq(t, x::Real) = LogDensityProblems.logdensity(t, [x])

# A fixed normal proposal that is deliberately wrong: moment estimates from independent
# draws, the mean moved by `shift` (in units of the estimated scale, spread over all
# coordinates) and the covariance multiplied by `scale²`.
function mismatched(rng, t, n; shift, scale)
    X = sample(rng, t, n)
    m = vec(mean(X; dims=1))
    S = cov(X)
    d = length(m)
    u = fill(1 / sqrt(d), d)
    return NormalProposal(m + shift * (cholesky(Symmetric(S)).L * u), scale^2 * S)
end

@testset "Evidence types" begin
    e = LogEvidence(-3.5, 0.25)
    @test e isa AbstractEvidence
    @test logevidence(e) == -3.5
    @test nse(e) == 0.25
    @test nse(LogEvidence(1)) == 0.0
    @test_throws ArgumentError LogEvidence(0.0, -1.0)
    @test sprint(show, e) == "LogEvidence(-3.5, 0.25)"
    @test occursin("-3.5 ± 0.25 (NSE)", sprint(show, MIME("text/plain"), e))
end

@testset "Reference values" begin
    rng = StableRNG(11)
    # Multivariate t: the hand-written density against Distributions, and in one
    # dimension against quadrature.
    for d in (1, 5, 20)
        t = MvT(randn(rng, d), random_scale(rng, d), 5, 0.0)
        D = MvTDist(5.0, t.μ, Matrix(Symmetric(t.L * t.L')))
        for x in eachrow(sample(rng, t, 3))
            @test LogDensityProblems.logdensity(t, collect(x)) ≈ Distributions.logpdf(D, x)
        end
    end
    t = MvT([0.3], LowerTriangular(fill(1.7, 1, 1)), 5, 0.0)
    @test abs(logquad(x -> logq(t, x); centre=0.3, scale=1.7)) < 1e-12
    # Skew target: normalised by construction; quadrature confirms the density.
    for (ε, δ) in ((0.7, 0.7), (-0.4, 1.3))
        t = Skew([0.2], LowerTriangular(fill(0.8, 1, 1)), ε, δ, 0.0)
        @test abs(logquad(x -> logq(t, x); centre=0.2, scale=0.8)) < 1e-12
    end
    # Conjugate models: closed form against quadrature, or against the identity
    # log p(y) = log q(θ) − log p(θ | y) with the posterior density from Distributions.
    @test exact_logz(NN) ≈ logquad(x -> logq(NN, x)) atol = 1e-12
    @test exact_logz(BB) ≈ logquad(x -> logq(BB, x)) atol = 1e-12
    @test exact_logz(GP) ≈ logquad(x -> logq(GP, x)) atol = 1e-12
    @test exp(exact_logz(Box(1.0, false))) ≈
        Distributions.cdf(Normal(), 1) - Distributions.cdf(Normal(), -1)
    (; mn, Vn, an, bn) = posterior_params(NIG)
    for θ in eachrow(draws(rng, NIG, 3, 1)[:, 1, :])
        β, s = θ[1:(end - 1)], θ[end]
        lpost =
            Distributions.logpdf(MvNormal(mn, exp(s) * Matrix(Vn)), β) +
            Distributions.logpdf(InverseGamma(an, bn), exp(s)) +
            s
        @test LogDensityProblems.logdensity(NIG, collect(θ)) - lpost ≈ exact_logz(NIG) atol =
            1e-10
    end
end

@testset "Analytic targets" begin
    # (family, dimension, NSE cap with the fitted proposal, with the mismatched one)
    cases = (
        (:t, 1, 0.02, 0.03),
        (:t, 5, 0.04, 0.06),
        (:t, 20, 0.06, 0.1),
        (:skew, 1, 0.03, 0.04),
        (:skew, 5, 0.06, 0.08),
        (:skew, 20, 0.12, 0.15),
    )
    for (family, d, cap_fit, cap_fixed) in cases
        @testset "$family, $d dimensions" begin
            rng = StableRNG(100 + d)
            L = random_scale(rng, d)
            t = if family === :t
                MvT(randn(rng, d), L, 5, 3.0)
            else
                Skew(randn(rng, d), L, 0.6, 0.8, -2.0)
            end
            θ = chains(rng, t, 1000, 4)
            e = bridgesampling(rng, t, θ; warn=false)
            @test e.proposal.covariance === :full
            test_accuracy(e, exact_logz(t); cap=cap_fit)
            g = mismatched(rng, t, 4000; shift=0.5, scale=family === :t ? 0.8 : 1.3)
            e = bridgesampling(rng, t, θ; proposal=g, warn=false)
            @test e.proposal.covariance === :fixed
            @test e.nfit == 0
            @test e.ndraws == 4000
            test_accuracy(e, exact_logz(t); cap=cap_fixed)
        end
    end
end

@testset "Conjugate models" begin
    for (name, t, cap, seed) in (
        ("normal-normal", NN, 0.01, 41),
        ("beta-binomial", BB, 0.01, 42),
        ("gamma-Poisson", GP, 0.01, 43),
        ("normal-inverse-gamma regression", NIG, 0.03, 44),
    )
        @testset "$name" begin
            rng = StableRNG(seed)
            e = bridgesampling(rng, t, draws(rng, t, 1000, 4); warn=false)
            test_accuracy(e, exact_logz(t); cap)
            @test isempty(e.flags)
        end
    end
end

@testset "Shift invariance" begin
    t = Skew([0.5, -1.0, 2.0], random_scale(StableRNG(3), 3), 0.5, 0.9, 1.0)
    θ = chains(StableRNG(4), t, 500, 4)
    e0 = bridgesampling(StableRNG(5), t, θ; warn=false)
    for c in (1000.0, -1000.0)
        e = bridgesampling(StableRNG(5), Shifted(t, c), θ; warn=false)
        # Exact up to rounding of numbers near ±1000.
        @test logevidence(e) - logevidence(e0) ≈ c atol = 1e-10
        @test e.l1 ≈ e0.l1 .+ c atol = 1e-10
        @test e.nse ≈ e0.nse rtol = 1e-10
        @test e.overlap ≈ e0.overlap rtol = 1e-10
        @test e.max_weight_share ≈ e0.max_weight_share rtol = 1e-10
        @test e.chain_logevidence .- e0.chain_logevidence ≈ fill(c, 4) atol = 1e-10
        @test e.chain_discrepancy ≈ e0.chain_discrepancy rtol = 1e-8
        @test e.rhat_max == e0.rhat_max
        @test e.ess == e0.ess
        @test e.converged == e0.converged
        @test e.iterations == e0.iterations
        @test e.flags == e0.flags
    end
end

@testset "Unequal N₁ and N₂" begin
    t = MvT([1.0, -1.0], random_scale(StableRNG(6), 2), 5, 0.5)
    θ = chains(StableRNG(7), t, 1000, 4)
    for N2 in (200, 20_000)
        e = bridgesampling(StableRNG(8), t, θ; nproposal=N2, warn=false)
        @test e.nproposal == N2
        @test e.ndraws == 2000
        test_accuracy(e, exact_logz(t); cap=0.03)
    end
end

@testset "ESS weights far from one half" begin
    t = Skew([0.0, 1.0], random_scale(StableRNG(9), 2), 0.5, 0.8, 0.0)
    # Strongly autocorrelated draws: N₁ₑ ≪ N₁, so s₁ is small.
    θ = sample_ar1(StableRNG(10), t, 4000, 4, 0.98)
    e = bridgesampling(StableRNG(11), t, θ; warn=false)
    @test e.s1 < 0.05
    test_accuracy(e, exact_logz(t); cap=0.03)
    # Few proposal draws: s₁ close to 1.
    θ = chains(StableRNG(12), t, 2000, 4)
    e = bridgesampling(StableRNG(13), t, θ; nproposal=100, warn=false)
    @test e.s1 > 0.95
    test_accuracy(e, exact_logz(t); cap=0.05)
    # ess = false uses the number of draws.
    θ = sample_ar1(StableRNG(10), t, 1000, 4, 0.9)
    e = bridgesampling(StableRNG(11), t, θ; ess=false, warn=false)
    @test e.ess == e.ndraws
    @test e.s1 ≈ 0.5
end

@testset "Bisection fallback" begin
    t = MvT([0.0, 0.0, 0.0], random_scale(StableRNG(14), 3), 5, 0.0)
    θ = chains(StableRNG(15), t, 500, 4)
    g = NormalProposal([0.8, -0.5, 0.3], 0.3 * Matrix(1.0I, 3, 3))
    e = bridgesampling(StableRNG(16), t, θ; proposal=g, warn=false)
    @test e.converged && !e.bisection
    @test e.iterations > 3
    for maxiter in (3, 0)
        eb = bridgesampling(StableRNG(16), t, θ; proposal=g, maxiter, warn=false)
        @test eb.bisection
        @test eb.converged
        @test logevidence(eb) ≈ logevidence(e) atol = 1e-8
        @test nse(eb) ≈ nse(e) rtol = 1e-6
    end
end

@testset "Iteration map" begin
    # PLAN.md section 3, step 5: F′(ρ) lies in (−1, 1), so F(ρ) − ρ is strictly decreasing
    # with one root. Checked here in linear space with BigFloat, independently of the
    # log-space code, on the un-centred scale ρ = log r.
    t = MvT([0.0, 0.0, 0.0], random_scale(StableRNG(14), 3), 5, 0.0)
    θ = chains(StableRNG(15), t, 200, 4)
    g = NormalProposal([0.8, -0.5, 0.3], 0.3 * Matrix(1.0I, 3, 3))
    e = bridgesampling(StableRNG(16), t, θ; proposal=g, warn=false)
    q1 = exp.(big.(vec(e.l1)))
    q2 = exp.(big.(e.l2))
    s1 = big(e.s1)
    s2 = 1 - s1
    F(ρ) =
        log(mean(q2 ./ (s1 .* q2 .+ s2 * exp(ρ)))) -
        log(mean(1 ./ (s1 .* q1 .+ s2 * exp(ρ))))
    ρs = big.(range(logevidence(e) - 20, logevidence(e) + 20; length=81))
    Fs = F.(ρs)
    @test all(<(0), diff(Fs .- ρs))
    @test all(x -> abs(x) < 1, diff(Fs) ./ diff(ρs))
    @test Float64(F(big(logevidence(e)))) ≈ logevidence(e) atol = 1e-9
end

@testset "Draw layouts, split and precomputed log densities" begin
    t = Skew([0.3, 0.1], random_scale(StableRNG(17), 2), 0.4, 0.9, 1.5)
    θ = chains(StableRNG(18), t, 1000, 1)
    e3 = bridgesampling(StableRNG(19), t, θ; warn=false)
    e2 = bridgesampling(StableRNG(19), t, θ[:, 1, :]; warn=false)
    @test logevidence(e2) == logevidence(e3)
    @test e2.nchains == 1
    @test isnan(e2.chain_discrepancy)
    lp = [LogDensityProblems.logdensity(t, θ[i, 1, :]) for i in axes(θ, 1)]
    ep = bridgesampling(StableRNG(19), t, θ[:, 1, :]; logdensities=lp, warn=false)
    @test logevidence(ep) == logevidence(e2)
    @test_throws DimensionMismatch bridgesampling(t, θ; logdensities=lp[1:10])
    @test_throws DimensionMismatch bridgesampling(t, θ; logdensities=reshape(lp, :, 1, 1))
    ep = bridgesampling(StableRNG(19), t, θ; logdensities=reshape(lp, :, 1), warn=false)
    @test logevidence(ep) == logevidence(e3)
    # split = false: every draw fits the proposal and enters the estimator.
    e = bridgesampling(StableRNG(19), t, θ; split=false, warn=false)
    @test e.nfit == 1000 && e.ndraws == 1000
    test_accuracy(e, exact_logz(t); cap=0.03)
    # The default RNG method.
    Random.seed!(1)
    @test isfinite(logevidence(bridgesampling(t, θ; warn=false)))
end

@testset "Input errors" begin
    t = Gaussian([0.0, 0.0], LowerTriangular(Matrix(1.0I, 2, 2)), 0.0)
    θ = chains(StableRNG(20), t, 100, 2)
    bad = copy(θ)
    bad[3, 1, 2] = NaN
    @test_throws ArgumentError bridgesampling(t, bad)
    @test_throws ArgumentError bridgesampling(t, randn(StableRNG(1), 10, 2, 2, 1))
    @test_throws DimensionMismatch bridgesampling(t, θ[:, :, 1:1])
    @test_throws DimensionMismatch bridgesampling(
        t, θ; proposal=NormalProposal(zeros(3), Matrix(1.0I, 3, 3))
    )
    # Too few draws per chain for the ESS and the NSE.
    # With split, 18 draws leave 9 per chain for the estimator, 19 leave 10.
    @test_throws ArgumentError bridgesampling(t, θ[1:18, :, :])
    @test bridgesampling(t, θ[1:19, :, :]; warn=false) isa BridgeEstimate
    @test_throws ArgumentError bridgesampling(t, θ[1:9, :, :]; split=false)
    @test bridgesampling(t, θ[1:10, :, :]; split=false, warn=false) isa BridgeEstimate
    # A constant parameter.
    c = copy(θ)
    c[:, :, 2] .= 1.5
    @test_throws ArgumentError bridgesampling(t, c)
    # Constant in the evaluation half only.
    c = copy(θ)
    c[51:end, :, 2] .= 1.5
    @test_throws ArgumentError bridgesampling(t, c)
    @test_throws ArgumentError bridgesampling(t, θ; tol=-1.0)
    @test_throws ArgumentError bridgesampling(t, θ; maxiter=-1)
    @test_throws ArgumentError bridgesampling(t, θ; nproposal=1)
    # Not a LogDensityProblems log density.
    @test_throws ArgumentError bridgesampling(x -> -sum(abs2, x), θ)
    # Non-finite log densities.
    nanpost = Shifted(t, NaN)
    @test_throws ArgumentError bridgesampling(nanpost, θ)
    lp = zeros(100, 2)
    lp[5, 2] = -Inf
    @test_throws ArgumentError bridgesampling(t, θ; logdensities=lp)
    lp[5, 2] = Inf
    @test_throws ArgumentError bridgesampling(t, θ; logdensities=lp)
    # +Inf at a proposal draw is an error; the box below is -Inf outside, +Inf in a
    # corner that only proposal draws reach.
    @test_throws ArgumentError bridgesampling(StableRNG(1), Box(1.0, true), boxdraws(1))
    # Fixed proposals must be valid.
    @test_throws ArgumentError NormalProposal([0.0, 0.0], [1.0 2.0; 2.0 1.0])
    @test_throws ArgumentError NormalProposal([0.0, 0.0], [1.0 0.5; 0.4 1.0])
    @test_throws DimensionMismatch NormalProposal([0.0, 0.0], Matrix(1.0I, 3, 3))
    @test_throws ArgumentError NormalProposal([0.0, NaN], Matrix(1.0I, 2, 2))
    @test_throws ArgumentError NormalProposal(; condlimit=1.0)
    @test_throws ArgumentError mean(NormalProposal())
end

@testset "-Inf at proposal draws" begin
    # A standard normal truncated to [−1, 1]: -Inf outside the interval is valid.
    t = Box(1.0, false)
    θ = boxdraws(2)
    e = bridgesampling(StableRNG(21), t, θ; warn=false)
    @test any(==(-Inf), e.l2)
    test_accuracy(e, exact_logz(t); cap=0.02)
    # All proposal draws outside: a failed estimate.
    g = NormalProposal([10.0], fill(0.01, 1, 1))
    e = @test_logs (:warn, r"failed") bridgesampling(StableRNG(21), t, θ; proposal=g)
    @test isnan(logevidence(e)) && isnan(nse(e))
    @test e.failure isa String
    @test e.flags == [:failed]
    @test occursin("failed", sprint(show, MIME("text/plain"), e))
end

@testset "Constant bridge terms" begin
    # The proposal is the target, written so that l = log q − log g is exactly 0 at every
    # draw: both variance terms are exactly 0, without an ESS call on constant terms.
    t = Gaussian([0.0, 0.0], LowerTriangular(Matrix(1.0I, 2, 2)), 0.0)
    g = NormalProposal([0.0, 0.0], Matrix(1.0I, 2, 2))
    e = bridgesampling(StableRNG(23), t, chains(StableRNG(22), t, 200, 2); proposal=g)
    @test all(iszero, e.l1) && all(iszero, e.l2)
    @test logevidence(e) == 0.0
    @test nse(e) === 0.0
    @test e.converged
    @test isempty(e.flags)
end

@testset "Proposal" begin
    rng = StableRNG(24)
    # Sampling and log density against Distributions.
    μ = [1.0, -2.0, 0.5]
    Σ = [2.0 0.3 0.1; 0.3 1.0 -0.2; 0.1 -0.2 0.5]
    g = NormalProposal(μ, Σ)
    @test mean(g) == μ
    @test cov(g) ≈ Σ
    X = BayesFactors._rand(rng, g, 3)
    @test BayesFactors._logpdf(g, X) ≈
        [Distributions.logpdf(MvNormal(μ, Σ), x) for x in eachcol(X)]
    X = BayesFactors._rand(rng, g, 100_000)
    @test vec(mean(X; dims=2)) ≈ μ atol = 0.02
    @test cov(X; dims=2) ≈ Σ atol = 0.03
    # Full covariance.
    t = Gaussian(μ, cholesky(Σ).L, 0.0)
    e = bridgesampling(rng, t, chains(rng, t, 500, 4); warn=false)
    @test e.proposal.covariance === :full
    @test e.proposal.ridge == 0
    @test e.proposal.cond < 10
    @test e.nfit == 1000
    # Ridge: two parameters with correlation 1 − 1e-12.
    ρ = 1 - 1e-12
    t = Gaussian([0.0, 0.0], cholesky([1.0 ρ; ρ 1.0]).L, 0.0)
    θ = chains(rng, t, 1000, 4)
    e = bridgesampling(rng, t, θ; warn=false)
    @test e.proposal.covariance === :ridge
    @test e.proposal.cond > e.proposal.condlimit
    @test e.proposal.ridge > 0
    test_accuracy(e, exact_logz(t); cap=0.05)
    # A looser limit accepts the same draws as they are.
    e = bridgesampling(rng, t, θ; proposal=NormalProposal(; condlimit=1e15), warn=false)
    @test e.proposal.covariance === :full
    # Diagonal: no more fitting draws than parameters.
    t = Gaussian(zeros(20), LowerTriangular(Matrix(1.0I, 20, 20)), 0.0)
    e = bridgesampling(rng, t, chains(rng, t, 30, 1); warn=false)
    @test e.nfit == 15
    @test e.proposal.covariance === :diagonal
    @test sprint(show, e.proposal) == "NormalProposal(20 parameters, diagonal)"
    @test occursin("unfitted", sprint(show, NormalProposal()))
end

@testset "show" begin
    t = MvT([0.0, 1.0], random_scale(StableRNG(25), 2), 5, -146.0)
    e = bridgesampling(StableRNG(26), t, chains(StableRNG(27), t, 1000, 4); warn=false)
    s = sprint(show, MIME("text/plain"), e)
    @test startswith(s, "BridgeEstimate\n  log evidence: -146.")
    @test occursin("(NSE)", s)
    @test occursin("2000 posterior draws (ESS ", s)
    @test occursin("in 4 chains, 2000 proposal draws, 2 parameters", s)
    @test occursin("converged in", s)
    @test occursin("estimated overlap", s)
    @test !occursin("flags", s)
    @test startswith(sprint(show, e), "BridgeEstimate(")
end
