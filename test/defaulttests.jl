# Default tests: t, proportion and correlation. References: R's BayesFactor package
# (fixtures), BigFloat evaluations written independently of the package's Float64 code,
# closed forms, and bridge sampling of the two t-test models.

using Distributions: Cauchy, InverseGamma, logpdf
using QuadGK: quadgk
using SpecialFunctions: logbeta, loggamma
using TOML: TOML

const FIXTURES = TOML.parsefile(joinpath(@__DIR__, "fixtures", "bayesfactor_r.toml"))

# ---------------------------------------------------------------------------------------
# BigFloat references. Each locates the peaks of its own integrand on a grid; none calls
# the package.

# JZS t-test: Rouder et al. (2009) eq. 1 with scale r, integrated over g itself.
function jzs_reference(t, N, ν, r)
    setprecision(BigFloat, 128) do
        t, N, ν, r = big(t), big(N), big(ν), big(r)
        function logf(g)
            A = 1 + N * g * r^2
            return -log(A) / 2 - (ν + 1) / 2 * log1p(t^2 / (A * ν)) - log(2 * big(π)) / 2 -
                   3 * log(g) / 2 - 1 / (2g) + (ν + 1) / 2 * log1p(t^2 / ν)
        end
        gs = [big(10.0)^(k / 20) for k in -160:480]
        lv = logf.(gs)
        M = maximum(lv)
        peaks = [gs[i] for i in 2:(length(gs) - 1) if lv[i] >= max(lv[i - 1], lv[i + 1])]
        near = [p * big(10.0)^(d / 20) for p in peaks for d in (-4, -2, -1, 1, 2, 4)]
        decades = [big(10.0)^k for k in -8:24]
        pts = sort(unique(vcat(big(0.0), decades, peaks, near, big(Inf))))
        I, _ = quadgk(g -> g == 0 ? big(0.0) : exp(logf(g) - M), pts...; rtol=big(10.0)^-20)
        return Float64(M + log(I))
    end
end

# Proportion test: the likelihood ratio times the logistic prior, integrated over the
# log-odds λ.
function proportion_reference(y, n, p0, r)
    setprecision(BigFloat, 128) do
        p0, r = big(p0), big(r)
        μ = log(p0 / (1 - p0))
        function logf(λ)
            z = (λ - μ) / r
            ly = y == 0 ? big(0.0) : y * (-log1p(exp(-λ)) - log(p0))
            lk = n == y ? big(0.0) : (n - y) * (-log1p(exp(λ)) - log1p(-p0))
            return ly + lk - z - 2 * log1p(exp(-z)) - log(r)
        end
        coarse = range(big(-60.0), big(60.0); length=2401)
        m = coarse[argmax(logf.(coarse))]
        fine = range(m - big(0.05), m + big(0.05); length=201)
        lv = logf.(fine)
        M, m = maximum(lv), fine[argmax(lv)]
        w = 1 / sqrt(big(n) / 4 + 1 / r^2)
        pts = vcat(big(-Inf), [m + w * d for d in -40:2:40], big(Inf))
        I, _ = quadgk(λ -> exp(logf(λ) - M), pts...; rtol=big(10.0)^-20)
        return Float64(M + log(I))
    end
end

# Correlation test: Ly et al. (2016) eq. 27 with the hypergeometric series summed directly.
function correlation_reference(r, n, κ)
    setprecision(BigFloat, 128) do
        κ, z = big(κ), big(r)^2
        a = (big(n) - 1) / 2
        c = (big(n) + 2 / κ) / 2
        logC =
            (1 - 2 / κ) * log(big(2.0)) + log(big(π)) / 2 -
            (2 * loggamma(1 / κ) - loggamma(2 / κ)) + loggamma(c - big(0.5)) - loggamma(c)
        s, term, j = big(1.0), big(1.0), 0
        while true
            term *= (a + j)^2 / ((c + j) * (j + 1)) * z
            s += term
            j += 1
            (term < s * big(10.0)^-30 && (a + j)^2 * z < (c + j) * (j + 1)) && break
        end
        return Float64(logC + log(s))
    end
end

# The correlation Bayes factor from first principles, in Float64: the stretched beta prior
# integrated against the ρ-dependence of the exact sampling density of r,
# (1 − ρ²)^((n−1)/2) ∫₀^∞ (cosh w − ρr)^(−(n−1)) dw.
function fisher_logbf(r, n, κ)
    J(x) = quadgk(w -> (cosh(w) - x)^(-(n - 1)), 0.0, Inf; rtol=1e-13)[1]
    a = 1 / κ
    prior(ρ) = exp((a - 1) * log1p(-ρ^2) - (2a - 1) * log(2) - logbeta(a, a))
    f(ρ) = prior(ρ) * (1 - ρ^2)^((n - 1) / 2) * J(ρ * r)
    return log(quadgk(f, -1.0, 0.0, 1.0; rtol=1e-11)[1] / J(0.0))
end

# N and ν of the t-test.
jzs_sizes(n1, n2) = n2 == 0 ? (n1, n1 - 1) : (n1 * n2 / (n1 + n2), n1 + n2 - 2)

# The Julia result for a fixture.
function fixture_bf(table, f)
    if table == "ttest"
        f["source"] == "ttest.tstat" &&
            return ttestbf(; t=f["t"], n1=f["n1"], n2=f["n2"], rscale=f["rscale"])
        f["kind"] == "one-sample" && return ttestbf(f["x"]; μ0=f["mu"], rscale=f["rscale"])
        return ttestbf(f["x"], f["y"]; paired=f["kind"] == "paired", rscale=f["rscale"])
    elseif table == "proportion"
        return proportionbf(f["y"], f["n"]; p0=f["p0"], rscale=f["rscale"])
    end
    haskey(f, "x") && return correlationbf(f["x"], f["y"]; rscale=f["rscale"])
    return correlationbf(; r=f["r"], n=f["n"], rscale=f["rscale"])
end

# The BigFloat reference for a fixture given by its summary statistics.
function fixture_reference(table, f)
    if table == "ttest"
        return jzs_reference(f["t"], jzs_sizes(f["n1"], f["n2"])..., f["rscale"])
    end
    return correlation_reference(f["r"], f["n"], f["rscale"])
end

# Ids of fixtures with a malformed status, or a target that is not finite.
function malformed_fixtures()
    bad = String[]
    for table in ("ttest", "proportion", "correlation"), f in FIXTURES[table]
        ok = if f["status"] == "ok"
            isfinite(f["logbf"])
        else
            f["status"] == "failure" && !haskey(f, "logbf") && !isempty(f["r_said"])
        end
        ok || push!(bad, f["id"])
    end
    return bad
end

# The number of valid, unflagged fixtures in `table`, and the ids of those where Julia and
# R differ by more than 1e-6.
function disagreements(table)
    n, bad = 0, String[]
    for f in FIXTURES[table]
        (f["status"] == "ok" && !get(f, "flagged", false)) || continue
        n += 1
        l = logbf(fixture_bf(table, f))
        if !(abs(l - f["logbf"]) <= 1e-6)
            @info "fixture disagrees with R" table f["id"] l f["logbf"]
            push!(bad, f["id"])
        end
    end
    return n, bad
end

# The number of fixtures in `table` where R failed, and the ids of those where Julia and
# the BigFloat reference differ by more than 1e-10.
function failures_against_bigfloat(table)
    n, bad = 0, String[]
    for f in FIXTURES[table]
        f["status"] == "failure" || continue
        n += 1
        l, ref = logbf(fixture_bf(table, f)), fixture_reference(table, f)
        if !(abs(l - ref) <= 1e-10)
            @info "fixture disagrees with the BigFloat reference" table f["id"] l ref
            push!(bad, f["id"])
        end
    end
    return n, bad
end

# ---------------------------------------------------------------------------------------
# The two models of the one-sample JZS t-test, on the unconstrained scale.
#
# Both put the Jeffreys prior p(σ²) = 1/σ² on the variance. It is improper, so neither
# evidence is a normalised marginal likelihood: each is the integral of likelihood times
# 1/σ², which is finite once there are two observations. The arbitrary constant of an
# improper prior cancels in the ratio only if both models use the same one; here both use
# exactly 1/σ² with no constant, and the remaining priors (the Cauchy prior on δ) are
# proper, so the ratio of the two integrals is the JZS Bayes factor. With s = log σ² the
# prior 1/σ² times the Jacobian σ² is 1, so neither log density has a prior term in s.

# One type for both models, so that bridge sampling is compiled once. M₀ (`alt = false`):
# yᵢ ~ N(0, σ²), θ = (s,). M₁ (`alt = true`): yᵢ ~ N(δσ, σ²) with δ ~ Cauchy(0, r),
# θ = (δ, s).
struct JZSModel <: Target
    y::Vector{Float64}
    r::Float64
    alt::Bool
end
LogDensityProblems.dimension(m::JZSModel) = m.alt ? 2 : 1
function LogDensityProblems.logdensity(m::JZSModel, θ)
    δ, s = m.alt ? (θ[1], θ[2]) : (0.0, θ[1])
    μ = δ * exp(s / 2)
    prior = m.alt ? logpdf(Cauchy(0, m.r), δ) : 0.0
    return prior - length(m.y) / 2 * (LOG2π + s) - sum(yi -> (yi - μ)^2, m.y) / (2 * exp(s))
end
# M₀ is conjugate: σ² | y ~ InvGamma(n/2, Σy²/2), and its evidence is known.
function exact_logz(m::JZSModel)
    m.alt && error("no closed form")
    n = length(m.y)
    return -n / 2 * LOG2π + loggamma(n / 2) - n / 2 * log(sum(abs2, m.y) / 2)
end
# Independent posterior draws. For M₁ through the g-mixture: δ | g ~ N(0, r²g),
# g ~ InvGamma(1/2, 1/2). Given g, with v = r²g, μ | σ² ~ N(0, σ²v) is conjugate:
# σ² | g, y ~ InvGamma(n/2, B/2) with B = Σy² − (Σy)²v/(1 + nv), and
# μ | σ², g, y ~ N(Σy/(n + 1/v), σ²/(n + 1/v)). g | y ∝ (1 + nv)^(−1/2) B^(−n/2) p(g) is
# drawn exactly by rejection from its prior; the bound is the maximum over a fine grid in
# log g plus a margin far above the grid's error.
function draws(rng, m::JZSModel, ndraws, k)
    n, S1, S2 = length(m.y), sum(m.y), sum(abs2, m.y)
    if !m.alt
        post = InverseGamma(n / 2, S2 / 2)
        return reshape(log.(rand(rng, post, ndraws * k)), ndraws, k, 1)
    end
    B(v) = S2 - S1^2 * v / (1 + n * v)
    logL(g) = -log1p(n * m.r^2 * g) / 2 - n / 2 * log(B(m.r^2 * g))
    bound = maximum(u -> logL(exp(u)), -20:0.001:30) + 1e-3
    prior = InverseGamma(1 / 2, 1 / 2)
    θ = Array{Float64}(undef, ndraws, k, 2)
    for j in 1:k, i in 1:ndraws
        g = rand(rng, prior)
        while log(rand(rng)) >= logL(g) - bound
            g = rand(rng, prior)
        end
        v = m.r^2 * g
        σ² = rand(rng, InverseGamma(n / 2, B(v) / 2))
        μ = S1 / (n + 1 / v) + sqrt(σ² / (n + 1 / v)) * randn(rng)
        θ[i, j, 1] = μ / sqrt(σ²)
        θ[i, j, 2] = log(σ²)
    end
    return θ
end

const TDATA = [
    0.62,
    1.31,
    -0.24,
    0.95,
    1.57,
    0.08,
    0.71,
    -0.53,
    1.12,
    0.44,
    0.29,
    1.83,
    -0.11,
    0.66,
    0.98,
    0.35,
    -0.42,
    1.21,
    0.57,
    0.14,
]

@testset "Default tests" begin
    @testset "Fixture file" begin
        @test startswith(FIXTURES["r_version"], "R version")
        @test !isempty(FIXTURES["bayesfactor_version"])
        @test occursin(r"^\d{4}-\d{2}-\d{2}$", FIXTURES["date"])
        # Non-finite values from R never become targets.
        @test isempty(malformed_fixtures())
        kind(f) =
            if haskey(f, "kind")
                f["kind"]
            elseif f["n2"] == 0
                "tstat one"
            else
                "tstat two"
            end
        @test Set(kind.(FIXTURES["ttest"])) ==
            Set(["one-sample", "paired", "two-sample", "tstat one", "tstat two"])
    end

    @testset "Agreement with R" begin
        for table in ("ttest", "proportion", "correlation")
            n, bad = disagreements(table)
            @test n > 0
            @test isempty(bad)
        end
    end

    @testset "Textbook data sets" begin
        # Data sets from R's datasets package and the examples of the BayesFactor manual
        # and vignette, with the data recorded in the fixture file. They are also among the
        # fixtures above; here each goes through the data-level call explicitly.
        textbook(table) = [f for f in FIXTURES[table] if haskey(f, "dataset")]
        tt, pr, co = textbook("ttest"), textbook("proportion"), textbook("correlation")
        @test (length(tt), length(pr), length(co)) == (15, 2, 2)
        @test all(f -> f["status"] == "ok" && !get(f, "flagged", false), [tt; pr; co])
        @test Set(f["dataset"] for f in [tt; co]) == Set([
            "datasets::sleep",
            "datasets::ToothGrowth",
            "datasets::chickwts",
            "datasets::iris",
            "datasets::mtcars",
        ])
        function textbook_bf(f)
            if haskey(f, "kind")
                r = f["rscale"]
                f["kind"] == "paired" &&
                    return ttestbf(f["x"], f["y"]; paired=true, rscale=r)
                f["kind"] == "two-sample" && return ttestbf(f["x"], f["y"]; rscale=r)
                return ttestbf(f["x"]; μ0=f["mu"], rscale=r)
            elseif haskey(f, "p0")
                return proportionbf(f["y"], f["n"]; p0=f["p0"], rscale=f["rscale"])
            end
            return correlationbf(f["x"], f["y"]; rscale=f["rscale"])
        end
        for f in [tt; pr; co]
            l = logbf(textbook_bf(f))
            ok = abs(l - f["logbf"]) <= 1e-6
            ok || @info "textbook fixture disagrees with R" f["id"] l f["logbf"]
            @test ok
        end
        # The example in R's ?ttestBF: the paired test on sleep, BF 17.26 at the default
        # scale, the same as the one-sample test on the differences.
        byid = Dict(f["id"] => f for f in tt)
        paired = logbf(textbook_bf(byid["textbook sleep paired rscale=medium"]))
        diffs = logbf(textbook_bf(byid["textbook sleep differences rscale=medium"]))
        @test round(exp(paired); sigdigits=4) == 17.26
        @test paired ≈ diffs atol = 1e-12
    end

    @testset "Flagged fixtures" begin
        # R is wrong here: Julia agrees with the BigFloat reference recorded with the flag,
        # and R does not.
        flagged = [f for f in FIXTURES["ttest"] if get(f, "flagged", false)]
        @test !isempty(flagged)
        @test all(f -> !isempty(f["flag_reason"]), flagged)
        @test all(f -> abs(f["logbf"] - f["reference_logbf"]) > 1e-6, flagged)
        @test isempty([
            f["id"] for f in flagged if
            !(abs(logbf(fixture_bf("ttest", f)) - f["reference_logbf"]) <= 1e-10)
        ])
        # The recorded references, recomputed: a bimodal integrand, large t with large n,
        # and a small effect with n = 1e5.
        for id in (
            "tstat t=300 n1=10 n2=0 rscale=0.7071",
            "tstat t=40 n1=10000 n2=0 rscale=1.414",
            "tstat t=3 n1=100000 n2=0 rscale=0.7071",
        )
            f = only(g for g in flagged if g["id"] == id)
            @test abs(fixture_reference("ttest", f) - f["reference_logbf"]) <= 1e-12
        end
    end

    @testset "Where R failed" begin
        for table in ("ttest", "correlation")
            n, bad = failures_against_bigfloat(table)
            @test n > 0
            @test isempty(bad)
        end
        @test all(f -> f["status"] == "ok", FIXTURES["proportion"])
    end

    @testset "BigFloat references" begin
        # (t, n1, n2, rscale): a bimodal integrand (t = 300, n = 10), a Bayes factor beyond
        # the Float64 range, two-sample.
        for (t, n1, n2, r) in (
            (2.5, 20, 0, √2 / 2),
            (300.0, 10, 0, √2 / 2),
            (40.0, 5000, 0, √2 / 2),
            (1.5, 3, 5, 1.0),
            (0.0, 2, 0, 0.3),
        )
            bf = ttestbf(; t, n1, n2, rscale=r)
            ref = jzs_reference(t, jzs_sizes(n1, n2)..., r)
            @test abs(logbf(bf) - ref) <= 1e-10
            @test abs(logbf(bf) - ref) <= bf.abserr
        end
        for (y, n, p0, r) in (
            (7, 20, 0.5, 0.5),
            (9000, 10000, 0.5, 0.5),
            (0, 50, 0.3, 1.0),
            (40, 40, 0.9, 0.2),
            (3, 10, 0.01, √2 / 2),
        )
            bf = proportionbf(y, n; p0, rscale=r)
            ref = proportion_reference(y, n, p0, r)
            @test abs(logbf(bf) - ref) <= 1e-10
            @test abs(logbf(bf) - ref) <= bf.abserr
        end
        for (r, n, κ) in
            ((0.5, 20, 1 / 3), (0.99, 2000, 1 / 3), (-0.3, 5, 1.0), (0.95, 500, √3 / 3))
            bf = correlationbf(; r, n, rscale=κ)
            ref = correlation_reference(r, n, κ)
            @test abs(logbf(bf) - ref) <= 1e-10
            @test abs(logbf(bf) - ref) <= bf.abserr
        end
    end

    @testset "Closed forms" begin
        # p0 = 1/2, rscale = 1: p is uniform under the alternative, so the marginal
        # likelihood is 1/(n + 1) and BF₁₀ = 2ⁿ / ((n + 1) binomial(n, y)) = 2ⁿ B(y + 1,
        # n − y + 1).
        for (y, n) in
            ((0, 1), (1, 1), (3, 10), (0, 10), (10, 10), (500, 1000), (9000, 10000))
            exact = n * log(2.0) + logbeta(y + 1.0, n - y + 1.0)
            @test abs(logbf(proportionbf(y, n; p0=0.5, rscale=1)) - exact) <= 1e-10
        end
        # |r| = 1 with n < 2/κ + 2: ₂F₁(a, a; c; 1) = Γ(c)Γ(c − 2a)/Γ(c − a)².
        for (n, κ) in ((3, 1 / 3), (5, 1 / 3), (3, 1.0), (10, 0.2))
            a, c = (n - 1) / 2, (n + 2 / κ) / 2
            exact =
                (1 - 2 / κ) * log(2.0) + logbeta(c - 0.5, 0.5) - logbeta(1 / κ, 1 / κ) +
                loggamma(c) +
                loggamma(c - 2a) - 2 * loggamma(c - a)
            @test abs(logbf(correlationbf(; r=1.0, n, rscale=κ)) - exact) <= 1e-10
            @test logbf(correlationbf(; r=-1.0, n, rscale=κ)) ==
                logbf(correlationbf(; r=1.0, n, rscale=κ))
            # The limit is continuous.
            @test abs(logbf(correlationbf(; r=1 - 1e-12, n, rscale=κ)) - exact) <= 1e-3
        end
        # At n = 2/κ + 2 the series has a logarithmic singularity at r² = 1.
        @test logbf(correlationbf(; r=1.0, n=4, rscale=1)) == Inf
        @test isfinite(logbf(correlationbf(; r=1 - 1e-12, n=4, rscale=1)))
    end

    @testset "Eq. 27 against the density of r" begin
        # Ly et al. (2016) eq. 27 against first principles, `fisher_logbf` above.
        for (r, n, κ) in ((0.3, 5, 1 / 3), (-0.6, 10, 1.0), (0.8, 20, √3 / 3))
            @test abs(logbf(correlationbf(; r, n, rscale=κ)) - fisher_logbf(r, n, κ)) <=
                1e-9
        end
    end

    @testset "Consistency" begin
        x = [0.3, 1.2, -0.4, 0.8, 1.5, 0.2, 0.9, -0.1]
        y = [1.1, 0.4, 2.0, 0.7, 1.9, 1.3, 0.5, 2.2, 0.8, 1.0, 1.6]
        n, m = length(x), length(y)
        # Data methods against the summary-statistic method.
        t1 = mean(x) / (std(x) / sqrt(n))
        @test logbf(ttestbf(x)) ≈ logbf(ttestbf(; t=t1, n1=n)) atol = 1e-12
        t2 = (mean(x) - 0.5) / (std(x) / sqrt(n))
        @test logbf(ttestbf(x; μ0=0.5)) ≈ logbf(ttestbf(; t=t2, n1=n)) atol = 1e-12
        @test logbf(ttestbf(x; μ0=0.5)) ≈ logbf(ttestbf(x .- 0.5)) atol = 1e-12
        sp = sqrt(((n - 1) * var(x) + (m - 1) * var(y)) / (n + m - 2))
        t3 = (mean(x) - mean(y)) / (sp * sqrt(1 / n + 1 / m))
        @test logbf(ttestbf(x, y)) ≈ logbf(ttestbf(; t=t3, n1=n, n2=m)) atol = 1e-12
        # Paired against one-sample on the differences.
        yp = y[1:n]
        @test logbf(ttestbf(x, yp; paired=true)) ≈ logbf(ttestbf(x .- yp)) atol = 1e-12
        # Symmetry in the sign of t, swapping the samples, and n1 with n2.
        for (t, n1, n2) in ((2.5, 20, 0), (1.1, 7, 12), (40.0, 5000, 0))
            @test logbf(ttestbf(; t=-t, n1, n2)) == logbf(ttestbf(; t, n1, n2))
        end
        @test logbf(ttestbf(; t=1.1, n1=7, n2=12)) == logbf(ttestbf(; t=1.1, n1=12, n2=7))
        @test logbf(ttestbf(x, y)) ≈ logbf(ttestbf(y, x)) atol = 1e-12
        @test logbf(ttestbf(; t=-Inf, n1=5)) == Inf
        # Correlation: data against summary, sign of r, and swapping x and y.
        xc, yc = x, y[1:n]
        rc = Statistics.cor(xc, yc)
        @test logbf(correlationbf(xc, yc)) ≈ logbf(correlationbf(; r=rc, n)) atol = 1e-12
        @test logbf(correlationbf(yc, xc)) ≈ logbf(correlationbf(xc, yc)) atol = 1e-12
        @test logbf(correlationbf(xc, -yc)) ≈ logbf(correlationbf(xc, yc)) atol = 1e-12
        for (r, k) in ((0.3, 10), (0.99, 2000), (0.05, 3))
            @test logbf(correlationbf(; r=-r, n=k)) == logbf(correlationbf(; r, n=k))
        end
        # Proportion: s successes at p0 are k − s failures at 1 − p0.
        for (s, k, p0, r) in
            ((3, 10, 0.2, 0.5), (0, 40, 0.9, 1.0), (9000, 10000, 0.35, 0.3))
            @test logbf(proportionbf(s, k; p0, rscale=r)) ≈
                logbf(proportionbf(k - s, k; p0=1 - p0, rscale=r)) atol = 1e-10
        end
    end

    @testset "Overflow of the Bayes factor" begin
        # Bayes factors beyond floatmax(Float64) (log 1.8e308 = 709.8). t = 40 with
        # n = 5000 gives log BF 689.6, just inside the range; t = 50 is beyond it.
        b = ttestbf(; t=50, n1=5000)
        @test log(floatmax()) < logbf(b) < Inf
        @test abs(logbf(b) - jzs_reference(50.0, 5000, 4999, √2 / 2)) <= 1e-10
        b = proportionbf(9000, 10000)
        @test log(floatmax()) < logbf(b) < Inf
        b = correlationbf(; r=0.99, n=2000)
        @test log(floatmax()) < logbf(b) < Inf
        # And their inverses, far below floatmin.
        @test logbf(inv(b)) == -logbf(b)
        # Very large samples.
        for b in (
            ttestbf(; t=1000, n1=100_000),
            proportionbf(0, 1_000_000),
            correlationbf(; r=0.999999, n=1_000_000),
            correlationbf(; r=1 - 1e-12, n=10_000),
        )
            @test isfinite(logbf(b)) && logbf(b) > 0
            @test b.abserr <= 1e-10 * abs(logbf(b))
        end
    end

    @testset "abserr" begin
        # An honest bound that is not absurdly pessimistic, against the BigFloat references:
        # the error is below abserr (checked above for each case), and abserr is at most
        # 1e-11 relative to the size of the log Bayes factor.
        for b in (
            ttestbf(; t=2.5, n1=20),
            ttestbf(; t=300, n1=10),
            ttestbf(; t=40, n1=5000),
            proportionbf(7, 20),
            proportionbf(9000, 10000),
            correlationbf(; r=0.5, n=20),
            correlationbf(; r=0.99, n=2000),
        )
            @test 0 < b.abserr <= 1e-11 * max(1, abs(logbf(b)))
            @test nse(b) == 0
        end
        @test ttestbf(; t=Inf, n1=10).abserr == 0
        @test correlationbf(; r=1.0, n=20).abserr == 0
    end

    @testset "Results" begin
        b = ttestbf(TDATA)
        @test b isa BayesFactor
        @test b.models == ("alternative", "null")
        @test b.label == "JZS t-test, one-sample, rscale = 0.7071"
        @test ttestbf(TDATA, TDATA .+ 0.1; paired=true).label ==
            "JZS t-test, paired, rscale = 0.7071"
        @test ttestbf(TDATA, TDATA[1:5]; rscale=1).label ==
            "JZS t-test, two-sample, rscale = 1.0"
        @test proportionbf(3, 10).label == "proportion test, rscale = 0.5, p0 = 0.5"
        @test correlationbf(; r=0.2, n=10).label == "correlation test, rscale = 0.3333"
        s = sprint(show, MIME"text/plain"(), proportionbf(9000, 10000))
        @test occursin("proportion test", s) && occursin("e1595", s)
        @test occursin("deterministic error", s)
        # Default scales are R's "medium".
        @test logbf(ttestbf(; t=2, n1=10)) == logbf(ttestbf(; t=2, n1=10, rscale=√2 / 2))
        @test logbf(proportionbf(3, 10)) == logbf(proportionbf(3, 10; p0=0.5, rscale=0.5))
        @test logbf(correlationbf(; r=0.2, n=10)) ==
            logbf(correlationbf(; r=0.2, n=10, rscale=1 / 3))
    end

    @testset "Input policy" begin
        AE = ArgumentError
        # Sample sizes.
        @test throws_with(AE, "at least 2") do
            ttestbf([1.0])
        end
        @test throws_with(AE, "at least 2") do
            ttestbf(; t=1.0, n1=1)
        end
        @test throws_with(AE, "three in all") do
            ttestbf(; t=1.0, n1=1, n2=1)
        end
        @test throws_with(AE, "three in all") do
            ttestbf([1.0, 2.0], Float64[])
        end
        @test throws_with(AE, "at least 2") do
            ttestbf([1.0], [2.0]; paired=true)
        end
        # One observation in a group is enough for the two-sample test.
        tsmall = (1.0 - 2.5) / (sqrt(0.5) * sqrt(1 + 1 / 2))
        b12 = ttestbf([1.0], [2.0, 3.0])
        @test logbf(b12) ≈ logbf(ttestbf(; t=tsmall, n1=1, n2=2)) atol = 1e-12
        @test throws_with(AE, "n2 must be ≥ 0") do
            ttestbf(; t=1.0, n1=5, n2=-1)
        end
        @test throws_with(AE, "integer") do
            ttestbf(; t=1.0, n1=5.5)
        end
        @test throws_with(AE, "at least one trial") do
            proportionbf(0, 0)
        end
        @test throws_with(AE, "0:n") do
            proportionbf(11, 10)
        end
        @test throws_with(AE, "0:n") do
            proportionbf(-1, 10)
        end
        @test throws_with(AE, "integer") do
            proportionbf(2.5, 10)
        end
        @test throws_with(AE, "at least 3") do
            correlationbf([1.0, 2.0], [2.0, 1.0])
        end
        @test throws_with(AE, "at least 3") do
            correlationbf(; r=0.5, n=2)
        end
        @test_throws DimensionMismatch correlationbf([1.0, 2.0, 3.0], [1.0, 2.0])
        @test_throws DimensionMismatch ttestbf([1.0, 2.0, 3.0], [1.0, 2.0]; paired=true)
        # Constant data. fill(0.1, 3) has a mean that is not exactly 0.1, so a check of
        # the standard deviation would let it through with t ≈ 1e16.
        for x in ([1.0, 1.0, 1.0], fill(0.1, 3))
            @test throws_with(AE, "constant") do
                ttestbf(x)
            end
        end
        @test throws_with(AE, "both samples are constant") do
            ttestbf([1.0, 1.0], [2.0, 2.0, 2.0])
        end
        @test isfinite(logbf(ttestbf([1.0, 1.0], [2.0, 2.5, 3.0])))
        @test throws_with(AE, "differences are constant") do
            ttestbf([1.0, 2.0, 3.0], [0.5, 1.5, 2.5]; paired=true)
        end
        @test throws_with(AE, "x is constant") do
            correlationbf([1.0, 1.0, 1.0], [1.0, 2.0, 4.0])
        end
        @test throws_with(AE, "y is constant") do
            correlationbf([1.0, 2.0, 4.0], [3.0, 3.0, 3.0])
        end
        # NaN, infinite and missing values.
        for bad in ([1.0, NaN, 2.0], [1.0, Inf, 2.0])
            @test throws_with(AE, "NaN or infinite") do
                ttestbf(bad)
            end
            @test throws_with(AE, "NaN or infinite") do
                ttestbf([1.0, 2.0, 3.0], bad)
            end
            @test throws_with(AE, "NaN or infinite") do
                correlationbf(bad, [1.0, 2.0, 4.0])
            end
        end
        withmissing = [1.0, missing, 2.0, 3.0]
        @test throws_with(AE, "missing") do
            ttestbf(withmissing)
        end
        @test throws_with(AE, "missing") do
            ttestbf([1.0, 2.0, 3.0, 5.0], withmissing; paired=true)
        end
        @test throws_with(AE, "missing") do
            correlationbf([1.0, 2.0, 3.0, 5.0], withmissing)
        end
        @test throws_with(AE, "t statistic is NaN") do
            ttestbf(; t=NaN, n1=10)
        end
        @test throws_with(AE, "μ0 must be finite") do
            ttestbf([1.0, 2.0]; μ0=Inf)
        end
        @test throws_with(AE, "[−1, 1]") do
            correlationbf(; r=NaN, n=10)
        end
        # An infinite t: the limit of the Bayes factor.
        @test logbf(ttestbf(; t=Inf, n1=10)) == Inf
        @test logbf(ttestbf(; t=Inf, n1=3, n2=4)) == Inf
        # |r| = 1 and beyond. With rscale = 1/3 the limit is finite for n < 8.
        @test isfinite(logbf(correlationbf(; r=1.0, n=7)))
        @test logbf(correlationbf(; r=1.0, n=8)) == Inf
        @test logbf(correlationbf(; r=-1.0, n=20)) == Inf
        @test logbf(correlationbf([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])) ≈
            logbf(correlationbf(; r=1.0, n=4))
        @test throws_with(AE, "[−1, 1]") do
            correlationbf(; r=1.5, n=10)
        end
        # y = 0 and y = n are valid.
        @test isfinite(logbf(proportionbf(0, 10))) && isfinite(logbf(proportionbf(10, 10)))
        # p0 at or beyond the boundary.
        for p0 in (0.0, 1.0, -0.1, 1.1, NaN)
            @test throws_with(AE, "strictly between 0 and 1") do
                proportionbf(3, 10; p0)
            end
        end
        # Scales.
        for r in (0.0, -1.0, Inf, NaN)
            for f in (
                () -> ttestbf(TDATA; rscale=r),
                () -> ttestbf(; t=1, n1=5, rscale=r),
                () -> proportionbf(3, 10; rscale=r),
                () -> correlationbf(; r=0.2, n=10, rscale=r),
            )
                @test throws_with(f, AE, "rscale must be positive and finite")
            end
        end
        # A quadrature that fails throws rather than returning a number.
        @test_throws ErrorException BayesFactors._logintegral(u -> NaN, [0.0], 1.0)
        @test_throws ErrorException BayesFactors._logintegral(u -> 0.0, [0.0], 1.0)
    end

    @testset "Bridge sampling of the two t-test models" begin
        # The JZS Bayes factor is the ratio of the evidences of M₁ and M₀ above; both are
        # estimated by bridge sampling from exact posterior draws.
        rng = StableRNG(2024)
        for r in (√2 / 2, 1.0)
            m0, m1 = JZSModel(TDATA, r, false), JZSModel(TDATA, r, true)
            e0 = bridgesampling(rng, m0, draws(rng, m0, 1000, 4))
            e1 = bridgesampling(rng, m1, draws(rng, m1, 1000, 4))
            test_accuracy(e0, exact_logz(m0); cap=0.01)
            bf = bayesfactor(e1, e0)
            @test nse(bf) <= 0.01
            @test abs(logbf(bf) - logbf(ttestbf(TDATA; rscale=r))) <= 5 * nse(bf) + 0.01
        end
    end
end
