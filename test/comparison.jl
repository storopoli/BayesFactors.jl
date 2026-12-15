# Bayes factors, posterior model probabilities and the Savage-Dickey density ratio.

using Distributions:
    Distributions, Cauchy, MixtureModel, TDist, Uniform, logpdf, truncated, Exponential

# An evidence type whose NSE is whatever it is given, unchecked.
struct RawEvidence <: AbstractEvidence
    value::Float64
    se::Float64
end
BayesFactors.logevidence(e::RawEvidence) = e.value
BayesFactors.nse(e::RawEvidence) = e.se

# A failed bridge estimate: every proposal draw outside the box.
function failed_estimate()
    g = NormalProposal([10.0], fill(0.01, 1, 1))
    return bridgesampling(
        StableRNG(21), Box(1.0, false), boxdraws(2); proposal=g, warn=false
    )
end

@testset "Bayes factors" begin
    @testset "Arithmetic and inv" begin
        e1 = LogEvidence(-10.0, 0.03)
        e2 = LogEvidence(-12.5, 0.04)
        bf = bayesfactor(e1, e2)
        @test bf isa BayesFactor
        @test bf isa AbstractBayesFactor
        @test logbf(bf) == 2.5
        @test nse(bf) ≈ 0.05
        @test bf.abserr == 0.0
        @test bf.models == ("first", "second")
        b = inv(bf)
        @test logbf(b) == -2.5
        @test nse(b) == nse(bf)
        @test b.models == ("second", "first")
        @test logbf(inv(b)) == logbf(bf) && inv(b).models == bf.models
        @test logbf(bayesfactor(e2, e1)) == logbf(b)
        @test bayesfactor(e1, e2; models=("alt", "null")).models == ("alt", "null")
        # An exact pair has no Monte Carlo error.
        @test nse(bayesfactor(LogEvidence(1.0), LogEvidence(0.0))) === 0.0
        # A model under which the data are impossible.
        @test logbf(bayesfactor(LogEvidence(-Inf), LogEvidence(0.0))) == -Inf
        @test logbf(bayesfactor(LogEvidence(0.0), LogEvidence(-Inf))) == Inf
        @test throws_with(ArgumentError, "undefined") do
            bayesfactor(LogEvidence(-Inf), LogEvidence(-Inf))
        end
        @test_throws ArgumentError bayesfactor(LogEvidence(Inf), LogEvidence(0.0))
        @test_throws ArgumentError bayesfactor(LogEvidence(0.0, NaN), LogEvidence(0.0))
        # An infinite NSE from any evidence type is refused.
        @test throws_with(ArgumentError, "numerical standard error Inf") do
            bayesfactor(RawEvidence(0.0, Inf), LogEvidence(0.0))
        end
        @test throws_with(ArgumentError, "numerical standard error Inf") do
            posterior_probabilities((; a=RawEvidence(0.0, Inf), b=LogEvidence(0.0)))
        end
    end

    @testset "Failed estimates are refused" begin
        e = failed_estimate()
        @test isnan(logevidence(e))
        ok = LogEvidence(0.0)
        @test throws_with(
            ArgumentError, "first evidence estimate failed: the log density"
        ) do
            bayesfactor(e, ok)
        end
        @test throws_with(
            ArgumentError, "second evidence estimate failed: the log density"
        ) do
            bayesfactor(ok, e)
        end
        @test throws_with(ArgumentError, "its log evidence is NaN") do
            bayesfactor(ok, LogEvidence(NaN))
        end
    end

    @testset "Constructor" begin
        bf = BayesFactor(1.5)
        @test (logbf(bf), nse(bf), bf.abserr) == (1.5, 0.0, 0.0)
        @test bf.models == ("alternative", "null")
        @test bf.label == ""
        bf = BayesFactor(1.5; abserr=1e-9, label="JZS t-test, one-sample, r = 0.7071")
        @test bf.abserr == 1e-9 && nse(bf) == 0.0
        @test inv(bf).abserr == 1e-9 && inv(bf).label == bf.label
        @test BayesFactor(1.5, 0.1, 0.0, ("a", "b"), "x").models == ("a", "b")
        @test_throws ArgumentError BayesFactor(NaN)
        @test_throws ArgumentError BayesFactor(1.0; nse=-0.1)
        @test_throws ArgumentError BayesFactor(1.0; nse=NaN)
        @test_throws ArgumentError BayesFactor(1.0; nse=Inf)
        @test_throws ArgumentError BayesFactor(big"1e400")
        @test logbf(BayesFactor(-Inf)) == -Inf
        @test_throws ArgumentError BayesFactor(1.0; abserr=-1e-9)
    end

    @testset "show" begin
        bf = bayesfactor(LogEvidence(-10.0, 0.003), LogEvidence(-13.214, 0.005))
        bf = BayesFactor(logbf(bf), nse(bf), 0.0, ("alt", "null"), "")
        @test sprint(show, MIME("text/plain"), bf) == """
            BayesFactor: alt over null
              log BF: 3.214 ± 0.0058 (NSE)
              BF:     24.9 (24.6 to 25.2, 95% numerical error)"""
        @test startswith(sprint(show, bf), "BayesFactor(3.21")
        # The one-line form names the models, so an inverted Bayes factor or an array of
        # them keeps its direction.
        @test endswith(sprint(show, bf), ", models = (\"alt\", \"null\"))")
        @test endswith(sprint(show, inv(bf)), ", models = (\"null\", \"alt\"))")
        @test sprint(show, BayesFactor(2.0)) ==
            "BayesFactor(2.0, nse = 0.0, models = (\"alternative\", \"null\"))"
        @test sprint(show, BayesFactor(2.0; abserr=1e-9, models=("a", "b"))) ==
            "BayesFactor(2.0, nse = 0.0, abserr = 1.0e-9, models = (\"a\", \"b\"))"
        s = sprint(show, [BayesFactor(2.0), inv(BayesFactor(2.0))])
        @test occursin(
            "BayesFactor(2.0, nse = 0.0, models = (\"alternative\", \"null\"))", s
        )
        @test occursin(
            "BayesFactor(-2.0, nse = 0.0, models = (\"null\", \"alternative\"))", s
        )
        # No Monte Carlo error: no interval.
        s = sprint(show, MIME("text/plain"), BayesFactor(2.0))
        @test s == "BayesFactor: alternative over null\n  log BF: 2.0\n  BF:     7.38906"
        # A deterministic error is printed on its own line and is not an interval.
        bf = BayesFactor(1.2345678912; abserr=1.2e-9, label="JZS t-test, r = 0.7071")
        s = sprint(show, MIME("text/plain"), bf)
        @test startswith(s, "BayesFactor: alternative over null (JZS t-test, r = 0.7071)")
        @test occursin("log BF: 1.23457\n", s)
        @test occursin("deterministic error: 1.2e-9 (log scale)", s)
        @test !occursin("numerical error", s) && !occursin("NSE", s)
        @test occursin("abserr = 1.2e-9", sprint(show, bf))
        # At most 6 significant digits however small the error, at least 2 decimals for a
        # long integer part, and fewer digits when the error is larger.
        logbf_line(l, err) = match(
            r"log BF: (\S+)\n",
            sprint(show, MIME("text/plain"), BayesFactor(l; abserr=err)),
        )[1]
        @test logbf_line(-0.46380871340409, 1e-14) == "-0.463809"
        @test logbf_line(0.0012345678912, 1e-15) == "0.00123457"
        @test logbf_line(123456.78912, 1e-10) == "123456.79"
        @test logbf_line(1.2345678912, 1e-3) == "1.2346"
        @test logbf(BayesFactor(-0.46380871340409; abserr=1e-14)) == -0.46380871340409
        bf = BayesFactor(1.0; nse=0.01, abserr=1e-6)
        s = sprint(show, MIME("text/plain"), bf)
        @test occursin("± 0.01 (NSE)", s) && occursin("deterministic error: 1.0e-6", s)
        # Beyond the Float64 range: a power of ten. Each mantissa and exponent is checked
        # against BigFloat.
        for l in (5000.0, -5000.0, 800.0, -1e5)
            s = sprint(show, MIME("text/plain"), BayesFactor(l; nse=0.01))
            m = match(r"BF:     (\S+) \((\S+) to (\S+),", s)
            @test m !== nothing
            for (str, x) in zip(m.captures, (l, l - 0.0196, l + 0.0196))
                @test occursin(r"^\d\.\d+e-?\d+$", str)
                @test parse(BigFloat, str) / exp(big(x)) ≈ 1 atol = 0.01
            end
        end
        s = sprint(show, MIME("text/plain"), BayesFactor(5000.0; nse=0.01))
        @test occursin("BF:     2.97e2171 (2.91e2171 to 3.03e2171, 95% numerical error)", s)
        s = sprint(show, MIME("text/plain"), BayesFactor(-5000.0; nse=0.01))
        @test occursin("BF:     3.37e-2172 (3.3e-2172 to 3.44e-2172", s)
        @test occursin(
            "BF:     2.968e2171", sprint(show, MIME("text/plain"), BayesFactor(5000.0))
        )
        @test occursin("BF:     Inf", sprint(show, MIME("text/plain"), BayesFactor(Inf)))
        @test occursin("BF:     0.0", sprint(show, MIME("text/plain"), BayesFactor(-Inf)))
    end

    @testset "NSE propagation by simulation" begin
        # Two independent bridge estimates per replication: the spread of the log Bayes
        # factor against the reported NSE, as in the NSE calibration of `nse.jl`.
        t1 = Skew([0.3, 0.3], LowerTriangular(Matrix(Diagonal([1.5, 1.5]))), 0.7, 0.7, 2.0)
        t2 = MvT([0.0, 1.0], random_scale(StableRNG(50), 2), 5, -1.0)
        exact = exact_logz(t1) - exact_logz(t2)
        nrep = 200
        err = zeros(nrep)
        se = zeros(nrep)
        for r in 1:nrep
            rng = StableRNG(20_000 + r)
            e1 = bridgesampling(rng, t1, chains(rng, t1, 500, 4); warn=false)
            e2 = bridgesampling(rng, t2, chains(rng, t2, 500, 4); warn=false)
            bf = bayesfactor(e1, e2)
            err[r] = logbf(bf) - exact
            se[r] = nse(bf)
        end
        ratio = var(err) / mean(abs2, se)
        z = mean(err) / (std(err) / sqrt(nrep))
        @info "Bayes factor NSE calibration" ratio z rms_nse = sqrt(mean(abs2, se))
        @test 0.6 <= ratio <= 1.6
        @test abs(z) <= 3
    end
end

@testset "Posterior probabilities" begin
    @testset "Exact cases" begin
        p = posterior_probabilities((; a=LogEvidence(-1.0), b=LogEvidence(-1.0 - log(3))))
        @test p isa ModelProbabilities
        @test p[:a] ≈ 0.75 && p[:b] ≈ 0.25
        @test p[1] == p[:a] && p[2] == p[:b]
        @test keys(p) == (:a, :b)
        @test length(p) == 2
        @test haskey(p, :a) && haskey(p, :b) && !haskey(p, :c)
        @test haskey(p, 2) && !haskey(p, 3) && !haskey(p, 0)
        @test values(p) === values(p.probabilities)
        @test values(p) == (p[:a], p[:b])
        @test collect(pairs(p)) == [:a => p[:a], :b => p[:b]]
        @test Dict(pairs(p)) == Dict(:a => p[1], :b => p[2])
        @test [k for (k, _) in pairs(p)] == collect(keys(p))
        @test p.nse.a == 0.0 && p.nse[2] == 0.0
        @test p.prior == (a=0.5, b=0.5)
        @test p.logevidence.b == -1.0 - log(3)
        @test_throws KeyError p[:c]
        @test_throws BoundsError p[3]
        q = (0.5, 0.3, 0.2)
        p = posterior_probabilities((;
            x=LogEvidence(log(q[1]) + 7),
            y=LogEvidence(log(q[2]) + 7),
            z=LogEvidence(log(q[3]) + 7),
        ))
        @test collect(values(p.probabilities)) ≈ collect(q)
        @test sum(values(p.probabilities)) ≈ 1
        # One model.
        @test posterior_probabilities((; only=LogEvidence(-3.0, 0.1)))[1] == 1.0
        @test posterior_probabilities((; only=LogEvidence(-3.0, 0.1))).nse[1] == 0.0
        # A model with log evidence -Inf has probability 0.
        p = posterior_probabilities((; a=LogEvidence(-Inf), b=LogEvidence(-2.0)))
        @test p[:a] == 0.0 && p[:b] == 1.0
    end

    @testset "Prior" begin
        es = (; a=LogEvidence(-2.0, 0.05), b=LogEvidence(-2.0, 0.05))
        p = posterior_probabilities(es; prior=(; b=3, a=1))
        @test p[:a] ≈ 0.25 && p[:b] ≈ 0.75
        @test p.prior == (a=0.25, b=0.75)
        @test posterior_probabilities(es; prior=[1, 3]).probabilities == p.probabilities
        @test collect(
            values(posterior_probabilities(es; prior=(0.25, 0.75)).probabilities)
        ) ≈ collect(values(p.probabilities))
        e3 = (; a=LogEvidence(0.0), b=LogEvidence(log(2)), c=LogEvidence(-1.0))
        π = (0.2, 0.3, 0.5)
        x = [log(π[k]) + logevidence(e3[k]) for k in 1:3]
        p = posterior_probabilities(e3; prior=collect(π))
        @test collect(values(p.probabilities)) ≈ exp.(x) ./ sum(exp.(x))
        @test throws_with(ArgumentError, "same") do
            posterior_probabilities(es; prior=(; a=1, c=1))
        end
        @test_throws ArgumentError posterior_probabilities(es; prior=(; a=1, b=1, c=1))
        @test_throws DimensionMismatch posterior_probabilities(es; prior=[1.0])
        @test_throws ArgumentError posterior_probabilities(es; prior=[0.0, 1.0])
        @test_throws ArgumentError posterior_probabilities(es; prior=[-1.0, 2.0])
        @test_throws ArgumentError posterior_probabilities(es; prior=[Inf, 1.0])
        @test_throws ArgumentError posterior_probabilities(es; prior=[NaN, 1.0])
        @test_throws ArgumentError posterior_probabilities(es; prior="uniform")
        @test_throws ArgumentError posterior_probabilities(es; prior=[big"1e-400", 1.0])
    end

    @testset "Extreme log evidences and prior weights" begin
        # Equal log evidences of large magnitude: the prior alone decides.
        for ℓ in (-1e20, -1e16, 1e16)
            p = posterior_probabilities(
                (; a=LogEvidence(ℓ), b=LogEvidence(ℓ)); prior=(1, 3)
            )
            @test collect(values(p.probabilities)) == [0.25, 0.75]
        end
        # Prior weights whose ratio is below the Float64 range. The log posterior odds of
        # a are 1000 + log(1e-300) − log(1e100).
        p = posterior_probabilities(
            (; a=LogEvidence(1000.0), b=LogEvidence(0.0)); prior=(1e-300, 1e100)
        )
        odds = 1000 + log(1e-300) - log(1e100)
        @test p[:a] == 1.0
        @test p[:b] ≈ exp(-odds) / (1 + exp(-odds)) rtol = 1e-12
        # Prior weights whose sum overflows.
        p = posterior_probabilities(
            (; a=LogEvidence(0.0), b=LogEvidence(-log(3))); prior=[1e308, 1e308]
        )
        @test p.prior == (a=0.5, b=0.5)
        @test p[:a] ≈ 0.75 && p[:b] ≈ 0.25
        # Standard errors far below the Float64 range of their squares. For two models
        # both are p₁ p₂ √(nse₁² + nse₂²) exactly.
        p = posterior_probabilities((; a=LogEvidence(0.0, 0.1), b=LogEvidence(-500.0, 0.2)))
        pb = exp(big(-500)) / (1 + exp(big(-500)))
        exact = Float64((1 - pb) * pb * sqrt(big(0.1)^2 + big(0.2)^2))
        @test p.nse.a ≈ exact rtol = 1e-12
        @test p.nse.b ≈ exact rtol = 1e-12
    end

    @testset "Input errors" begin
        @test_throws ArgumentError posterior_probabilities(NamedTuple())
        @test_throws ArgumentError posterior_probabilities((; a=LogEvidence(0.0), b=1.0))
        @test throws_with(ArgumentError, "model b failed: the log density") do
            posterior_probabilities((; a=LogEvidence(0.0), b=failed_estimate()))
        end
        @test throws_with(ArgumentError, "every model has log evidence -Inf") do
            posterior_probabilities((; a=LogEvidence(-Inf), b=LogEvidence(-Inf)))
        end
    end

    @testset "Shift invariance" begin
        es = (;
            a=LogEvidence(-1.0, 0.05), b=LogEvidence(-2.5, 0.1), c=LogEvidence(0.3, 0.02)
        )
        p0 = posterior_probabilities(es)
        for c in (1e5, -1e5, 1000.0, -1000.0)
            sh = map(e -> LogEvidence(logevidence(e) + c, nse(e)), es)
            p = posterior_probabilities(sh)
            @test all(isfinite, values(p.probabilities))
            # The shifted log evidences are rounded to about 1e-11 at 1e5.
            @test collect(values(p.probabilities)) ≈ collect(values(p0.probabilities)) atol =
                1e-9
            @test collect(values(p.nse)) ≈ collect(values(p0.nse)) atol = 1e-9
        end
    end

    @testset "Delta method against simulation" begin
        # Independent normal errors on the log evidences; the delta-method standard errors
        # against the spread of the probabilities over 20000 draws of those errors.
        ℓ = [0.0, -0.5, -1.2]
        σ = [0.1, 0.05, 0.15]
        es = (;
            a=LogEvidence(ℓ[1], σ[1]), b=LogEvidence(ℓ[2], σ[2]), c=LogEvidence(ℓ[3], σ[3])
        )
        p = @test_nowarn posterior_probabilities(es)
        rng = StableRNG(60)
        nsim = 20_000
        P = zeros(nsim, 3)
        for i in 1:nsim
            x = ℓ .+ σ .* randn(rng, 3)
            P[i, :] = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
        end
        sim = vec(std(P; dims=1))
        @info "Delta method: simulated against delta-method SE" sim delta = collect(
            values(p.nse)
        )
        # 20000 draws give the simulated SD to about 0.5%; the delta method is first-order.
        @test sim ≈ collect(values(p.nse)) rtol = 0.05
        # With a large NSE the linear approximation fails, and a warning says so.
        σ = [0.8, 0.05, 0.15]
        es = (;
            a=LogEvidence(ℓ[1], σ[1]), b=LogEvidence(ℓ[2], σ[2]), c=LogEvidence(ℓ[3], σ[3])
        )
        p = @test_logs (:warn, r"NSE exceeds 0.5") posterior_probabilities(es)
        # The warning starts above 0.5.
        es = (; a=LogEvidence(0.0, 0.5), b=LogEvidence(-0.5, 0.05))
        @test_nowarn posterior_probabilities(es)
        es = (; a=LogEvidence(0.0, nextfloat(0.5)), b=LogEvidence(-0.5, 0.05))
        @test_logs (:warn, r"NSE exceeds 0.5") posterior_probabilities(es)
        # How far off the approximation is at an NSE of 0.8 is reported, not tested: the
        # warning is what the user gets, and a better approximation would be welcome.
        for i in 1:nsim
            x = ℓ .+ σ .* randn(rng, 3)
            P[i, :] = exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x)))
        end
        sim = vec(std(P; dims=1))
        @info "Delta method with an NSE of 0.8" sim delta = collect(values(p.nse))
        # Still a standard error of the right order.
        @test all(0.5 .<= sim ./ collect(values(p.nse)) .<= 2)
    end

    @testset "show" begin
        p = posterior_probabilities((;
            alt=LogEvidence(-146.29, 0.004), null=LogEvidence(-148.94, 0.003)
        ))
        s = sprint(show, MIME("text/plain"), p)
        @test startswith(s, "ModelProbabilities (uniform prior)\n  alt:  0.934")
        @test occursin("\n  null: 0.0659", s)
        @test occursin("(NSE)", s)
        p = posterior_probabilities(
            (; a=LogEvidence(0.0), b=LogEvidence(0.0)); prior=[1, 3]
        )
        s = sprint(show, MIME("text/plain"), p)
        @test occursin("a: 0.25", s) &&
            occursin("prior 0.25", s) &&
            occursin("prior 0.75", s)
        @test sprint(show, p) == "ModelProbabilities((a = 0.25, b = 0.75))"
    end
end

# A bridge estimate of a standard normal target with a fixed proposal centred `c` away:
# c = 8 fires :overlap, :weight_share and :nse (with an NSE above 0.5), c = 4 only :nse.
function flagged_estimate(c=8.0)
    t = Gaussian([0.0], LowerTriangular(fill(1.0, 1, 1)), 0.0)
    g = NormalProposal([c], fill(1.0, 1, 1))
    θ = chains(StableRNG(83), t, 500, 4)
    return bridgesampling(StableRNG(82), t, θ; proposal=g, warn=false)
end

@testset "Flags in comparisons" begin
    clean = bridgesampling(StableRNG(80), NN, draws(StableRNG(81), NN, 500, 4); warn=false)
    @test isempty(clean.flags)
    flagged = flagged_estimate()
    @test flagged.flags == [:overlap, :weight_share, :nse]
    @test nse(flagged) > 0.5
    mild = flagged_estimate(4.0)
    @test mild.flags == [:nse]

    @testset "Bayes factors" begin
        # Carried into the result in the order of the models, with one warning.
        bf = @test_logs (
            :warn,
            "evidence estimates with diagnostic flags: alt (overlap, weight_share, nse)",
        ) bayesfactor(flagged, clean; models=("alt", "null"))
        @test bf.flags == ([:overlap, :weight_share, :nse], Symbol[])
        @test bf.flags isa Tuple{Vector{Symbol},Vector{Symbol}}
        # A copy: the result does not share the estimate's vector.
        @test bf.flags[1] !== flagged.flags
        # The second model.
        b2 = @test_logs (:warn, "evidence estimates with diagnostic flags: second (nse)") bayesfactor(
            clean, mild
        )
        @test b2.flags == (Symbol[], [:nse])
        # Both models in one warning.
        b3 = @test_logs (
            :warn,
            "evidence estimates with diagnostic flags: a (overlap, weight_share, nse); b (nse)",
        ) bayesfactor(flagged, mild; models=("a", "b"))
        @test b3.flags == ([:overlap, :weight_share, :nse], [:nse])
        # warn = false: the same result, no warning.
        @test @test_logs(bayesfactor(flagged, clean; models=("alt", "null"), warn=false)) ==
            bf
        # inv swaps the flags with the models.
        b = inv(bf)
        @test b.models == ("null", "alt")
        @test b.flags == (Symbol[], [:overlap, :weight_share, :nse])
        @test inv(b).flags == bf.flags && inv(b) == bf
        # No flags: none recorded, no warning, from a clean estimate or a LogEvidence.
        b0 = @test_logs bayesfactor(clean, LogEvidence(-15.0, 0.01))
        @test b0.flags == (Symbol[], Symbol[])
        @test @test_logs(bayesfactor(LogEvidence(1.0), LogEvidence(0.0))).flags ==
            (Symbol[], Symbol[])
    end

    @testset "Printing" begin
        bf = bayesfactor(flagged, clean; models=("alt", "null"), warn=false)
        s = sprint(show, MIME("text/plain"), bf)
        @test endswith(s, "numerical error)\n  flags (alt): overlap, weight_share, nse")
        @test !occursin("flags (null)", s)
        s = sprint(show, MIME("text/plain"), inv(bf))
        @test startswith(s, "BayesFactor: null over alt\n")
        @test endswith(s, "numerical error)\n  flags (alt): overlap, weight_share, nse")
        s = sprint(show, MIME("text/plain"), bayesfactor(flagged, mild; warn=false))
        @test endswith(
            s, "\n  flags (first): overlap, weight_share, nse\n  flags (second): nse"
        )
        # Without flags the printed form is that of a result built without them.
        b0 = bayesfactor(clean, LogEvidence(-15.0, 0.01))
        plain = BayesFactor(logbf(b0), nse(b0), 0.0, ("first", "second"), "")
        @test sprint(show, MIME("text/plain"), b0) ==
            sprint(show, MIME("text/plain"), plain)
        @test !occursin("flags", sprint(show, MIME("text/plain"), b0))
    end

    @testset "Constructor" begin
        @test BayesFactor(1.0).flags == (Symbol[], Symbol[])
        @test BayesFactor(1.0, 0.1, 0.0, ("a", "b"), "x").flags == (Symbol[], Symbol[])
        f = [:nse]
        bf = BayesFactor(1.0; nse=0.2, flags=(f, Symbol[]))
        @test bf.flags == ([:nse], Symbol[])
        push!(f, :rhat)
        @test bf.flags == ([:nse], Symbol[])
        @test inv(bf).flags == (Symbol[], [:nse])
        @test occursin("\n  flags (alternative): nse", sprint(show, MIME("text/plain"), bf))
        # Equality and hashing by value, flags included.
        @test BayesFactor(1.0) == BayesFactor(1.0)
        @test hash(BayesFactor(1.0)) == hash(BayesFactor(1.0))
        @test BayesFactor(1.0; nse=0.2, flags=([:nse], Symbol[])) == bf
        @test hash(BayesFactor(1.0; nse=0.2, flags=([:nse], Symbol[]))) == hash(bf)
        @test BayesFactor(1.0; nse=0.2) != bf
        @test BayesFactor(1.0; nse=0.2, flags=(Symbol[], [:nse])) != bf
    end

    @testset "Posterior probabilities" begin
        es = (; alt=flagged, null=clean)
        p = @test_logs (:warn, r"NSE exceeds 0.5") (
            :warn,
            "evidence estimates with diagnostic flags: alt (overlap, weight_share, nse)",
        ) posterior_probabilities(es)
        @test p.flags == (; alt=[:overlap, :weight_share, :nse], null=Symbol[])
        @test p.flags.alt !== flagged.flags
        # warn = false silences both warnings and changes nothing else.
        @test @test_logs(posterior_probabilities(es; warn=false)) == p
        # The flags warning alone.
        p2 = @test_logs (:warn, "evidence estimates with diagnostic flags: b (nse)") posterior_probabilities((;
            a=clean, b=mild
        ))
        @test p2.flags == (; a=Symbol[], b=[:nse])
        # The NSE warning alone, silenced by warn = false.
        es = (; a=LogEvidence(0.0, 0.8), b=LogEvidence(-0.5, 0.05))
        @test_logs (:warn, r"NSE exceeds 0.5") posterior_probabilities(es)
        @test_logs posterior_probabilities(es; warn=false)
        # No flags.
        p0 = @test_logs posterior_probabilities((; a=clean, b=LogEvidence(-15.0, 0.01)))
        @test p0.flags == (; a=Symbol[], b=Symbol[])
        @test !occursin("flags", sprint(show, MIME("text/plain"), p0))
        # Printed on the model's line, only for a model that has flags.
        lines = split(sprint(show, MIME("text/plain"), p), '\n')
        @test startswith(lines[2], "  alt:  ")
        @test endswith(lines[2], "(NSE), flags: overlap, weight_share, nse")
        @test !occursin("flags", lines[3])
        p = posterior_probabilities(es; prior=(1, 3), warn=false)
        @test !occursin("flags", sprint(show, MIME("text/plain"), p))
        p = posterior_probabilities((; a=clean, b=mild); prior=(1, 3), warn=false)
        @test endswith(sprint(show, MIME("text/plain"), p), ", prior 0.75, flags: nse")
        # Equality and hashing by value.
        q = posterior_probabilities((; a=LogEvidence(0.0), b=LogEvidence(-1.0)))
        r = posterior_probabilities((; a=LogEvidence(0.0), b=LogEvidence(-1.0)))
        @test q == r && hash(q) == hash(r)
        @test q != posterior_probabilities((; a=LogEvidence(0.0), b=LogEvidence(-2.0)))
    end
end

# Normal posterior N(m, s²), with draws of the standardised value z: the expected kernel
# estimate with bandwidth h is the N(m, s² + h²) density.
smoothed_normal(m, s, θ0, h) = logpdf(Normal(m, sqrt(s^2 + h^2)), θ0)

@testset "Savage-Dickey" begin
    @testset "Exact posterior densities" begin
        rng = StableRNG(70)
        # (name, posterior, prior, θ0, transform, NSE cap)
        n, S = length(GP.y), sum(GP.y)
        cases = (
            ("normal mean", posterior(NN), Normal(NN.m0, NN.s0), 1.0, :identity, 0.05),
            ("normal mean, tail", posterior(NN), Normal(NN.m0, NN.s0), 0.3, :identity, 0.1),
            (
                "beta-binomial",
                Beta(BB.a + BB.y, BB.b + BB.n - BB.y),
                Beta(BB.a, BB.b),
                0.5,
                :logit,
                0.06,
            ),
            (
                "gamma-Poisson",
                Gamma(GP.α + S, 1 / (GP.β + n)),
                Gamma(GP.α, 1 / GP.β),
                1.5,
                :log_lower,
                0.05,
            ),
            (
                "gamma-Poisson, negated",
                -Gamma(GP.α + S, 1 / (GP.β + n)),
                -Gamma(GP.α, 1 / GP.β),
                -1.5,
                :log_upper,
                0.05,
            ),
        )
        for (name, post, prior, θ0, transform, cap) in cases
            @testset "$name" begin
                d = rand(rng, post, 1000, 4)
                sd = @test_nowarn savagedickey(d, prior, θ0)
                exact = logpdf(prior, θ0) - logpdf(post, θ0)
                @test sd isa SavageDickeyEstimate && sd isa AbstractBayesFactor
                @test sd.transform === transform
                @test sd.support == extrema(prior)
                @test sd.logprior == logpdf(prior, θ0)
                @test sd.logbf ≈ sd.logprior - sd.logposterior
                @test sd.prior === nothing
                @test isempty(sd.flags) && sd.failure === nothing
                @test sd.posterior.ndraws == 4000 && sd.posterior.nchains == 4
                @test nse(sd) == sd.posterior.nse
                @test nse(sd) <= cap
                @test abs(logbf(sd) - exact) <= 5 * nse(sd) + 0.01
            end
        end
        # A vector is one chain; inv keeps the diagnostics.
        d = rand(rng, posterior(NN), 2000)
        sd = savagedickey(d, Normal(NN.m0, NN.s0), 1.0)
        @test sd.posterior.nchains == 1
        b = inv(sd)
        @test logbf(b) == -logbf(sd) && nse(b) == nse(sd)
        @test b.models == ("null", "alternative")
        @test b.posterior == sd.posterior && b.logposterior == sd.logposterior
        @test logbf(inv(b)) == logbf(sd)
    end

    @testset "NSE calibration" begin
        # Monte Carlo error only: each estimate is compared with the expected kernel
        # estimate at its own bandwidth, which removes the smoothing bias.
        nrep = 200
        m, s, θ0 = 1.0, 0.5, 1.25
        prior = Normal(0, 2)
        cases = (
            (
                "normal, iid",
                rng -> m .+ s .* randn(rng, 500, 4),
                (sd, h) -> smoothed_normal(m, s, θ0, h),
            ),
            (
                "normal, AR(1), ϕ = 0.9",
                rng -> m .+ s .* ar1(rng, 1000, 4, 1, 0.9)[:, :, 1],
                (sd, h) -> smoothed_normal(m, s, θ0, h),
            ),
            (
                "beta, logit scale, iid",
                rng -> rand(rng, Beta(9, 16), 500, 4),
                (sd, h) -> begin
                    # Expected kernel estimate on the logit scale by quadrature, then the
                    # Jacobian at θ₀.
                    u0 = logit(0.3)
                    fU(u) =
                        logpdf(Beta(9, 16), logistic(u)) - log1pexp(-u) - log1pexp(u)
                    lk(u) = fU(u) + logpdf(Normal(u0, h), u)
                    logquad(lk; centre=u0, scale=h, h=0.01) + log(1 / 0.3 + 1 / 0.7)
                end,
            ),
        )
        for (name, gen, smoothed) in cases
            @testset "$name" begin
                beta = startswith(name, "beta")
                err = zeros(nrep)
                se = zeros(nrep)
                for r in 1:nrep
                    rng = StableRNG(30_000 + r)
                    d = gen(rng)
                    sd = savagedickey(
                        d, beta ? Beta(2, 3) : prior, beta ? 0.3 : θ0; warn=false
                    )
                    err[r] = sd.logposterior - smoothed(sd, sd.posterior.bandwidth)
                    se[r] = nse(sd)
                end
                ratio = var(err) / mean(abs2, se)
                z = mean(err) / (std(err) / sqrt(nrep))
                @info "Savage-Dickey NSE calibration: $name" ratio z rms_nse = sqrt(
                    mean(abs2, se)
                )
                @test 0.6 <= ratio <= 1.6
                @test abs(z) <= 3
            end
        end
    end

    @testset "Smoothing bias report" begin
        prior = Normal(0, 3)
        # The change between h/2 and 2h grows, and the effective number of draws under the
        # kernel falls, when the null value is in a tail or the sample is small.
        report(n, θ0) = map(1:30) do r
            sd = savagedickey(randn(StableRNG(40_000 + r), n, 4), prior, θ0; warn=false)
            return (abs(sd.posterior.sensitivity), sd.posterior.kish)
        end
        central = report(1000, 0.0)
        tail = report(1000, 2.5)
        small = report(50, 0.0)
        Δ(x) = mean(first, x)
        kish(x) = mean(last, x)
        @info "Bandwidth sensitivity |Δ| and Kish number" central = (
            Δ(central), kish(central)
        ) tail = (Δ(tail), kish(tail)) small = (Δ(small), kish(small))
        @test Δ(tail) > 2 * Δ(central)
        @test Δ(small) > 2 * Δ(central)
        @test kish(tail) < kish(central) / 5
        @test kish(small) < kish(central) / 5

        # The sensitivity against the exact bias. N(0, 1) posterior, 500000 draws, fixed
        # bandwidths: the expected kernel estimate is the N(0, 1 + h²) density, so the
        # expected change between h/2 and 2h is known, and the actual error of log f̂
        # against the exact density is mostly bias.
        d = randn(StableRNG(71), 500_000)
        for θ0 in (0.0, 2.0), h in (0.2, 0.3, 0.4)
            sd = savagedickey(d, prior, θ0; bandwidth=h, warn=false)
            U = reshape(d, :, 1)
            noise = hypot(
                BayesFactors._kde(U, θ0, h / 2).nse, BayesFactors._kde(U, θ0, 2h).nse
            )
            expected = smoothed_normal(0, 1, θ0, h / 2) - smoothed_normal(0, 1, θ0, 2h)
            @test abs(sd.posterior.sensitivity - expected) <= 5 * noise + 0.002
            actual = sd.logposterior - logpdf(Normal(), θ0)
            @test abs(actual) > 5 * nse(sd)
            # For small h the bias is −sensitivity/3.75. At h = 0.4 the h² law is off by up
            # to 40%, but the sign and size still track. (At h = 0.8, with 2h beyond the
            # posterior's own scale, the ratio falls to 0.3 at θ0 = 2.)
            ratio = (-sd.posterior.sensitivity / 3.75) / actual
            @info "Smoothing bias at θ0 = $θ0, h = $h" actual estimate =
                -sd.posterior.sensitivity / 3.75 ratio
            @test 0.5 <= ratio <= 2
        end
    end

    @testset "Diagnostics" begin
        prior = Normal(0, 3)
        # Healthy: quiet.
        sd = @test_nowarn savagedickey(randn(StableRNG(72), 1000, 4), prior, 0.5)
        @test isempty(sd.flags)
        # A bandwidth far too wide: the smoothing flag.
        sd = @test_logs (:warn, r"depends on the bandwidth") savagedickey(
            randn(StableRNG(72), 1000, 4), prior, 0.0; bandwidth=1.0
        )
        @test sd.flags == [:smoothing]
        @test sd.posterior.sensitivity > 8 * sd.posterior.nse
        # The flags describe the estimate, not one model: inv keeps them as they are.
        @test inv(sd).flags == [:smoothing] && inv(sd).models == ("null", "alternative")
        @test logbf(inv(sd)) == -logbf(sd)
        @test endswith(sprint(show, MIME("text/plain"), inv(sd)), "\n  flags: smoothing")
        # The warning states the sign of the field: the estimate at h/2 minus that at 2h.
        Δ = round(sd.posterior.sensitivity; sigdigits=2)
        @test Δ > 0
        @test_logs (:warn, Regex("at h/2 minus log f̂\\(θ₀\\) at 2h is $Δ,")) savagedickey(
            randn(StableRNG(72), 1000, 4), prior, 0.0; bandwidth=1.0
        )
        # Two narrow modes: the rule-of-thumb bandwidth follows the overall spread and
        # flattens the peak at the null value.
        rng = StableRNG(73)
        d = [(rand(rng) < 0.5 ? -2.0 : 2.0) + 0.3 * randn(rng) for _ in 1:1000, _ in 1:4]
        sd = @test_logs (:warn, r"depends on the bandwidth") savagedickey(d, prior, -2.0)
        @test sd.flags == [:smoothing]
        # Few draws near the null value: the Kish flag, with the NSE flag.
        sd = @test_logs (:warn, r"large numerical standard error") (
            :warn, r"few posterior draws"
        ) savagedickey(randn(StableRNG(74), 50, 4), prior, 2.0)
        @test sd.flags == [:nse, :kish]
        @test sd.posterior.kish < 30
        # The NSE flag alone.
        sd = @test_logs (:warn, r"large numerical standard error") savagedickey(
            randn(StableRNG(75), 1000, 4), prior, 2.5
        )
        @test sd.flags == [:nse]
        # warn = false records the flags without warnings.
        sd = @test_nowarn savagedickey(randn(StableRNG(74), 50, 4), prior, 2.0; warn=false)
        @test sd.flags == [:nse, :kish]
        # Thresholds are keywords.
        sd = savagedickey(
            randn(StableRNG(75), 1000, 4), prior, 2.5; nse_limit=1.0, warn=false
        )
        @test isempty(sd.flags)
        # The same thresholds must be finite and ≥ 0.
        for kw in (:nse_limit, :kish_limit, :smoothing_limit), v in (NaN, Inf, -1.0)
            @test throws_with(ArgumentError, "`$kw` must be finite") do
                savagedickey(randn(StableRNG(75), 100), prior, 0.0; (kw => v,)...)
            end
        end
    end

    @testset "Diagnostics of prior draws" begin
        post = randn(StableRNG(80), 1000, 4) .+ 2.0
        # Healthy prior draws: quiet.
        sd = @test_nowarn savagedickey(
            post, randn(StableRNG(81), 20_000), 2.0; support=(-Inf, Inf)
        )
        @test isempty(sd.flags)
        # Few prior draws near the null value: the prior Kish flag, with the NSE flag.
        sd = @test_logs (:warn, r"large numerical standard error") (
            :warn, r"few prior draws near the null value"
        ) savagedickey(post, randn(StableRNG(74), 50, 4), 2.0; support=(-Inf, Inf))
        @test sd.flags == [:nse, :prior_kish]
        @test sd.prior.kish < 30 && sd.posterior.kish >= 30
        # A prior bandwidth far too wide: the prior smoothing flag.
        sd = @test_logs (:warn, r"prior density estimate depends on the bandwidth") savagedickey(
            post,
            randn(StableRNG(81), 20_000),
            2.0;
            support=(-Inf, Inf),
            prior_bandwidth=1.0,
        )
        @test sd.flags == [:prior_smoothing]
        @test abs(sd.prior.sensitivity) > 8 * sd.prior.nse
    end

    @testset "Prior draws against the exact prior" begin
        rng = StableRNG(76)
        cases = (
            ("normal", posterior(NN), Normal(NN.m0, NN.s0), 1.0, (-Inf, Inf)),
            ("beta, logit scale", Beta(9, 16), Beta(2, 3), 0.5, (0, 1)),
            ("gamma, log scale", Gamma(24, 1 / 14), Gamma(3, 0.5), 1.5, (0, Inf)),
        )
        for (name, post, prior, θ0, support) in cases
            @testset "$name" begin
                d = rand(rng, post, 1000, 4)
                pd = rand(rng, prior, 20_000)
                exact = savagedickey(d, prior, θ0; warn=false)
                sd = @test_nowarn savagedickey(d, pd, θ0; support)
                @test sd.prior isa NamedTuple
                @test sd.prior.ndraws == 20_000 && sd.prior.nchains == 1
                # Same posterior draws and bandwidth: the difference is the prior estimate.
                @test sd.posterior == exact.posterior
                @test nse(sd) ≈ hypot(nse(exact), sd.prior.nse)
                @test sd.prior.nse <= 0.03
                @test abs(sd.logprior - logpdf(prior, θ0)) <= 5 * sd.prior.nse + 0.01
                @test abs(logbf(sd) - logbf(exact)) <= 5 * sd.prior.nse + 0.01
            end
        end
        # A Cauchy prior: the rule-of-thumb bandwidth, from the IQR, is about twice too
        # wide for the sharp peak of the prior at the null value. Over 40 sets of 20000
        # prior draws the bias of the log prior density (about −0.03) exceeds its NSE
        # (about 0.014); the sensitivity reports a bias of the right size, and half the
        # bandwidth reduces it. The smoothing flag fires on only some of the sets.
        prior = Cauchy(0, 0.7)
        d = rand(rng, Normal(0.3, 0.2), 200, 4)
        res = map(1:40) do r
            pd = rand(StableRNG(50_000 + r), prior, 20_000)
            sd = savagedickey(d, pd, 0.0; support=(-Inf, Inf), warn=false)
            half = savagedickey(
                d, pd, 0.0; support=(-Inf, Inf), prior_bandwidth=sd.prior.bandwidth / 2
            )
            err(x) = x.logprior - logpdf(prior, 0.0)
            return (;
                err=err(sd),
                nse=sd.prior.nse,
                Δ=sd.prior.sensitivity,
                half=err(half),
                flagged=:prior_smoothing in sd.flags,
            )
        end
        bias = mean(r -> r.err, res)
        rms = sqrt(mean(r -> r.nse^2, res))
        @info "Cauchy prior draws" bias rms_nse = rms sensitivity_estimate =
            -mean(r -> r.Δ, res) / 3.75 bias_half = mean(r -> r.half, res) flag_rate = mean(
            r -> r.flagged, res
        )
        @test bias < -1.5 * rms
        @test 0.5 <= (-mean(r -> r.Δ, res) / 3.75) / bias <= 2
        @test abs(mean(r -> r.half, res)) < abs(bias)
        @test any(r -> r.flagged, res)
        # Prior draws in chains; a fixed prior bandwidth.
        d = rand(rng, Beta(9, 16), 1000, 4)
        pd = rand(rng, Beta(2, 3), 5000, 4)
        sd = savagedickey(d, pd, 0.5; support=(0, 1), prior_bandwidth=0.1, warn=false)
        @test sd.prior.nchains == 4 && sd.prior.bandwidth == 0.1
        s = sprint(show, MIME("text/plain"), sd)
        @test occursin(r"log prior density at θ₀:     0\.\d+ ± \S+ \(NSE\)", s)
        @test occursin("prior: 20000 draws in 4 chains, logit scale", s)
        # The support is required.
        @test_throws UndefKeywordError savagedickey(d, pd, 0.5)
    end

    @testset "Errors and failures" begin
        rng = StableRNG(77)
        beta = rand(rng, Beta(9, 16), 500, 2)
        gam = rand(rng, Gamma(24, 1 / 14), 500, 2)
        # Null on the boundary: points to bridge sampling.
        for (d, prior, θ0) in
            ((beta, Beta(2, 3), 0.0), (beta, Beta(2, 3), 1.0), (gam, Gamma(3, 0.5), 0.0))
            @test throws_with(ArgumentError, "boundary") do
                savagedickey(d, prior, θ0)
            end
            @test throws_with(ArgumentError, "bridgesampling") do
                savagedickey(d, prior, θ0)
            end
        end
        @test throws_with(ArgumentError, "boundary") do
            savagedickey(gam, rand(rng, 1000), 0.0; support=(0, Inf))
        end
        # Outside the support.
        @test throws_with(ArgumentError, "outside the support") do
            savagedickey(beta, Beta(2, 3), 1.5)
        end
        @test throws_with(ArgumentError, "outside the support") do
            savagedickey(gam, Gamma(3, 0.5), -1.0)
        end
        @test throws_with(ArgumentError, "outside the support") do
            savagedickey(gam, truncated(Normal(); lower=0.5), 0.2)
        end
        # A one-sided truncation gives a log scale above its bound.
        sd = savagedickey(gam, truncated(Normal(1, 1); lower=0.5), 1.5; warn=false)
        @test sd.transform === :log_lower && sd.support == (0.5, Inf)
        # Zero and infinite prior density inside the support.
        gap = MixtureModel([Uniform(0, 1), Uniform(2, 3)])
        @test throws_with(ArgumentError, "prior log density at θ0 = 1.5 is -Inf") do
            savagedickey(rand(rng, gap, 100), gap, 1.5)
        end
        spike = MixtureModel([Normal(), Beta(0.5, 0.5)])
        @test throws_with(ArgumentError, "is Inf") do
            savagedickey(randn(rng, 100), spike, 0.0)
        end
        # A discrete prior.
        @test throws_with(ArgumentError, "not a continuous distribution") do
            savagedickey(gam, Distributions.Poisson(2.0), 1.5)
        end
        # Zero bandwidth: constant draws, or more than half of them equal.
        @test throws_with(ArgumentError, "bandwidth for the posterior draws is zero") do
            savagedickey(fill(0.3, 100), Normal(), 0.0)
        end
        tied = vcat(fill(0.3, 80), randn(rng, 20))
        @test throws_with(ArgumentError, "bandwidth for the posterior draws is zero") do
            savagedickey(tied, Normal(), 0.0)
        end
        @test throws_with(ArgumentError, "bandwidth for the prior draws is zero") do
            savagedickey(randn(rng, 100), fill(1.0, 100), 0.0; support=(-Inf, Inf))
        end
        @test savagedickey(tied, Normal(), 0.0; bandwidth=0.2, warn=false) isa
            SavageDickeyEstimate
        # Constant draws are an error with a given bandwidth too.
        @test throws_with(ArgumentError, "posterior draws are constant") do
            savagedickey(fill(0.123, 5000), Normal(), 0.0; bandwidth=0.143)
        end
        @test throws_with(ArgumentError, "prior draws are constant") do
            savagedickey(
                randn(rng, 100),
                fill(1.0, 100),
                0.0;
                support=(-Inf, Inf),
                prior_bandwidth=0.5,
            )
        end
        # All draws equal but the middle one of an odd-length chain: the MCSE, which drops
        # that draw, is NaN, and the estimate fails.
        d = fill(0.5, 101)
        d[51] = 1.0
        sd = @test_logs (:warn, r"failed") savagedickey(d, Normal(), 0.0; bandwidth=0.58)
        @test isnan(logbf(sd)) && isnan(nse(sd))
        @test sd.flags == [:failed]
        @test occursin("numerical standard error", sd.failure)
        # The bandwidth is converted to Float64 before it is checked.
        @test_throws ArgumentError savagedickey(
            randn(rng, 100), Normal(), 0.0; bandwidth=big"1e400"
        )
        @test_throws ArgumentError savagedickey(
            randn(rng, 100), Normal(), 0.0; bandwidth=big"1e-400"
        )
        @test_throws ArgumentError savagedickey(
            randn(rng, 100), Normal(), 0.0; bandwidth=0.0
        )
        @test_throws ArgumentError savagedickey(
            randn(rng, 100), Normal(), 0.0; bandwidth=-1
        )
        @test_throws ArgumentError savagedickey(
            randn(rng, 100), Normal(), 0.0; bandwidth=:scott
        )
        # Draws outside or on the boundary of the support, non-finite, or too few.
        @test throws_with(ArgumentError, "2 of the posterior draws lie on the boundary") do
            savagedickey(vcat(beta[:, 1], [0.0, 1.2]), Beta(2, 3), 0.5)
        end
        @test throws_with(ArgumentError, "not finite") do
            savagedickey(vcat(randn(rng, 20), NaN), Normal(), 0.0)
        end
        @test throws_with(ArgumentError, "at least 10 draws") do
            savagedickey(randn(rng, 9, 4), Normal(), 0.0)
        end
        @test savagedickey(randn(rng, 10, 4), Normal(), 0.0; warn=false) isa
            SavageDickeyEstimate
        # Bad support or null value.
        @test_throws ArgumentError savagedickey(
            randn(rng, 100), Normal(), 0.0; support=(1, 0)
        )
        @test_throws ArgumentError savagedickey(randn(rng, 100), Normal(), NaN)
        # A finite bound beyond the Float64 range would change the transform.
        @test throws_with(ArgumentError, "outside the range of Float64") do
            savagedickey(gam, randn(rng, 1000) .+ 2, 1.5; support=(-big"1e400", Inf))
        end
        @test_throws ArgumentError savagedickey(randn(rng, 100), Normal(), Inf)
        # The null value far from every draw: a failed estimate, NaN with a reason.
        d = randn(rng, 1000, 4)
        sd = @test_logs (:warn, r"failed") savagedickey(d, Normal(0, 10), 8.0)
        @test isnan(logbf(sd)) && isnan(nse(sd))
        @test occursin("bandwidths from the nearest of the posterior draws", sd.failure)
        @test sd.flags == [:failed]
        @test isnan(sd.logposterior)
        @test occursin("failed", sprint(show, MIME("text/plain"), sd))
        sd = savagedickey(d, randn(rng, 1000) .+ 50, 0.0; support=(-Inf, Inf), warn=false)
        @test isnan(logbf(sd))
        @test occursin("nearest of the prior draws", sd.failure)
        # Just inside the limit of 4 bandwidths it is an estimate, with flags.
        h = sd.posterior.bandwidth
        sd = savagedickey(d, Normal(0, 10), maximum(d) + 3.9 * h; warn=false)
        @test isfinite(logbf(sd))
        @test :kish in sd.flags
    end

    @testset "show" begin
        d = rand(StableRNG(78), Beta(9, 16), 1000, 4)
        sd = savagedickey(d, Beta(2, 3), 0.5)
        s = sprint(show, MIME("text/plain"), sd)
        @test startswith(
            s, "SavageDickeyEstimate: alternative over null (θ₀ = 0.5)\n  log BF: "
        )
        @test occursin("95% numerical error", s)
        @test occursin("log prior density at θ₀:     0.4054651081 (exact)", s)
        @test occursin("log posterior density at θ₀: ", s)
        @test occursin("posterior: 4000 draws in 4 chains, logit scale, bandwidth", s)
        @test occursin(
            "effective draws under the kernel, log density at h/2 minus at 2h: " *
            string(round(sd.posterior.sensitivity; sigdigits=2)),
            s,
        )
        # The two extra kernel estimates, at h/2 and 2h, are the full estimate's value.
        U = log.(d) .- log.(1 .- d)       # the logit scale, as the package computes it
        u0, h = 0.0, sd.posterior.bandwidth
        for b in (h / 2, 2h)
            @test BayesFactors._kde_logf(U, u0, b) == BayesFactors._kde(U, u0, b).logf
        end
        @test sd.posterior.sensitivity ==
            BayesFactors._kde(U, u0, h / 2).logf - BayesFactors._kde(U, u0, 2h).logf
        @test !occursin("flags", s)
        @test startswith(sprint(show, sd), "SavageDickeyEstimate(")
    end
end

@testset "Three routes to one Bayes factor" begin
    # M₁: y ~ N(μ, σ²), μ | σ² ~ N(0, σ² v0), σ² ~ InvGamma(a0, b0). M₀: μ = 0 and
    # σ² ~ InvGamma(a0 + 1/2, b0), which is the prior of σ² under M₁ given μ = 0, so the
    # Savage-Dickey ratio is the Bayes factor. Closed form, bridge sampling of both
    # models, and Savage-Dickey on the μ draws of M₁.
    y = [0.92, -0.31, 1.47, 0.18, 0.66, -0.85, 1.12, 0.40, 0.05, 1.83, -0.22, 0.71]
    n = length(y)
    v0, a0, b0 = 1.0, 2.0, 2.0
    m1 = NIGRegression(y, ones(n, 1), [0.0], fill(v0, 1, 1), a0, b0)
    m0 = NullVariance(y, a0 + 0.5, b0)
    exact = exact_logz(m1) - exact_logz(m0)
    # Marginal prior and posterior of μ under M₁: scaled t distributions.
    (; mn, Vn, an, bn) = posterior_params(m1)
    prior = 0 + sqrt(b0 * v0 / a0) * TDist(2 * a0)
    post = mn[1] + sqrt(bn * Vn[1, 1] / an) * TDist(2 * an)
    @test logpdf(prior, 0.0) - logpdf(post, 0.0) ≈ exact atol = 1e-10

    rng = StableRNG(79)
    θ1 = draws(rng, m1, 1000, 4)
    e1 = bridgesampling(rng, m1, θ1; warn=false)
    e0 = bridgesampling(rng, m0, draws(rng, m0, 1000, 4); warn=false)
    bf = bayesfactor(e1, e0)
    sd = @test_nowarn savagedickey(θ1[:, :, 1], prior, 0.0)
    @info "Three routes" exact bridge = (logbf(bf), nse(bf)) savage_dickey = (
        logbf(sd), nse(sd)
    )
    @test nse(bf) <= 0.02
    @test abs(logbf(bf) - exact) <= 5 * nse(bf) + 0.01
    @test nse(sd) <= 0.1
    @test abs(logbf(sd) - exact) <= 5 * nse(sd) + 0.01
    @test abs(logbf(sd) - logbf(bf)) <= 5 * hypot(nse(sd), nse(bf)) + 0.01
end
