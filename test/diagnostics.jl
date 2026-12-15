# Each diagnostic fires on a target built to trigger it and stays quiet on a healthy one.
# The thresholds were set from these targets and from the healthy targets of `bridge.jl`.

const STDNORMAL = Gaussian([0.0], LowerTriangular(fill(1.0, 1, 1)), 0.0)

@testset "Diagnostics" begin
    @testset "Healthy target: no flags, no warnings" begin
        t = Skew([0.5, -0.5, 1.0], random_scale(StableRNG(30), 3), 0.5, 0.9, 0.0)
        θ = chains(StableRNG(31), t, 1000, 4)
        e = @test_nowarn bridgesampling(StableRNG(32), t, θ)
        @test isempty(e.flags)
        @test e.converged
        @test e.proposal.covariance === :full
        @test e.overlap > 0.5
        @test e.max_weight_share < 0.01
        @test e.chain_discrepancy < 4
        @test e.rhat_max < 1.01
        @test isempty(e.integer_params)
        @test e.nse < 0.1
    end

    @testset "Non-convergence" begin
        θ = chains(StableRNG(33), STDNORMAL, 500, 2)
        g = NormalProposal([1.0], fill(2.0, 1, 1))
        e = @test_nowarn bridgesampling(StableRNG(34), STDNORMAL, θ; proposal=g)
        @test e.converged
        # tol = 0 cannot be met: the bisection runs to floating-point resolution.
        e = @test_logs (:warn, r"did not reach") bridgesampling(
            StableRNG(34), STDNORMAL, θ; proposal=g, tol=0.0, maxiter=5
        )
        @test !e.converged && e.bisection
        @test e.flags == [:convergence]
        @test abs(logevidence(e)) <= 5 * nse(e) + 0.01
    end

    @testset "Proposal fallback" begin
        ρ = 1 - 1e-12
        t = Gaussian([0.0, 0.0], cholesky([1.0 ρ; ρ 1.0]).L, 0.0)
        θ = chains(StableRNG(35), t, 1000, 4)
        e = @test_logs (:warn, r"ridge fallback") bridgesampling(StableRNG(36), t, θ)
        @test e.flags == [:proposal]
        t = Gaussian(zeros(20), LowerTriangular(Matrix(1.0I, 20, 20)), 0.0)
        θ = chains(StableRNG(37), t, 30, 1)
        e = @test_logs (:warn, r"diagonal fallback") match_mode = :any bridgesampling(
            StableRNG(38), t, θ
        )
        @test :proposal in e.flags
        # No condition number was computed, and none is printed.
        @test_logs (
            :warn,
            r"^the proposal used the diagonal fallback \(15 fitting draws for 20 parameters\)$",
        ) match_mode = :any bridgesampling(StableRNG(38), t, θ)
        θ = chains(StableRNG(37), t, 100, 1)
        e = bridgesampling(StableRNG(38), t, θ; warn=false)
        @test e.proposal.covariance === :full
        @test !(:proposal in e.flags)
    end

    @testset "Overlap and weight share" begin
        θ = chains(StableRNG(39), STDNORMAL, 1000, 4)
        # The proposal 10 standard deviations away: almost no overlap, and a few posterior
        # draws carry the denominator.
        far = NormalProposal([10.0], fill(1.0, 1, 1))
        e = @test_logs (:warn, r"poor overlap") (:warn, r"a few draws dominate") match_mode =
            :any bridgesampling(StableRNG(40), STDNORMAL, θ; proposal=far)
        @test e.overlap < 0.01
        @test e.max_weight_share > 0.2
        @test :overlap in e.flags && :weight_share in e.flags
        # Three standard deviations away: poor but usable, both quiet.
        near = NormalProposal([3.0], fill(1.0, 1, 1))
        e = @test_nowarn bridgesampling(StableRNG(40), STDNORMAL, θ; proposal=near)
        @test 0.01 < e.overlap < 0.5
        @test e.max_weight_share < 0.2
        # The thresholds are keywords.
        e = bridgesampling(
            StableRNG(40),
            STDNORMAL,
            θ;
            proposal=near,
            overlap_limit=0.5,
            weight_share_limit=1e-4,
            warn=false,
        )
        @test :overlap in e.flags && :weight_share in e.flags
    end

    @testset "Chain discrepancy and R-hat" begin
        # Two modes, one chain in each. With weights 0.3 and 0.7 the per-chain estimates
        # disagree; R-hat fires as well.
        t = Mixture(1, 2.0, 0.3, 0.0)
        θ = draws_by_mode(StableRNG(41), t, 1000)
        e = @test_logs (:warn, r"per-chain") (:warn, r"R-hat") match_mode = :any bridgesampling(
            StableRNG(42), t, θ
        )
        @test e.chain_discrepancy > 4
        @test :chain_discrepancy in e.flags && :rhat in e.flags
        # Undetected by the per-chain estimates: modes of equal shape and weight, one per
        # chain. Each chain gives the same estimate; only R-hat fires.
        t = Mixture(1, 2.0, 0.5, 0.0)
        θ = draws_by_mode(StableRNG(41), t, 1000)
        e = @test_logs (:warn, r"R-hat") bridgesampling(StableRNG(42), t, θ)
        @test e.chain_discrepancy < 4
        @test e.flags == [:rhat]
        @test e.rhat_max > 1.5
        # Healthy chains: both quiet.
        θ = chains(StableRNG(43), STDNORMAL, 1000, 4)
        e = @test_nowarn bridgesampling(StableRNG(44), STDNORMAL, θ)
        @test e.chain_discrepancy < 4
        @test e.rhat_max < 1.05
        e = bridgesampling(
            StableRNG(44),
            STDNORMAL,
            θ;
            chain_discrepancy_limit=0.0,
            rhat_limit=1.0,
            warn=false,
        )
        @test :chain_discrepancy in e.flags && :rhat in e.flags
    end

    @testset "Undefined values fire their flags" begin
        # R-hat: the first parameter alternates between −0.5 and 0.5, so its folded draws
        # are constant and its R-hat is NaN; the second is shifted by 10 in the second
        # chain, far above the limit. The proposal equals the target, so every bridge term
        # is equal and the other diagnostics are quiet.
        θ = Array{Float64}(undef, 1000, 2, 2)
        θ[:, :, 1] .= repeat([-0.5, 0.5], 500)
        θ[:, :, 2] .= randn(StableRNG(49), 1000, 2) .+ [0.0 10.0]
        t = Gaussian([0.0, 0.0], LowerTriangular(Matrix(1.0I, 2, 2)), 0.0)
        g = NormalProposal([0.0, 0.0], Matrix(1.0I, 2, 2))
        r = BayesFactors.MCMCDiagnosticTools.rhat(θ; kind=:rank)
        @test isnan(r[1]) && r[2] > 1.5
        e = @test_logs (:warn, r"R-hat is undefined \(NaN\) for parameter\(s\) \[1\]") bridgesampling(
            StableRNG(50), t, θ; proposal=g
        )
        @test e.flags == [:rhat]
        @test e.rhat_max == r[2]
        # Without the shift, the undefined R-hat alone still fires.
        θ[:, :, 2] .= randn(StableRNG(49), 1000, 2)
        e = bridgesampling(StableRNG(50), t, θ; proposal=g, warn=false)
        @test e.flags == [:rhat] && e.rhat_max < 1.05
        # Chain discrepancy: as in `bridge.jl`, a target that differs from the proposal at
        # one draw per chain. At the middle draw of the first chain its MCSE, hence its NSE,
        # is NaN; the pooled NSE is finite.
        θ = randn(StableRNG(51), 21, 2, 1)
        g = NormalProposal([0.0], fill(1.0, 1, 1))
        e = @test_logs (:warn, r"per-chain estimates could not be compared") bridgesampling(
            StableRNG(52), Spiked([θ[11, 1, 1], θ[3, 2, 1]]), θ; proposal=g
        )
        @test isfinite(logevidence(e)) && isfinite(nse(e))
        @test isnan(e.chain_nse[1]) && isnan(e.chain_discrepancy)
        @test e.flags == [:chain_discrepancy]
    end

    @testset "Integer-valued parameter" begin
        t = Gaussian([0.0, 0.0], LowerTriangular(Matrix(1.0I, 2, 2)), 0.0)
        θ = chains(StableRNG(45), t, 1000, 4)
        θ[:, :, 2] .= round.(3 .* θ[:, :, 2])
        e = @test_logs (:warn, r"integer") match_mode = :any bridgesampling(
            StableRNG(46), t, θ
        )
        @test e.integer_params == [2]
        @test :integer in e.flags
        θ = chains(StableRNG(45), t, 1000, 4)
        e = @test_nowarn bridgesampling(StableRNG(46), t, θ)
        @test isempty(e.integer_params)
    end

    @testset "Large NSE" begin
        θ = chains(StableRNG(47), STDNORMAL, 100, 4)
        g = NormalProposal([4.0], fill(1.0, 1, 1))
        e = @test_logs (:warn, r"large numerical standard error") match_mode = :any bridgesampling(
            StableRNG(48), STDNORMAL, θ; proposal=g
        )
        @test nse(e) > 0.1
        @test :nse in e.flags
        e = @test_nowarn bridgesampling(StableRNG(48), STDNORMAL, θ)
        @test nse(e) < 0.1
        e = bridgesampling(StableRNG(48), STDNORMAL, θ; nse_limit=0.0, warn=false)
        @test e.flags == [:nse]
    end

    @testset "warn = false" begin
        t = Mixture(1, 2.0, 0.5, 0.0)
        θ = draws_by_mode(StableRNG(41), t, 1000)
        e = @test_nowarn bridgesampling(StableRNG(42), t, θ; warn=false)
        @test e.flags == [:rhat]
        @test occursin("flags: rhat", sprint(show, MIME("text/plain"), e))
    end
end
