# NSE calibration: over 200 replications, the variance of the estimates divided by the mean
# squared NSE lies in 0.6 to 1.6, and the mean error is within 3 standard errors of zero.
# The target is cheap so that the replication count stays at 200.

@testset "NSE calibration" begin
    t = Skew([0.3, 0.3], LowerTriangular(Matrix(Diagonal([1.5, 1.5]))), 0.7, 0.7, 2.0)
    nrep = 200
    cases = (
        ("iid", rng -> chains(rng, t, 500, 4)),
        ("AR(1), ϕ = 0.9", rng -> sample_ar1(rng, t, 1000, 4, 0.9)),
    )
    for (name, gen) in cases, fitting in (:split, :independent)
        @testset "$name, $fitting fitting draws" begin
            err = zeros(nrep)
            se = zeros(nrep)
            for r in 1:nrep
                rng = StableRNG(10_000 + r)
                θ = gen(rng)
                # Independent fitting draws: a second set from the same generator.
                proposal = if fitting === :split
                    NormalProposal()
                else
                    F = reshape(gen(rng), :, size(θ, 3))
                    NormalProposal(vec(mean(F; dims=1)), cov(F))
                end
                e = bridgesampling(rng, t, θ; proposal, warn=false)
                err[r] = logevidence(e) - exact_logz(t)
                se[r] = nse(e)
            end
            ratio = var(err) / mean(abs2, se)
            z = mean(err) / (std(err) / sqrt(nrep))
            @info "NSE calibration: $name, $fitting fitting draws" ratio z rms_nse = sqrt(
                mean(abs2, se)
            )
            @test 0.6 <= ratio <= 1.6
            @test abs(z) <= 3
        end
    end
end
