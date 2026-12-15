using BayesFactors
using Aqua
using LinearAlgebra
using LogDensityProblems
using StableRNGs
using Statistics
using Test

include("testmodels.jl")

# Accuracy policy: |estimate − exact| ≤ 5 nse + floor, with nse below a cap per case.
function test_accuracy(e, exact; cap, floor=0.01)
    @test isfinite(logevidence(e))
    @test nse(e) <= cap
    @test abs(logevidence(e) - exact) <= 5 * nse(e) + floor
end

@testset "BayesFactors" begin
    include("bridge.jl")
    include("rbridge.jl")
    include("nse.jl")
    include("diagnostics.jl")
    include("comparison.jl")
    include("defaulttests.jl")
    include("aqua.jl")
end
