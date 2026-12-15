# The extension with FlexiChains 0.7, whose `VNChain` is keyed by FlexiChains' own
# `VarName`. Turing 0.49 needs FlexiChains 0.6, so this environment has no Turing: the
# chain is built from exact posterior draws with DynamicPPL, keyed by DynamicPPL's
# `VarName` as Turing would key it, then upgraded. Run from the repository root, after
# `julia --project=test/flexichains07 -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`:
#     julia --project=test/flexichains07 test/flexichains07/runtests.jl

using BayesFactors
using AbstractMCMC: AbstractMCMC
using Distributions: Gamma, Poisson
using DynamicPPL: DynamicPPL, @model, InitFromParams, ParamsWithStats
using FlexiChains: FlexiChains, FlexiChain, Parameter
using SpecialFunctions: loggamma
using StableRNGs: StableRNG
using Test

@model function gammapoisson(y, α, θ)
    λ ~ Gamma(α, θ)
    for i in eachindex(y)
        y[i] ~ Poisson(λ)
    end
end

@testset "FlexiChains 0.7" begin
    @test pkgversion(FlexiChains) >= v"0.7"
    y = [2, 1, 0, 3, 2, 4, 1, 2, 3, 1, 0, 2]
    α, θ = 3.0, 0.5
    n, S = length(y), sum(y)
    exact =
        -sum(loggamma.(y .+ 1)) - α * log(θ) - loggamma(α) + loggamma(α + S) -
        (α + S) * log(1 / θ + n)
    model = gammapoisson(y, α, θ)

    # Exact posterior draws, 4 chains of 1000.
    λ = rand(StableRNG(1), Gamma(α + S, 1 / (1 / θ + n)), 1000, 4)
    pws = map(l -> ParamsWithStats(InitFromParams((; λ=l), nothing), model), λ)
    old = AbstractMCMC.from_samples(FlexiChain{DynamicPPL.VarName}, pws)
    new = FlexiChains.upgrade(old)
    @test old isa FlexiChain{DynamicPPL.VarName}
    @test new isa FlexiChains.VNChain
    @test !(new isa FlexiChain{<:DynamicPPL.VarName})
    @test eltype(FlexiChains.parameters(old)) != eltype(FlexiChains.parameters(new))

    e_old = bridgesampling(StableRNG(2), model, old)
    e_new = bridgesampling(StableRNG(2), model, new)
    @test logevidence(e_new) === logevidence(e_old)
    @test nse(e_new) === nse(e_old)
    @test isempty(e_new.flags)
    @test nse(e_new) <= 0.02
    @test abs(logevidence(e_new) - exact) <= 5 * nse(e_new) + 0.01

    # The guards still apply after the conversion.
    @test_throws ArgumentError bridgesampling(gammapoisson(y .+ 1, α, θ), new)
    sym = FlexiChain{Symbol}(10, 1, Dict(Parameter(:λ) => rand(StableRNG(3), 10)))
    @test_throws ArgumentError bridgesampling(model, sym)

    # `logdensities` would replace the recomputed log densities: rejected on the method for
    # the 0.7 chain as on the others.
    lj = parent(old[FlexiChains.Extra(:logjoint)])
    calls = (
        c -> bridgesampling(model, c; logdensities=lj),
        c -> bridgesampling(StableRNG(4), model, c; logdensities=lj),
    )
    for chain in (old, new), f in calls
        err = try
            f(chain)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("`logdensities`", err.msg)
    end
end
