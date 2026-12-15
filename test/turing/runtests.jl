# Tests of the Turing extension. Run from the repository root, after
# `julia --project=test/turing -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'`:
#     julia --project=test/turing test/turing/runtests.jl

using Turing
using BayesFactors
using AbstractMCMC: AbstractMCMC
using Aqua
using DynamicPPL: DynamicPPL, InitFromParams, ParamsWithStats, VarNamedTuple
using FlexiChains: FlexiChains, FlexiChain, Parameter, Extra, VNChain
using LinearAlgebra: Symmetric, logdet, I
using LogDensityProblems: LogDensityProblems
using LogExpFunctions: logit
using Logging: Logging
using MCMCChains: MCMCChains
using SpecialFunctions: loggamma, logbeta
using StableRNGs: StableRNG
using Statistics: mean
using Test

Turing.setprogress!(false)

const EXT = Base.get_extension(BayesFactors, :BayesFactorsFlexiChainsExt)

# Accuracy policy: |estimate − exact| ≤ 5 nse + floor, with nse below a cap per case.
function test_accuracy(e, exact; cap, floor=0.01)
    @test isfinite(logevidence(e))
    @test nse(e) <= cap
    @test abs(logevidence(e) - exact) <= 5 * nse(e) + floor
end

@testset "BayesFactors Turing extension" begin
    @testset "Loading" begin
        # `using Turing, BayesFactors` is enough: Turing depends on both triggers.
        @test EXT isa Module
    end
    include("extraction.jl")
    include("evidence.jl")
    @testset "Ambiguities and piracy" begin
        # Aqua checks ambiguities in a fresh process that does not load the extension,
        # so check the extension's methods here, with Turing loaded.
        amb = Test.detect_ambiguities(BayesFactors, EXT; recursive=true)
        @test isempty(amb)
        Aqua.test_piracies(EXT; treat_as_own=[BayesFactors.bridgesampling])
        Aqua.test_unbound_args(EXT)
        Aqua.test_undefined_exports(EXT)
        Aqua.test_all(BayesFactors)
    end
end
