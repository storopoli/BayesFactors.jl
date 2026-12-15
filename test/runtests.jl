using BayesFactors
using Aqua
using Test

@testset "BayesFactors" begin
    @testset "Package loads" begin
        @test BayesFactors isa Module
    end

    include("aqua.jl")
end
