"""
    BayesFactors

Marginal likelihoods by bridge sampling, Bayes factors and posterior model probabilities,
and default Bayesian tests.
"""
module BayesFactors

using Distributions: Distributions
using LinearAlgebra: LinearAlgebra, Diagonal, LowerTriangular, Symmetric
using LinearAlgebra: cholesky, eigvals, issuccess, ldiv!, lmul!
using LogDensityProblems: LogDensityProblems
using LogExpFunctions: log1pexp, logaddexp, logistic, logit, logsumexp
using MCMCDiagnosticTools: MCMCDiagnosticTools
using QuadGK: quadgk
using Random: Random, AbstractRNG, randn!
using SpecialFunctions: logbeta
using Statistics: Statistics, mean, median, std, var

export AbstractEvidence, LogEvidence, BridgeEstimate, AbstractProposal, NormalProposal
export bridgesampling, logevidence, nse
export AbstractBayesFactor, BayesFactor, SavageDickeyEstimate, ModelProbabilities
export bayesfactor, logbf, posterior_probabilities, savagedickey
export ttestbf, proportionbf, correlationbf

include("evidence.jl")
include("proposals.jl")
include("nse.jl")
include("diagnostics.jl")
include("bridge.jl")
include("comparison.jl")
include("savagedickey.jl")
include("tests/ttest.jl")
include("tests/proportion.jl")
include("tests/correlation.jl")

# Compile the default tests while the package is precompiled, so that the first call does
# not wait for the quadrature code to compile. Runs only when generating the cache.
if ccall(:jl_generating_output, Cint, ()) == 1
    ttestbf(; t=2.0, n1=10)
    ttestbf([0.1, 0.5, 0.9]; μ0=0.2)
    ttestbf([0.1, 0.5, 0.9], [0.3, 1.2])
    proportionbf(3, 10)
    correlationbf([0.1, 0.5, 0.9], [0.3, 1.2, 0.4])
end

end
