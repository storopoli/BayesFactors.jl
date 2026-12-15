"""
    BayesFactors

Marginal likelihoods by bridge sampling, Bayes factors and posterior model probabilities,
and default Bayesian tests.
"""
module BayesFactors

using LinearAlgebra: LinearAlgebra, Diagonal, LowerTriangular, Symmetric
using LinearAlgebra: cholesky, eigvals, issuccess, ldiv!, lmul!
using LogDensityProblems: LogDensityProblems
using LogExpFunctions: logaddexp, logsumexp
using MCMCDiagnosticTools: MCMCDiagnosticTools
using Random: Random, AbstractRNG, randn!
using Statistics: Statistics, mean, median, var

export AbstractEvidence, LogEvidence, BridgeEstimate, NormalProposal
export bridgesampling, logevidence, nse

include("evidence.jl")
include("proposals.jl")
include("nse.jl")
include("diagnostics.jl")
include("bridge.jl")

end
