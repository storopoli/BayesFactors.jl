# Numerical standard error (Frühwirth-Schnatter 2004; Gronau et al. 2017).
#
# With p̂ = q / p̂(y), the bridge terms are f₁ = p̂ / (s₁ p̂ + s₂ g) at the proposal draws and
# f₂ = g / (s₁ p̂ + s₂ g) at the posterior draws. The relative mean squared error of p̂(y) is
#
#     RE² = Var(f₁) / (N₂ mean(f₁)²) + (mcse(f₂) / mean(f₂))²,
#
# the first term for the independent proposal draws, the second for the posterior draws,
# whose autocorrelation `mcse` accounts for. The NSE of log p̂(y) is √RE².

# f₁ at the proposal draws and f₂ at the posterior draws, given u = l − log p̂(y).
_f1(u, logs1, logs2) = exp(u - logaddexp(logs1 + u, logs2))
_f2(u, logs1, logs2) = exp(-logaddexp(logs1 + u, logs2))

# Variance term of one sum, 0 when all terms are equal, decided before any ESS call.
function _proposal_term(f1::AbstractVector{Float64})
    allequal(f1) && return 0.0
    return var(f1) / (length(f1) * mean(f1)^2)
end

function _posterior_term(f2::AbstractMatrix{Float64})
    allequal(f2) && return 0.0
    se = MCMCDiagnosticTools.mcse(f2; kind=Statistics.mean)
    return (se / mean(f2))^2
end

# NSE and overlap for the evaluation l1 (draws, chains) and the proposal l2.
function _nse_overlap(
    l1::AbstractMatrix{Float64}, l2::AbstractVector{Float64}, logz, logs1, logs2
)
    f1 = [_f1(l - logz, logs1, logs2) for l in l2]
    f2 = [_f2(l - logz, logs1, logs2) for l in l1]
    re2 = _proposal_term(f1) + _posterior_term(f2)
    # Overlap with equal weights, an estimate of ∫ 2 p g / (p + g) ≤ 1. With the
    # iteration's weights it would tend to ∫ p = 1 as s₁ → 0, whatever the overlap.
    overlap = mean(l -> _f1(l - logz, log(0.5), log(0.5)), l2)
    return (; nse=sqrt(re2), overlap)
end
