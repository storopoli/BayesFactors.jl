# Diagnostics of a bridge sampling estimate. Every threshold below is a heuristic, set
# against the failure targets in the test suite, and exposed as a keyword of
# `bridgesampling`.

const DEFAULT_LIMITS = (;
    overlap_limit=0.01,
    weight_share_limit=0.2,
    chain_discrepancy_limit=4.0,
    rhat_limit=1.05,
    nse_limit=0.1,
)

# The threshold keywords as Float64, each finite and ≥ 0.
function _check_limits(limits::NamedTuple)
    converted = map(Float64, limits)
    for (name, value) in pairs(converted)
        (isfinite(value) && value >= 0) ||
            throw(ArgumentError("`$name` must be finite and ≥ 0, got $value"))
    end
    return converted
end

# Largest term's share of the numerator and of the denominator sum at the final ρ.
function _max_weight_share(x1, x2, logs1, logs2, ρ)
    t2 = @. x2 - logaddexp(logs1 + x2, logs2 + ρ)
    t1 = @. -logaddexp(logs1 + x1, logs2 + ρ)
    share(t) = exp(maximum(t) - logsumexp(t))
    return max(share(t2), share(t1))
end

# Parameters whose values are all integers.
function _integer_params(θ::Array{Float64,3})
    return [k for k in axes(θ, 3) if all(isinteger, view(θ, :, :, k))]
end

# The largest R-hat over the parameters where it is defined (NaN if it is defined for none),
# and the parameters where it is NaN, as for draws whose distances from their median are all
# equal.
function _rhat_max(θ::Array{Float64,3})
    r = MCMCDiagnosticTools.rhat(θ; kind=:rank)
    undefined = findall(isnan, r)
    defined = filter(!isnan, r)
    return (; rhat_max=isempty(defined) ? NaN : maximum(defined), rhat_undefined=undefined)
end

# Largest |ℓ̂ⱼ − ℓ̂| / nseⱼ over chains j. NaN for one chain, where it is not defined, and
# NaN for several chains when some chain's estimate or NSE could not be computed; `_flags`
# tells the two apart by the number of chains.
function _chain_discrepancy(logz, chain_logz, chain_nse)
    length(chain_logz) < 2 && return NaN
    (all(isfinite, chain_logz) && !any(isnan, chain_nse)) || return NaN
    return maximum(zip(chain_logz, chain_nse)) do (lz, se)
        δ = abs(lz - logz)
        return δ == 0 ? 0.0 : δ / se
    end
end

# Flags in a fixed order, and the warning text for each. Every comparison is written so that
# a NaN value fires the flag rather than passing it.
function _flags(r, limits)
    flags = Symbol[]
    msgs = String[]
    function flag!(s, msg)
        push!(flags, s)
        push!(msgs, msg)
        return nothing
    end
    if r.failure !== nothing
        flag!(:failed, "bridge sampling failed: $(r.failure)")
        return flags, msgs
    end
    r.converged || flag!(
        :convergence,
        "the bridge iteration did not reach |Δ log r| < tol after " *
        "$(_plural(r.iterations, "iteration")), including the bisection fallback",
    )
    if r.proposal.covariance in (:ridge, :diagonal)
        why = if isnan(r.proposal.cond)
            "$(r.nfit) fitting draws for $(r.nparams) parameters"
        else
            "correlation matrix condition number $(round(r.proposal.cond; sigdigits=3)), " *
            "$(r.nfit) fitting draws for $(r.nparams) parameters"
        end
        flag!(:proposal, "the proposal used the $(r.proposal.covariance) fallback ($why)")
    end
    r.overlap >= limits.overlap_limit || flag!(
        :overlap,
        "poor overlap between proposal and posterior: estimated overlap " *
        "$(round(r.overlap; sigdigits=2)) < overlap_limit = $(limits.overlap_limit)",
    )
    r.max_weight_share <= limits.weight_share_limit || flag!(
        :weight_share,
        "a few draws dominate the estimate: the largest term carries " *
        "$(round(r.max_weight_share; sigdigits=2)) of its sum " *
        "> weight_share_limit = $(limits.weight_share_limit)",
    )
    if r.nchains >= 2 && isnan(r.chain_discrepancy)
        flag!(
            :chain_discrepancy,
            "the per-chain estimates could not be compared: the estimate or the NSE of " *
            "some chain is not finite",
        )
    elseif r.chain_discrepancy > limits.chain_discrepancy_limit
        flag!(
            :chain_discrepancy,
            "the per-chain estimates disagree: one chain's log evidence differs from the " *
            "pooled one by $(round(r.chain_discrepancy; sigdigits=3)) times its NSE " *
            "> chain_discrepancy_limit = $(limits.chain_discrepancy_limit)",
        )
    end
    if !isempty(r.rhat_undefined)
        flag!(
            :rhat,
            "R-hat is undefined (NaN) for parameter(s) $(r.rhat_undefined), so the " *
            "chains cannot be checked for agreement in them" *
            (
                if isnan(r.rhat_max)
                    ""
                else
                    "; maximum R-hat over the other parameters $(round(r.rhat_max; sigdigits=4))"
                end
            ),
        )
    elseif !(r.rhat_max <= limits.rhat_limit)
        flag!(
            :rhat,
            "the chains disagree: maximum R-hat $(round(r.rhat_max; sigdigits=4)) " *
            "> rhat_limit = $(limits.rhat_limit)",
        )
    end
    isempty(r.integer_params) || flag!(
        :integer,
        "parameter(s) $(r.integer_params) take only integer values; bridge sampling " *
        "needs continuous parameters",
    )
    r.nse <= limits.nse_limit || flag!(
        :nse,
        "large numerical standard error: $(round(r.nse; sigdigits=2)) " *
        "> nse_limit = $(limits.nse_limit)",
    )
    return flags, msgs
end

_plural(n, word) = string(n, " ", word, n == 1 ? "" : "s")
