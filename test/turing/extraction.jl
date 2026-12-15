# Extraction suite: chains with known draws, no sampler. Each case that should work is
# checked against a hand-computed transform and a hand-written log density on the
# unconstrained scale; each case that should not work must raise an ArgumentError.

# A chain from known parameter values, built as Turing builds one: each draw goes through
# `ParamsWithStats`, which records `:=` quantities and the log probabilities that Turing
# stores, and `from_samples` assembles the chain.
function knownchain(model, vals::AbstractMatrix)
    pws = map(v -> ParamsWithStats(InitFromParams(v, nothing), model), vals)
    return AbstractMCMC.from_samples(VNChain, pws)
end
knownchain(model, vals::AbstractVector) = knownchain(model, reshape(vals, :, 1))

# A chain from arrays, keyed as given, with no stored log probabilities. The empty
# skeletons are what FlexiChains itself stores for a chain built from an array; without
# them, a key that is not exactly a variable of the model (x[1] for x) is a MethodError
# inside FlexiChains.
function rawchain(pairs...)
    d = Dict(Parameter(vn) => reshape(v, size(v, 1), :) for (vn, v) in pairs)
    n, m = size(first(values(d)))
    return VNChain(n, m, d; structures=fill(VarNamedTuple(), n, m))
end

extract(model, chain) = EXT._extract(model, chain)

# DynamicPPL warns that it guesses the size of x when it reads x[1] and x[2] from a chain
# without a template for x.
quietly(f) = Logging.with_logger(f, Logging.NullLogger())

# The exception thrown by `f()`, or `nothing`.
function thrown(f)
    try
        f()
    catch e
        return e
    end
    return nothing
end
function throws_argerror(f, needles...)
    e = thrown(f)
    e isa ArgumentError || return false
    return all(n -> occursin(n, e.msg), needles)
end

# Hand-written log densities.
lnormal(x, μ, σ) = -log(2π) / 2 - log(σ) - (x - μ)^2 / (2σ^2)
lexponential(x, θ) = -log(θ) - x / θ

# Compares the extracted draws and log densities with the expected ones, draw by draw:
# `expect(i, j)` returns (θ, log density) for draw i of chain j.
function test_extraction(model, chain, expect)
    ex = extract(model, chain)
    n, m = size(chain)
    @test size(ex.θ)[1:2] == (n, m)
    for j in 1:m, i in 1:n
        θ, lp = expect(i, j)
        @test size(ex.θ, 3) == length(θ)
        @test ex.θ[i, j, :] ≈ θ rtol = 1e-12
        @test ex.lp[i, j] ≈ lp rtol = 1e-12
        @test LogDensityProblems.logdensity(ex.ldf, θ) ≈ lp rtol = 1e-12
        @test LogDensityProblems.logdensity(ex.checked, θ) ≈ lp rtol = 1e-12
    end
    return ex
end

@model function elementwise(y)
    x = Vector{Float64}(undef, 2)
    for i in 1:2
        x[i] ~ Exponential(2.0)
    end
    return y ~ Normal(x[1] + x[2], 1.0)
end

@model function vectorvalued(y)
    x ~ filldist(Exponential(2.0), 2)
    return y ~ Normal(x[1] + x[2], 1.0)
end

@model function simplex(c)
    w ~ Dirichlet([1.0, 2.0, 3.0])
    return c ~ Multinomial(sum(c), w)
end

@model function inner()
    s ~ Exponential(1.0)
    return s
end
@model function outer(y)
    a ~ to_submodel(inner())
    b ~ to_submodel(inner())
    return y ~ Normal(a + b, 1.0)
end

@model function colonequals(y)
    μ ~ Normal()
    d := 2μ
    return y ~ Normal(μ, 1.0)
end

@model function meanscale()
    μ ~ Normal()
    σ ~ Exponential()
    return y ~ Normal(μ, σ)
end

@model function withmissing(y)
    μ ~ Normal()
    for i in eachindex(y)
        y[i] ~ Normal(μ, 1.0)
    end
end

@model function discrete(x)
    k ~ Poisson(3.0)
    j ~ filldist(Bernoulli(0.3), 2)
    return x ~ Normal(k + sum(j), 1.0)
end

@model function branching(c)
    a ~ Normal(1.0, 0.5)
    if a > c
        b ~ Normal()
    end
    return 1.0 ~ Normal(a, 0.3)
end

@model function noisy(y)
    μ ~ Normal()
    return y ~ Normal(μ + 0.01 * rand(), 1.0)
end

@testset "Extraction suite" begin
    @testset "Elementwise and vector-valued variables" begin
        xs = [[0.5, 1.5], [1.0, 2.0], [0.2, 0.7]]
        y = 2.0
        function expect(i, _)
            x = xs[i]
            lp = sum(xk -> lexponential(xk, 2.0) + log(xk), x) + lnormal(y, sum(x), 1.0)
            return log.(x), lp
        end
        bykey = rawchain(@varname(x[1]) => first.(xs), @varname(x[2]) => last.(xs))
        # Turing stores x[1] and x[2] together as x.
        m = elementwise(y)
        c = knownchain(m, [(; x) for x in xs])
        @test FlexiChains.parameters(c) == [@varname(x)]
        test_extraction(m, c, expect)
        quietly(() -> test_extraction(m, bykey, expect))
        m = vectorvalued(y)
        c = knownchain(m, [(; x) for x in xs])
        @test FlexiChains.parameters(c) == [@varname(x)]
        test_extraction(m, c, expect)
        quietly(() -> test_extraction(m, bykey, expect))
    end

    @testset "Simplex" begin
        # Stick-breaking: z_k = w_k / (1 − Σ_{i<k} w_i), θ_k = logit(z_k) + log(K − k),
        # log-Jacobian Σ_k log(z_k (1 − z_k) (1 − Σ_{i<k} w_i)).
        α = [1.0, 2.0, 3.0]
        c = [2, 1, 4]
        ws = [[0.2, 0.3, 0.5], [0.1, 0.6, 0.3], [0.45, 0.45, 0.1]]
        function expect(i, _)
            w = ws[i]
            K = length(w)
            θ = zeros(K - 1)
            logjac = 0.0
            rest = 1.0
            for k in 1:(K - 1)
                z = w[k] / rest
                θ[k] = logit(z) + log(K - k)
                logjac += log(z) + log1p(-z) + log(rest)
                rest -= w[k]
            end
            ldir =
                loggamma(sum(α)) - sum(loggamma, α) +
                sum((α[k] - 1) * log(w[k]) for k in 1:K)
            lmult =
                loggamma(sum(c) + 1) - sum(ck -> loggamma(ck + 1), c) +
                sum(c[k] * log(w[k]) for k in 1:K)
            return θ, ldir + logjac + lmult
        end
        m = simplex(c)
        test_extraction(m, knownchain(m, [(; w) for w in ws]), expect)
    end

    @testset "Prefixed submodel" begin
        s = [(0.5, 1.5), (1.2, 0.3)]
        y = 1.0
        function expect(i, _)
            sa, sb = s[i]
            lp = -sa + log(sa) - sb + log(sb) + lnormal(y, sa + sb, 1.0)
            return [log(sa), log(sb)], lp
        end
        m = outer(y)
        c = knownchain(m, [(; a=(; s=sa), b=(; s=sb)) for (sa, sb) in s])
        @test FlexiChains.parameters(c) == [@varname(a.s), @varname(b.s)]
        test_extraction(m, c, expect)
    end

    @testset ":= quantity" begin
        μs = [0.3, -0.2, 1.1]
        y = 0.5
        expect(i, _) = [μs[i]], lnormal(μs[i], 0.0, 1.0) + lnormal(y, μs[i], 1.0)
        m = colonequals(y)
        c = knownchain(m, [(; μ) for μ in μs])
        # The chain stores d; it is not a parameter of the log density.
        @test Set(FlexiChains.parameters(c)) == Set([@varname(μ), @varname(d)])
        test_extraction(m, c, expect)
    end

    @testset "Conditioned and fixed variables" begin
        draws = [(0.3, 1.2), (-0.2, 0.7), (1.5, 2.0)]
        y = 1.0
        m = meanscale() | (; y)
        function expect(i, _)
            μ, σ = draws[i]
            lp = lnormal(μ, 0.0, 1.0) + lexponential(σ, 1.0) + log(σ) + lnormal(y, μ, σ)
            return [μ, log(σ)], lp
        end
        test_extraction(m, knownchain(m, [(; μ, σ) for (μ, σ) in draws]), expect)
        # A fixed σ has no prior term and is not a parameter.
        mf = DynamicPPL.fix(meanscale(), (; σ=0.5)) | (; y)
        expectf(i, _) =
            [draws[i][1]], lnormal(draws[i][1], 0.0, 1.0) + lnormal(y, draws[i][1], 0.5)
        test_extraction(mf, knownchain(mf, [(; μ) for (μ, _) in draws]), expectf)
    end

    @testset "Missing data and stored missing values" begin
        # A `missing` observation is a parameter of the model, stored as y[2].
        y = [1.0, missing]
        μs = [0.3, -0.4]
        y2 = [0.8, -1.1]
        function expect(i, _)
            lp =
                lnormal(μs[i], 0.0, 1.0) +
                lnormal(1.0, μs[i], 1.0) +
                lnormal(y2[i], μs[i], 1.0)
            return [μs[i], y2[i]], lp
        end
        m = withmissing(y)
        sampled = sample(StableRNG(1), m, Prior(), 3)
        @test Set(FlexiChains.parameters(sampled)) == Set([@varname(μ), @varname(y[2])])
        test_extraction(m, rawchain(@varname(μ) => μs, @varname(y[2]) => y2), expect)
        # A chain that stores `missing` for a parameter is rejected.
        c = rawchain(
            @varname(μ) => [0.3, -0.2], @varname(σ) => Union{Missing,Float64}[1.2, missing]
        )
        @test throws_argerror(
            () -> extract(meanscale() | (; y=1.0), c),
            "`missing`",
            "`σ`",
            "draw 2 of chain 1",
        )
    end

    @testset "Thinned and relabelled chain" begin
        m = meanscale() | (; y=1.0)
        vals = [(; μ=0.1 * (i + 7j), σ=1.0 + 0.05 * (i - j)) for i in 1:6, j in 1:2]
        full = knownchain(m, vals)
        # Every other iteration, iteration labels 104, 108, 112, chains swapped and
        # labelled 7 and 3.
        c = full[iter = 2:2:6, chain = [2, 1]]
        c = FlexiChains.renumber_chains(
            FlexiChains.renumber_iters(c, [104, 108, 112]), [7, 3]
        )
        @test FlexiChains.iter_indices(c) == [104, 108, 112]
        @test FlexiChains.chain_indices(c) == [7, 3]
        function expect(i, j)
            (; μ, σ) = vals[2i, 3 - j]
            lp = lnormal(μ, 0.0, 1.0) + lexponential(σ, 1.0) + log(σ) + lnormal(1.0, μ, σ)
            return [μ, log(σ)], lp
        end
        test_extraction(m, c, expect)
        # The evidence depends on positions only, not on labels.
        vals = [(; μ=sin(i + 3j), σ=exp(cos(2i + j) / 3)) for i in 1:40, j in 1:2]
        full = knownchain(m, vals)
        c = FlexiChains.renumber_chains(FlexiChains.renumber_iters(full, 101:2:179), [7, 3])
        e1 = bridgesampling(StableRNG(5), m, full; warn=false)
        e2 = bridgesampling(StableRNG(5), m, c; warn=false)
        @test logevidence(e1) === logevidence(e2)
        @test nse(e1) === nse(e2)
    end

    @testset "Discrete latent variable (rejected)" begin
        m = discrete(1.0)
        c = knownchain(m, [(; k=2, j=[true, false])])
        @test throws_argerror(() -> bridgesampling(m, c), "discrete", "k, j")
    end

    @testset "Thread-safe evaluation (rejected)" begin
        m = meanscale() | (; y=1.0)
        c = knownchain(m, [(; μ=0.3, σ=1.2), (; μ=-0.2, σ=0.7)])
        @test throws_argerror(
            () -> bridgesampling(DynamicPPL.setthreadsafe(m, true), c), "setthreadsafe"
        )
        @test extract(DynamicPPL.setthreadsafe(m, false), c).θ == extract(m, c).θ
    end

    @testset "Variables that depend on parameter values (rejected)" begin
        m = branching(0.0)
        # b is present at the first draw and absent at the second, and the reverse.
        c = knownchain(m, [(; a=0.5, b=0.1), (; a=-0.5)])
        @test throws_argerror(() -> extract(m, c), "draw 2 of chain 1")
        c = knownchain(m, [(; a=-0.5), (; a=0.5, b=0.1)])
        @test throws_argerror(() -> extract(m, c), "variables b")
        # Present at every posterior draw, absent at some proposal draws. The plain
        # LogDensityFunction ignores b there; the checked one is an error.
        m = branching(0.8)
        vals = [(; a=0.85 + 0.6 * abs(sin(i + 5j)), b=cos(i * j)) for i in 1:40, j in 1:2]
        c = knownchain(m, vals)
        ex = extract(m, c)
        @test isfinite(LogDensityProblems.logdensity(ex.ldf, [0.5, 0.0]))
        @test throws_argerror(
            () -> LogDensityProblems.logdensity(ex.checked, [0.5, 0.0]), "proposal draw"
        )
        @test throws_argerror(
            () -> bridgesampling(StableRNG(1), m, c; nproposal=2_000, warn=false),
            "absent at a proposal draw",
        )
        # Absent at every posterior draw, present at some proposal draws.
        m = branching(1.5)
        c = knownchain(m, [(; a=v.a) for v in vals])
        @test throws_argerror(
            () -> bridgesampling(StableRNG(1), m, c; nproposal=2_000, warn=false),
            "variable `b` at a proposal draw",
        )
    end
end

@testset "Guards" begin
    m = meanscale() | (; y=1.0)
    vals = [(; μ=sin(i + 3j), σ=exp(cos(2i + j) / 3)) for i in 1:40, j in 1:2]
    c = knownchain(m, vals)
    e = bridgesampling(StableRNG(1), m, c; warn=false)
    @test isfinite(logevidence(e))
    @test e.nparams == 2

    @testset "Variable missing from the chain" begin
        mz = DynamicPPL.fix(meanscale(), (; σ=1.0)) | (; y=1.0)
        cz = knownchain(mz, [(; μ=0.1i) for i in 1:3])
        @test throws_argerror(
            () -> bridgesampling(m, cz), "`σ`", "not sampled from this model"
        )
    end

    @testset "Chain variable missing from the model" begin
        mf = DynamicPPL.fix(meanscale(), (; σ=1.0)) | (; y=1.0)
        @test throws_argerror(() -> bridgesampling(mf, c), "variables σ")
    end

    @testset "Stored logjoint" begin
        # Fires: other data. Quiet: same data, and a chain without stored log
        # probabilities, which cannot be checked.
        @test throws_argerror(
            () -> bridgesampling(meanscale() | (; y=1.5), c),
            "differs from the `logjoint` stored",
            "at 80 of 80 draws",
        )
        @test haskey(c, Extra(:logjoint))
        @test thrown(() -> extract(m, c)) === nothing
        vnts = map(v -> VarNamedTuple(v), vals)
        bare = AbstractMCMC.from_samples(VNChain, vnts)
        @test !haskey(bare, Extra(:logjoint))
        @test extract(meanscale() | (; y=1.5), bare).θ == extract(m, c).θ
        # One draw changed by more than the tolerance.
        lj = parent(c[Extra(:logjoint)])
        d = Dict(k => copy(parent(c[k])) for k in keys(c))
        d[Extra(:logjoint)][3, 2] += 1e-6
        c1 = VNChain(40, 2, d)
        @test throws_argerror(() -> extract(m, c1), "at 1 of 80 draws", "draw 3 of chain 2")
        d[Extra(:logjoint)][3, 2] = lj[3, 2] * (1 + 1e-10)
        @test thrown(() -> extract(m, VNChain(40, 2, d))) === nothing
    end

    @testset "Log density spot check" begin
        # A model that is random given its parameters, in a chain without a stored
        # logjoint: only the spot check sees it.
        mn = noisy(0.5)
        cn = AbstractMCMC.from_samples(
            VNChain, [VarNamedTuple((; μ=sin(i + j))) for i in 1:40, j in 1:2]
        )
        @test throws_argerror(() -> bridgesampling(mn, cn), "Is the model random")
        ex = extract(m, c)
        @test EXT._spot_check(ex.ldf, ex.θ, ex.lp) === nothing
    end

    @testset "Unsupported chain types" begin
        sym = FlexiChain{Symbol}(40, 1, Dict(Parameter(:μ) => randn(StableRNG(1), 40)))
        @test throws_argerror(() -> bridgesampling(m, sym), "FlexiChain")
        @test throws_argerror(() -> bridgesampling(StableRNG(1), m, nothing), "Nothing")
        @test throws_argerror(() -> bridgesampling(m, randn(StableRNG(1), 40, 2)), "model")
        @test throws_argerror(
            () -> bridgesampling(StableRNG(1), m, randn(StableRNG(1), 40, 1, 2)), "model"
        )
        # Turing still samples into MCMCChains when asked to.
        mc = sample(StableRNG(1), m, Prior(), 40; chain_type=MCMCChains.Chains)
        @test mc isa MCMCChains.Chains
        @test throws_argerror(() -> bridgesampling(m, mc), "got a Chains")
    end

    @testset "Keywords pass through" begin
        e = bridgesampling(StableRNG(1), m, c; nproposal=500, split=false, warn=false)
        @test e.nproposal == 500
        @test e.nfit == 80
    end
end
