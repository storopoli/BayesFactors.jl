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

# Log evidence 0: the model has no data.
@model positive() = x ~ Exponential()

# Uses x[1] only; a chain with a two-element x has a value that the model ignores.
@model function firstonly(y)
    x = Vector{Float64}(undef, 1)
    x[1] ~ Exponential(2.0)
    return y ~ Normal(x[1], 1.0)
end

# The size of b depends on the sign of a.
@model function varsize()
    a ~ Normal()
    k = a > 0 ? 2 : 3
    return b ~ MvNormal(zeros(k), 1.0)
end
@model mvnormal(k) = x ~ MvNormal(zeros(k), 1.0)

@model function float32prior(y)
    μ ~ Normal(0.0f0, 1.0f0)
    z ~ filldist(Normal(0.0f0, 1.0f0), 2)
    for i in eachindex(y)
        y[i] ~ Normal(μ + z[1] - z[2], 0.01)
    end
end

# The likelihood of y ~ Normal(μ, 1) added by hand, with and without its constant.
@model function addlogprob(y)
    μ ~ Normal()
    @addlogprob! logpdf(Normal(μ, 1.0), y)
end
@model function addlogprob_unnormalised(y)
    μ ~ Normal()
    @addlogprob! -(y - μ)^2 / 2
end

# A large constant in the log joint.
@model function offset(y)
    μ ~ Normal()
    y ~ Normal(μ, 1.0)
    @addlogprob! -1e9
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

    @testset "Float32 prior parameters" begin
        # The draws are Float64 and must not be rounded to the Float32 of the priors:
        # rounded, they changed the log joint by more than the tolerance.
        y = [0.31, 0.29, 0.305]
        draws = [
            (0.3 + 0.001 * sin(i), [0.1 + 0.01 * cos(i), 0.1 + 0.01 * sin(2i)]) for i in 1:5
        ]
        @test all(d -> Float64(Float32(d[1])) != d[1], draws)
        # `filldist` builds an MvNormal with Float32 parameters, which Distributions
        # evaluates partly in Float32: its term is taken from Distributions, at the
        # Float64 draw.
        function expect(i, _)
            μ, z = draws[i]
            lp =
                lnormal(μ, 0.0, 1.0) +
                logpdf(filldist(Normal(0.0f0, 1.0f0), 2), z) +
                sum(yk -> lnormal(yk, μ + z[1] - z[2], 0.01), y)
            return [μ; z], lp
        end
        m = float32prior(y)
        c = knownchain(m, [(; μ, z) for (μ, z) in draws])
        ex = test_extraction(m, c, expect)
        @test ex.θ[:, 1, :] == stack(d -> [d[1]; d[2]], draws; dims=1)
    end

    @testset "@addlogprob!" begin
        # The term enters the log density as written: with its normalising constant it
        # is the likelihood of y ~ Normal(μ, 1); without, every log density and the log
        # evidence are higher by log(2π)/2, and nothing detects it.
        y = 0.7
        μs = [0.3, -0.2, 1.1]
        expect(i, _) = [μs[i]], lnormal(μs[i], 0.0, 1.0) + lnormal(y, μs[i], 1.0)
        m = addlogprob(y)
        ex = test_extraction(m, knownchain(m, [(; μ) for μ in μs]), expect)
        mu = addlogprob_unnormalised(y)
        exu = extract(mu, knownchain(mu, [(; μ) for μ in μs]))
        @test exu.θ == ex.θ
        @test exu.lp ≈ ex.lp .+ log(2π) / 2 rtol = 1e-12
        # Exact posterior draws: μ | y ~ Normal(y/2, 1/√2), evidence Normal(0, √2) at y.
        μ = rand(StableRNG(21), Normal(y / 2, sqrt(0.5)), 1_000, 2)
        exact = lnormal(y, 0.0, sqrt(2.0))
        for (model, target) in ((m, exact), (mu, exact + log(2π) / 2))
            e = bridgesampling(StableRNG(22), model, knownchain(model, map(μ -> (; μ), μ)))
            test_accuracy(e, target; cap=0.02)
            @test isempty(e.flags)
        end
    end

    @testset "Sizes of chain values" begin
        # A chain key that holds more values than the model reads: x has two elements,
        # the model uses x[1]. The chain has no stored logjoint, which would catch it.
        xs = [[0.5 + 0.1i, 1.0 + 0.2i] for i in 1:40]
        bare = AbstractMCMC.from_samples(
            VNChain, [VarNamedTuple((; x)) for x in xs, _ in 1:1]
        )
        @test FlexiChains.parameters(bare) == [@varname(x)]
        @test throws_argerror(
            () -> bridgesampling(StableRNG(1), firstonly(0.5), bare; warn=false),
            "2 values for `x` at draw 1 of chain 1",
            "reads 1",
        )
        # Quiet: a model that reads both.
        ex = quietly(() -> extract(elementwise(0.5), bare))
        @test ex.θ[:, 1, :] ≈ log.(stack(xs; dims=1)) rtol = 1e-12
        @test thrown(() -> extract(vectorvalued(0.5), bare)) === nothing
        # A chain from a model with three elements, for a model with two.
        three = AbstractMCMC.from_samples(
            VNChain, [VarNamedTuple((; x=[x; 2.0])) for x in xs, _ in 1:1]
        )
        @test throws_argerror(() -> extract(elementwise(0.5), three), "3 values for `x`")
        # With x as one variable, the model reads all three, and its distribution has
        # two.
        @test throws_argerror(
            () -> extract(vectorvalued(0.5), three), "draw 1 of chain 1", "does not have"
        )

        # The size of b changes between posterior draws.
        vals = [(; a=0.5 + 0.3 * abs(sin(i)), b=[sin(i), cos(i)]) for i in 1:40]
        m = varsize()
        @test thrown(() -> extract(m, knownchain(m, vals))) === nothing
        vals[7] = (; a=-0.5, b=[0.1, 0.2, 0.3])
        @test throws_argerror(
            () -> extract(m, knownchain(m, vals)),
            "3 values for `b` at draw 7 of chain 1",
            "reads 2",
        )
        # The same size at every posterior draw, another size at some proposal draws.
        vals = [(; a=0.01 + 0.05 * abs(sin(i)), b=[sin(i), cos(i)]) for i in 1:40]
        @test throws_argerror(
            () -> bridgesampling(
                StableRNG(1), m, knownchain(m, vals); nproposal=2_000, warn=false
            ),
            "another size at a proposal draw",
        )
        # A multivariate variable whose size in the chain is not the model's.
        for (k, l) in ((2, 3), (3, 2))
            c = knownchain(mvnormal(l), [(; x=fill(0.1i, l)) for i in 1:5])
            @test throws_argerror(
                () -> extract(mvnormal(k), c), "draw 1 of chain 1", "does not have the size"
            )
        end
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
        # A non-finite stored value: `Inf <= Inf` held, and +Inf passed the comparison.
        for bad in (Inf, -Inf, NaN)
            d[Extra(:logjoint)] = copy(lj)
            d[Extra(:logjoint)][3, 2] = bad
            @test throws_argerror(
                () -> extract(m, VNChain(40, 2, d)), "`logjoint` $bad at draw 3 of chain 2"
            )
        end
        # Draws whose stored value is `missing` are not checked; the others are.
        mlj = Matrix{Union{Missing,Float64}}(missing, 40, 2)
        dm = Dict{Any,AbstractMatrix}(d)
        dm[Extra(:logjoint)] = mlj
        other = meanscale() | (; y=1.5)
        @test extract(other, VNChain(40, 2, dm)).θ == extract(m, c).θ
        mlj[5, 1] = lj[5, 1]
        @test throws_argerror(
            () -> extract(other, VNChain(40, 2, dm)),
            "at 1 of 80 draws",
            "draw 5 of chain 1",
        )
        @test thrown(() -> extract(m, VNChain(40, 2, dm))) === nothing
    end

    @testset "Stored logjoint of large magnitude" begin
        # The tolerance is relative, capped at 1e-4: a log joint near -1e9 admitted a
        # difference of 10 before the cap.
        mo = offset(1.0)
        co = knownchain(mo, [(; μ=sin(i + 3j)) for i in 1:40, j in 1:2])
        lj = parent(co[Extra(:logjoint)])
        @test all(<(-1e9 + 10), lj)
        @test thrown(() -> extract(mo, co)) === nothing
        d = Dict(k => copy(parent(co[k])) for k in keys(co))
        d[Extra(:logjoint)][4, 1] += 1e-3
        @test throws_argerror(
            () -> extract(mo, VNChain(40, 2, d)), "at 1 of 80 draws", "draw 4 of chain 1"
        )
    end

    @testset "Empty chain" begin
        @test throws_argerror(() -> bridgesampling(m, c[iter = 1:0]), "no draws")
        @test throws_argerror(() -> bridgesampling(m, c[chain = Int[]]), "no draws")
    end

    @testset "`logdensities` (rejected)" begin
        # x ~ Exponential() has log evidence 0. The stored logjoint lacks the
        # log-Jacobian log(x) of the unconstrained scale; passed as `logdensities`, it
        # replaced the recomputed values and moved the estimate by about 0.2.
        mx = positive()
        cx = knownchain(mx, map(x -> (; x), rand(StableRNG(31), Exponential(), 1_000, 2)))
        lj = parent(cx[Extra(:logjoint)])
        calls = (
            () -> bridgesampling(mx, cx; logdensities=lj),
            () -> bridgesampling(StableRNG(1), mx, cx; logdensities=lj),
            () -> bridgesampling(StableRNG(1), mx, cx; logdensities=nothing, warn=false),
            () -> bridgesampling(StableRNG(1), mx, nothing; logdensities=lj),
        )
        for f in calls
            @test throws_argerror(f, "`logdensities`", "log-Jacobian")
        end
        e = bridgesampling(StableRNG(32), mx, cx)
        test_accuracy(e, 0.0; cap=0.02)
        @test isempty(e.flags)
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
