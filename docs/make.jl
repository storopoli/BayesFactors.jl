using Documenter
using DocumenterCitations
using BayesFactors

DocMeta.setdocmeta!(BayesFactors, :DocTestSetup, :(using BayesFactors); recursive=true)

bib = CitationBibliography(joinpath(@__DIR__, "src", "refs.bib"); style=:authoryear)

makedocs(;
    modules=[BayesFactors],
    sitename="BayesFactors.jl",
    authors="Jose Storopoli",
    format=Documenter.HTML(;
        canonical="https://storopoli.github.io/BayesFactors.jl", edit_link="main"
    ),
    pages=[
        "Home" => "index.md",
        "Bridge sampling" => "bridgesampling.md",
        "Turing models" => "turing.md",
        "Comparing models" => "comparison.md",
        "Savage-Dickey" => "savagedickey.md",
        "Default tests" => "tests.md",
        "Diagnostics" => "diagnostics.md",
        "Method" => "method.md",
        "API" => "api.md",
    ],
    checkdocs=:exports,
    plugins=[bib],
)

deploydocs(; repo="github.com/storopoli/BayesFactors.jl", devbranch="main")
