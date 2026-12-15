using Documenter
using BayesFactors

DocMeta.setdocmeta!(BayesFactors, :DocTestSetup, :(using BayesFactors); recursive=true)

makedocs(;
    modules=[BayesFactors],
    sitename="BayesFactors.jl",
    authors="Jose Storopoli",
    format=Documenter.HTML(;
        canonical="https://storopoli.github.io/BayesFactors.jl", edit_link="main"
    ),
    pages=["Home" => "index.md", "API" => "api.md"],
    checkdocs=:exports,
)

deploydocs(; repo="github.com/storopoli/BayesFactors.jl", devbranch="main")
