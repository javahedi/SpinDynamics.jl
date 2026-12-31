#!/usr/bin/env julia

using SpinDynamics
using Plots
using Random

# ------------------------------------------------------------
# S(q, ω) at infinite temperature with DTWA and cluster TWA
#
# Left and middle: against exact spectra (quantum typicality) for 12 sites.
# Right:           a 32 × 32 square lattice, far beyond exact methods.
#
# The whole script takes about 6 minutes on four cores.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_semiclassicsSqw.jl
# ------------------------------------------------------------

ω = collect(0.0:0.05:4.0)

function compare(model, q, title; clusters)
    S(; kwargs...) = vec(dynamical_structure_factor(
        model, [q], ω; β=0, eta=0.2, rng=MersenneTwister(1), kwargs...))
    exact = S(; samples=30)
    p = plot(ω, exact; color=:black, linewidth=3, label="exact", title,
             xlabel="ω / J", ylabel="S(q, ω)", ylims=(0, 0.085))
    approximations = [("DTWA", S(; method=:dtwa, samples=20_000))]
    for n in clusters
        push!(approximations,
              ("cTWA, $n sites", S(; method=:ctwa, cluster_size=n, samples=8000, dt=0.05)))
    end
    for (k, (name, y)) in enumerate(approximations)
        plot!(p, ω, y; color=k, linewidth=2, linestyle=:dash, label=name)
        println(title, ", ", name, ": largest deviation ", maximum(abs, y - exact),
                ", largest value ", maximum(exact))
    end
    return p
end

@time p1 = compare(XXZChain(12; boundary=:periodic), π, "Chain, 12 sites, q = π"; clusters=(2, 4))
@time p2 = compare(XXZModel(SquareLattice(4, 3; boundary=:periodic)), (π, 0),
                   "Square lattice, 4 × 3, q = (π, 0)"; clusters=(3,))

# Large lattice, along a path through the Brillouin zone
large = XXZModel(SquareLattice(32, 32; boundary=:periodic); basis=false)
line(a, b) = [a .+ (b .- a) .* (k / 16) for k in 0:15]
path = [line((0, 0), (π, 0)); line((π, 0), (π, π)); line((π, π), (0, 0)); [(0.0, 0.0)]]
@time S = dynamical_structure_factor(
    large, path, ω; β=0, method=:dtwa, samples=8000, dt=0.03, eta=0.15, rng=MersenneTwister(1))
p3 = heatmap(
    0:48, ω, S'; color=:viridis, clims=(0, 0.15), title="DTWA, square lattice, 32 × 32",
    xlabel="q", ylabel="ω / J", xticks=([0, 16, 32, 48], ["(0,0)", "(π,0)", "(π,π)", "(0,0)"]),
)

outfile = joinpath(@__DIR__, "semiclassics_sqw.png")
savefig(plot(p1, p2, p3; layout=(1, 3), size=(1700, 480), left_margin=10Plots.mm,
             bottom_margin=10Plots.mm, top_margin=4Plots.mm, titlefontsize=13,
             guidefontsize=12, tickfontsize=11, legendfontsize=11, dpi=130), outfile)
println("Saved figure to: ", outfile)
