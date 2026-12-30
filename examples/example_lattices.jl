#!/usr/bin/env julia

using SpinDynamics
using Plots

# ------------------------------------------------------------
# S(q, ω) of a ladder and a square lattice, S(q) of a triangular lattice
#
# All three are spin-1/2 Heisenberg antiferromagnets with periodic boundaries (the rungs
# of the ladder are open).
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_lattices.jl
# ------------------------------------------------------------

# With `saturate` below 1, the strongest peaks saturate the color scale, so that weaker
# ones are visible.
intensity_map(x, ω, S; saturate=1, kwargs...) = heatmap(
    x, ω, S'; clims=(0, saturate * maximum(S)), color=:viridis, ylabel="ω / J", kwargs...)

# Ladder with rungs twice as strong as the legs. The momentum along the rungs is 0 or π.
L = 8
Jrung = 2.0
ladder = XXZModel(Ladder(L; boundary=:periodic); Jxy=(1.0, Jrung), Jz=(1.0, Jrung), nup=L)
_, ψ = groundstate(ladder)

kx = 2π .* (0:L) ./ L
ω = range(0.0, 6.0; length=300)
ladder_panels = map([(0.0, "0"), (π, "π")]) do (ky, name)
    S = @time dynamical_structure_factor(ladder, ψ, [(k, ky) for k in kx], ω; eta=0.1)
    intensity_map(kx, ω, S; title="S(q, ω), ladder with $L rungs, q⊥ = $name",
                  xlabel="q along the legs", xticks=([0, π, 2π], ["0", "π", "2π"]))
end

# Square lattice, along a path through the momenta that fit on the 4 × 4 cluster
square = XXZModel(SquareLattice(4, 4; boundary=:periodic); nup=8)
_, ψ = groundstate(square)
path = [(0, 0), (π/2, 0), (π, 0), (π, π/2), (π, π), (π/2, π/2), (0, 0)]
S = @time dynamical_structure_factor(square, ψ, path, ω; eta=0.1)
square_panel = intensity_map(
    1:length(path), ω, S; saturate=0.3, title="S(q, ω), square lattice, 4 × 4", xlabel="q",
    xticks=([1, 3, 5, 7], ["(0,0)", "(π,0)", "(π,π)", "(0,0)"]))

# Triangular lattice: the static structure factor for any momentum
triangular = XXZModel(TriangularLattice(3, 6; boundary=:periodic); nup=9)
_, ψ = groundstate(triangular)
qs = range(-1.7π, 1.7π; length=121)
Sq = structure_factor(triangular, ψ, [(qx, qy) for qy in qs for qx in qs])
triangular_panel = heatmap(
    qs ./ π, qs ./ π, permutedims(reshape(Sq, length(qs), :)); aspect_ratio=:equal,
    clims=(0, maximum(Sq)), color=:viridis, title="S(q), triangular lattice, 3 × 6",
    xlabel="qx / π", ylabel="qy / π",
    xlims=(-1.7, 1.7), ylims=(-1.7, 1.7), xticks=-1:1, yticks=-1:1)
# The corners of the Brillouin zone, where 120° order would show up
corners = [(4/3 * cospi(n / 3), 4/3 * sinpi(n / 3)) for n in 0:6]
plot!(triangular_panel, corners; color=:white, linewidth=1.5, label="")

outfile = joinpath(@__DIR__, "lattices.png")
savefig(plot(ladder_panels..., square_panel, triangular_panel;
             layout=(2, 2), size=(1000, 800), margin=5Plots.mm, titlelocation=:left,
             titlefontsize=13, guidefontsize=12, tickfontsize=11, dpi=150), outfile)
println("Saved figure to: ", outfile)
