#!/usr/bin/env julia

using SpinDynamics
using Plots

# ------------------------------------------------------------
# S⁺S⁻, S⁻S⁺ and SᶻSᶻ spectra of a magnetized Heisenberg chain
#
# In a magnetic field, lowering a spin, raising a spin and measuring Sᶻ create
# different excitations. Without a field and a magnetization, all three agree up to
# a factor of 2.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_transverseSqw.jl
# ------------------------------------------------------------

L = 16
nup = 11                    # magnetization per site (nup - L/2) / L

chain(nup; hz=0.0) = XXZChain(L; hz, nup, boundary=:periodic)
energy(nup) = first(groundstate(chain(nup)))

# The field for which this magnetization has the lowest energy. H contains +hz Σ Sᶻ,
# so spins point up for hz < 0.
hz = (energy(nup - 1) - energy(nup + 1)) / 2
model = chain(nup; hz)
_, ψ0 = groundstate(model)

q = [momenta(model); 2π]
ω = range(0.0, 3.5; length=300)

panels = map([(:zz, "SᶻSᶻ"), (:pm, "S⁺S⁻"), (:mp, "S⁻S⁺")]) do (component, name)
    S = @time dynamical_structure_factor(model, ψ0, q, ω; component, eta=0.08)
    # At q = 0, SᶻSᶻ only has the elastic peak of the uniform magnetization.
    component === :zz && (S[[1, end], :] .= 0)
    # The strongest peaks saturate the color scale, so that the continua are visible.
    heatmap(q, ω, S'; clims=(0, 0.3maximum(S)), xlabel="q", ylabel="ω", title=name,
            xticks=([0, π, 2π], ["0", "π", "2π"]))
end

outfile = joinpath(@__DIR__, "transverse_sqw_L$L.png")
savefig(plot(panels...; layout=(1, 3), size=(1500, 420), margin=7Plots.mm), outfile)
println("Saved figure to: ", outfile)
