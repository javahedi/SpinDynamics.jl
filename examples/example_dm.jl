#!/usr/bin/env julia

using SpinDynamics
using Plots

# ------------------------------------------------------------
# Dzyaloshinskii–Moriya interaction D ẑ⋅(Sᵢ × Sⱼ)
#
# Left and middle: one flipped spin in a polarized chain. With nearest neighbours only, a
# rotation of the spins removes D, and the spin spreads symmetrically. With long-range
# couplings, D gives it a preferred direction.
# Right: S⁺S⁻ spectrum of a ring. It differs between q and -q.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_dm.jl
# ------------------------------------------------------------

D = 1.0

L = 23
center = (L + 1) ÷ 2
times = 0.0:0.1:7.0
panels = map([("nearest neighbours", r -> r == 1 ? 1.0 : 0.0),
              ("couplings 1 / r²", r -> 1 / r^2)]) do (name, f)
    couplings(strength) = long_range_hopping(L, (i, j) -> strength * f(j - i))
    model = build_model(L; hopping=couplings(0.5), dm=couplings(D), nup=1)
    ψ0 = ComplexF64.(model.states .== UInt64(1) << (center - 1))
    n = reduce(hcat, [magnetization_per_site(time_evolve(model, ψ0, t), model) .+ 0.5
                      for t in times])
    left, right = sum(n[1:(center - 1), end]), sum(n[(center + 1):end, end])
    println(name, ": left ", round(left; digits=3), ", right ", round(right; digits=3))
    heatmap((1:L) .- center, times, n'; clims=(0, 0.4), xlabel="site", ylabel="time",
            title=name)
end

ring = XXZChain(16; D, nup=8, boundary=:periodic)
E0, ψ0 = groundstate(ring)
q = [momenta(ring) .- π; π]
ω = range(0.0, 4.5; length=300)
S = dynamical_structure_factor(ring, ψ0, q, ω; component=:pm, eta=0.1)
push!(panels, heatmap(q ./ π, ω, S'; clims=(0, 0.4maximum(S)), xlabel="q / π", ylabel="ω",
                      title="S⁺S⁻, ring of 16 spins"))

outfile = joinpath(@__DIR__, "dm.png")
savefig(plot(panels...; layout=(1, 3), size=(1500, 420), margin=7Plots.mm, dpi=150), outfile)
println("Saved figure to: ", outfile)
