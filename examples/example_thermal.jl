#!/usr/bin/env julia

using LinearAlgebra
using Random
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Finite temperature with quantum typicality
#
# Left:            thermal energy against exact diagonalization.
# Middle, right:   S(q, ω) of the Heisenberg chain, hot and cold.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_thermal.jl
# ------------------------------------------------------------

rng = Xoshiro(1)

energy(ψ, model) = real(dot(ψ, apply_H!(similar(ψ), ψ, model)))

# Energy per site from all eigenvalues of a small chain
small = XXZChain(10; nup=5, boundary=:periodic)
N = length(small.states)
H = zeros(N, N)
for j in 1:N
    H[:, j] = apply_H!(zeros(N), Float64.(1:N .== j), small)
end
E = eigvals(Symmetric(H))
function exact_energy(T)
    p = exp.(-(E .- E[1]) ./ T)
    return dot(p, E) / sum(p) / small.L
end

temperatures = 0.1:0.2:3.0
averages = [
    thermal_average(energy, small, 1 / T; samples=20, rng) for T in temperatures
]

p1 = plot(0.05:0.01:3.0, exact_energy; label="exact", linewidth=2,
          xlabel="Temperature", ylabel="Energy per site", title="L = $(small.L)",
          legend=:bottomright)
scatter!(p1, temperatures, [a.value / small.L for a in averages];
         yerror=[a.error / small.L for a in averages], label="typicality, 20 samples")

# Dynamical structure factor
model = XXZChain(12; nup=6, boundary=:periodic)
q = [momenta(model); 2π]
ω = range(-3.0, 4.0; length=200)

function spectrum(β)
    S = @time dynamical_structure_factor(model, q, ω; β, eta=0.12, samples=4, rng)
    return heatmap(q, ω, S'; xlabel="q", ylabel="ω", title="S(q, ω), T = $(1 / β)",
                   xticks=([0, π, 2π], ["0", "π", "2π"]))
end

outfile = joinpath(@__DIR__, "thermal_L$(model.L).png")
savefig(plot(p1, spectrum(0.2), spectrum(4.0); layout=(1, 3), size=(1500, 420),
             margin=7Plots.mm), outfile)
println("Saved figure to: ", outfile)
