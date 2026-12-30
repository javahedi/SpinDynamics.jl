#!/usr/bin/env julia

using LinearAlgebra
using Random
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Semiclassical dynamics with DTWA and cluster TWA
#
# Left:  accuracy, for a Néel state in a short chain that can be solved exactly.
# Right: reach, for 144 spins with dipolar couplings on a square lattice.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_semiclassics.jl
# ------------------------------------------------------------

rng = Xoshiro(1)

# Staggered magnetization after a quench from the Néel state
L = 12
chain = XXZChain(L; nup=L ÷ 2)
times = 0.0:0.1:5.0
sign = [(-1)^(i + 1) for i in 1:L]
staggered(Sz) = dot(sign, Sz) / L

exact = [
    staggered(magnetization_per_site(time_evolve(chain, neel_state(chain), t), chain))
    for t in times
]
semiclassical(r) = [staggered(r.spins[3, :, k]) for k in eachindex(times)]

up = isodd.(1:L)
@time single = dtwa(chain, up, times; samples=4000, rng)
@time cluster = ctwa(chain, up, times; cluster_size=4, samples=1000, rng)

p1 = plot(times, exact; label="exact", color=:black, linewidth=2, xlabel="Time",
          ylabel="Staggered magnetization", title="Heisenberg chain, L = $L")
plot!(p1, times, semiclassical(single); label="DTWA", linewidth=2, linestyle=:dash)
plot!(p1, times, semiclassical(cluster); label="cTWA, clusters of 4", linewidth=2,
      linestyle=:dot)

# Dipolar XY model on a square lattice: couplings J / r³ between all pairs
n = 12
sites = vec([(x, y) for x in 1:n, y in 1:n])
distance(i, j) = hypot((sites[i] .- sites[j])...)
lattice = build_model(
    n^2;
    hopping=long_range_hopping(n^2, (i, j) -> -0.5 / distance(i, j)^3),
    basis=false,
)

# All spins start along x; the total spin shrinks as the spins get correlated.
along_x = repeat([1.0, 0.0, 0.0], 1, n^2)
lattice_times = 0.0:0.1:4.0
@time r = dtwa(lattice, along_x, lattice_times; samples=200, rng)

Sx = [sum(r.spins[1, :, k]) / n^2 for k in eachindex(lattice_times)]
p2 = plot(lattice_times, Sx; label="DTWA", linewidth=2, xlabel="Time",
          ylabel="⟨Sˣ⟩ per site", title="Dipolar XY model, $n × $n sites")

outfile = joinpath(@__DIR__, "semiclassics.png")
savefig(plot(p1, p2; size=(1200, 450), margin=6Plots.mm), outfile)
println("Saved figure to: ", outfile)
