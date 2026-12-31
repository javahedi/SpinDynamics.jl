#!/usr/bin/env julia

using LinearAlgebra
using Random
using SpinDynamics
using ITensorMPS
using Plots

# ------------------------------------------------------------
# Specific heat and susceptibility of the spin-1/2 Heisenberg chain
#
# Four methods, as in the study of the spin-1 chain by M. Faridfar and J. Vahedi,
# J. Supercond. Nov. Magn. 35, 519 (2022):
#   - finite-temperature Lanczos (FTLM) and KPM for a ring of 18 sites
#   - matrix product states (purification) for the infinite chain, from the difference
#     of two open chains
#   - modified spin-wave theory for a ring of 400 sites
#
# The data are also saved as a CSV file. Takes a few minutes.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_thermodynamics.jl
# ------------------------------------------------------------

BLAS.set_num_threads(1)

T = [0.05:0.025:0.5; 0.55:0.05:1.0; 1.1:0.1:2.0]
β = 1 ./ T

ring = XXZChain(18; boundary=:periodic, basis=false)
ftlm = @time thermodynamics(ring, β; method=:ftlm, samples=20, rng=Xoshiro(1))
kpm = @time thermodynamics(ring, β; method=:kpm, samples=20, rng=Xoshiro(2))
waves = thermodynamics(XXZChain(400; boundary=:periodic, basis=false), β; method=:msw)

# The ends contribute the same to both open chains, so the difference is the bulk value,
# as long as the correlation length is much shorter than the chains.
warm = T .>= 0.2
short, long = map((24, 48)) do L
    chain = XXZChain(L; basis=false)
    @time thermodynamics(chain, β[warm]; method=:purification, dt=0.1, cutoff=1e-9)
end
bulk(key) = (48 .* long[key] .- 24 .* short[key]) ./ 24

function panel(key, label; kwargs...)
    p = plot(T, waves[key]; label="spin waves", color=:gray, linewidth=2,
             xlabel="Temperature T/J", ylabel=label, kwargs...)
    plot!(p, T[warm], bulk(key); label="purification, infinite chain", color=1, linewidth=2)
    plot!(p, T, ftlm[key]; ribbon=ftlm.error[key], label="FTLM, L = 18", color=2, linewidth=2)
    scatter!(p, T, kpm[key]; yerror=kpm.error[key], label="KPM, L = 18", color=3,
             markersize=3)
    return p
end

outfile = joinpath(@__DIR__, "thermodynamics_L18")
savefig(plot(panel(:specific_heat, "Specific heat per site"),
             panel(:susceptibility, "Susceptibility per site"; legend=:bottomright);
             layout=(1, 2), size=(1200, 450), margin=7Plots.mm), outfile * ".png")

open(outfile * ".csv", "w") do io
    println(io, "T,method,L,specific_heat,specific_heat_error,susceptibility,susceptibility_error")
    for (name, L, r) in (("ftlm", 18, ftlm), ("kpm", 18, kpm), ("msw", 400, waves),
                         ("purification", 24, short), ("purification", 48, long))
        for i in eachindex(r.β)
            println(io, join((round(1 / r.β[i]; digits=6), name, L, r.specific_heat[i],
                              r.error.specific_heat[i], r.susceptibility[i],
                              r.error.susceptibility[i]), ","))
        end
    end
end
println("Saved figure and data to: ", outfile, ".png and .csv")
