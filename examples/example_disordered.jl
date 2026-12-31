#!/usr/bin/env julia

using LinearAlgebra
using Random
using SpinDynamics
using Statistics
using Plots

# ------------------------------------------------------------
# Quench of a disordered spin chain with long-range couplings
#
# Spins at random positions r with XX couplings 1/|r_i - r_j|^α, starting from the Néel
# state. The exact evolution is compared with DTWA and with cluster TWA for two choices
# of the clusters. See A. Braemer, J. Vahedi, M. Gärttner, Phys. Rev. B 110, 054204 (2024).
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_disordered.jl
# ------------------------------------------------------------

N = 12                  # spins
filling = 0.1           # fraction of the lattice sites that hold a spin
α = 3
realizations = 40
samples = 300
times = 0.0:2.0:100.0

function disordered_chain(rng)
    r = sort!(randperm(rng, round(Int, N / filling))[1:N])
    hopping = long_range_hopping(N, (i, j) -> 0.5 / abs(r[i] - r[j])^α)
    return build_model(N; hopping, nup=N ÷ 2)
end

up = isodd.(1:N)
sign = ifelse.(up, 1, -1)
pairs = [CartesianIndex(i, j) for j in 1:N for i in 1:(j - 1)]

function exact(model)
    ψ = complex(neel_state(model))
    M, S = zeros(length(times)), zeros(length(times))
    for k in eachindex(times)
        k > 1 && (ψ = time_evolve(model, ψ, step(times)))
        M[k] = 2 * dot(sign, magnetization_per_site(ψ, model)) / N
        S[k] = mean(entanglement_entropy(ψ, model; sites=[p[1], p[2]], α=2) for p in pairs)
    end
    return M, S
end

function semiclassical(r)
    M = [2 * dot(sign, r.spins[3, :, k]) / N for k in eachindex(times)]
    S = [mean(r.pair_entropy[pairs, k]) for k in eachindex(times)]
    return M, S
end

methods = [
    "exact" => (model, rng) -> exact(model),
    "DTWA" => (model, rng) ->
        semiclassical(dtwa(model, up, times; samples, rng, pair_entropy=true)),
    "cTWA, neighbouring sites" => (model, rng) ->
        semiclassical(ctwa(model, up, times; samples, rng, pair_entropy=true)),
    "cTWA, RG clusters" => (model, rng) ->
        semiclassical(ctwa(model, up, times; clusters=rg_clusters(model), samples, rng,
                           pair_entropy=true)),
]

# Every method sees the same random positions.
models = [disordered_chain(Xoshiro(n)) for n in 1:realizations]
p1 = plot(xlabel="Time", ylabel="Staggered magnetization",
          title="XX chain, N = $N, α = $α, filling $filling")
p2 = plot(xlabel="Time", ylabel="Rényi-2 entropy of two spins", legend=false,
          title="Average over $realizations random arrangements")
styles = [(:black, :solid), (1, :dash), (2, :dashdot), (3, :dash)]
for ((label, method), (color, linestyle)) in zip(methods, styles)
    results = Vector{Any}(undef, realizations)
    @time label Threads.@threads for n in 1:realizations
        results[n] = method(models[n], Xoshiro(n))
    end
    plot!(p1, times, mean(first.(results)); label, color, linestyle, linewidth=2)
    plot!(p2, times, mean(last.(results)); color, linestyle, linewidth=2)
end

outfile = joinpath(@__DIR__, "disordered.png")
savefig(plot(p1, p2; size=(1200, 450), margin=6Plots.mm), outfile)
println("Saved figure to: ", outfile)
