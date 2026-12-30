#!/usr/bin/env julia

using LinearAlgebra
using Random
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Entanglement entropy
#
# Left:    ground state of the periodic Heisenberg and XX chains for every block size,
#          against the conformal-field-theory form with central charge c = 1.
# Right:   growth of the half-chain entropy after a quench from the Néel state,
#          without and with random fields.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_entanglement.jl
# ------------------------------------------------------------

L = 18
blocks = 1:(L - 1)
# Calabrese-Cardy: S(l) = c/3 log(L/π sin(πl/L)) + const, here with c = 1
cft(l) = log(L / π * sin(π * l / L)) / 3

p1 = plot(xlabel="Block size l", ylabel="S(l)", title="Ground state, L = $L",
          legend=:bottom)
for (k, Jz) in enumerate((0.0, 1.0))
    model = XXZChain(L; Jz, nup=L ÷ 2, boundary=:periodic)
    _, ψ = groundstate(model)
    S = [entanglement_entropy(ψ, model; sites=1:l) for l in blocks]
    offset = S[L ÷ 2] - cft(L ÷ 2)
    scatter!(p1, blocks, S; label="Jz = $Jz", color=k)
    plot!(p1, 1:0.1:(L - 1), l -> cft(l) + offset; label="Jz = $Jz, c = 1 form", color=k)
end

# Quench
N = 12
times = [0.0; 10 .^ range(-1, 2; length=25)]

function entropy_growth(model)
    ψ = ComplexF64.(neel_state(model))
    S = [entanglement_entropy(ψ, model)]
    for k in 2:length(times)
        ψ = time_evolve(model, ψ, times[k] - times[k-1])
        push!(S, entanglement_entropy(ψ, model))
    end
    return S
end

function random_field_chain(W, rng)
    return build_model(N; nup=N ÷ 2, hopping=nn_hopping(N, 0.5), zz=nn_hopping(N, 1.0),
                       onsite_field=W .* (2 .* rand(rng, N) .- 1))
end

p2 = plot(xlabel="Time", ylabel="Half-chain entropy", title="Quench from the Néel state, L = $N",
          xscale=:log10, ylims=(0, 3.9), legend=:topleft)
rng = Xoshiro(1)
for (W, samples) in ((0.0, 1), (2.0, 30), (8.0, 30))
    S = @time sum(entropy_growth(random_field_chain(W, rng)) for _ in 1:samples) ./ samples
    plot!(p2, times[2:end], S[2:end]; linewidth=2, marker=:circle, markersize=3,
          label=W == 0 ? "no field" : "random fields in ±$W")
end

outfile = joinpath(@__DIR__, "entanglement.png")
savefig(plot(p1, p2; layout=(1, 2), size=(1000, 400), margin=6Plots.mm), outfile)
println("Saved figure to: ", outfile)
