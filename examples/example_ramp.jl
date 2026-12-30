#!/usr/bin/env julia

using LinearAlgebra
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Ramp of the Ising coupling in the XXZ chain, from the XX point (Jz = 0)
# through the transition at Jz = 1 into the antiferromagnet (Jz = 2)
#
# Left:    energy above the instantaneous ground state during the ramp.
# Right:   what remains at the end, against the duration of the ramp.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_ramp.jl
# ------------------------------------------------------------

L = 12
Jz_final = 2.0

ramp(τ) = XXZChain(L; Jz=t -> Jz_final * t / τ, nup=L ÷ 2)

energy(ψ, model) = real(dot(ψ, apply_H!(similar(ψ), ψ, model)))

# Ground-state energies on a grid of Jz; H(t) returns the model at time t
s = range(0, 1; length=41)
E0 = [groundstate(ramp(1.0)(x))[1] for x in s]
ψ0 = ComplexF64.(groundstate(ramp(1.0)(0.0))[2])

function excess_energy(τ)
    H = ramp(τ)
    ψ = ψ0
    excess = [energy(ψ, H(0.0)) - E0[1]]
    for k in 2:length(s)
        ψ = time_evolve(H, ψ, (s[k-1] * τ, s[k] * τ))
        push!(excess, energy(ψ, H(s[k] * τ)) - E0[k])
    end
    return excess ./ L
end

p1 = plot(xlabel="Jz(t)", ylabel="Excess energy per site", title="During the ramp",
          legend=:topleft)
for τ in (1, 4, 16)
    plot!(p1, Jz_final .* s, excess_energy(τ); label="τ = $τ", linewidth=2)
end
vline!(p1, [1.0]; label="transition", color=:gray, linestyle=:dash)

durations = 2.0 .^ (-1:0.5:6)
final = @time [last(excess_energy(τ)) for τ in durations]
p2 = plot(durations, final; marker=:circle, linewidth=2, label="", xscale=:log10,
          yscale=:log10, xlabel="Ramp duration τ", ylabel="Final excess energy per site",
          title="After the ramp")

outfile = joinpath(@__DIR__, "ramp_L$L.png")
savefig(plot(p1, p2; layout=(1, 2), size=(1000, 400), margin=6Plots.mm), outfile)
println("Saved figure to: ", outfile)
