#!/usr/bin/env julia

using LinearAlgebra
using SpecialFunctions: besselj0
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Periodically driven (Floquet) spin chains
#
# Left:    heating of an interacting chain in an oscillating staggered field,
#          for several drive frequencies.
# Right:   quasienergies of one magnon in a shaken tilt. The drive rescales the
#          hopping by the Bessel function J₀(K/Ω), which stops the magnon at
#          K/Ω ≈ 2.405 (dynamical localization).
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_floquet.jl
# ------------------------------------------------------------

energy(ψ, model) = real(dot(ψ, apply_H!(similar(ψ), ψ, model)))

# Heating of a chain with nearest- and next-nearest-neighbour exchange. The energy is
# that of the chain without the drive, which is also the average of H(t) over one period.
L = 12
bonds = [[(i, i + 1, 1.0) for i in 1:(L - 1)]; [(i, i + 2, 0.5) for i in 1:(L - 2)]]
chain = build_model(L; nup=L ÷ 2, zz=bonds, hopping=[(i, j, J / 2) for (i, j, J) in bonds])
staggered = build_model(L; nup=L ÷ 2, onsite_field=[(-1.0)^i for i in 1:L])
E0, ψ0 = groundstate(chain)

# Mean energy of all states: infinite temperature
diagonal = [apply_H!(zeros(length(ψ0)), Float64.(eachindex(ψ0) .== j), chain)[j]
            for j in eachindex(ψ0)]
E∞ = sum(diagonal) / length(diagonal)

p1 = plot(xlabel="Time", ylabel="Energy per site", title="Heating, L = $L",
          legend=(0.62, 0.45))
for Ω in (2.0, 3.0, 5.0)
    T = 2π / Ω
    H = DrivenModel(chain, (t -> cos(Ω * t)) => staggered)
    periods = round(Int, 60 / T)
    E = @time stroboscopic((ψ, _) -> energy(ψ, chain), H, ψ0, T, periods; tol=1e-6)
    plot!(p1, T .* (0:periods), E ./ L; label="Ω = $Ω", linewidth=2)
end
hline!(p1, [E∞ / L]; label="infinite temperature", color=:gray, linestyle=:dash)

# Quasienergies of one magnon
M = 16
Ω = 20.0
magnon = XXZChain(M; Jz=0.0, nup=1)
tilt = build_model(M; nup=1, onsite_field=(1:M) .- (M + 1) / 2)

ratios = 0:0.1:6
quasienergies = @time stack(ratios) do x
    H = DrivenModel(magnon, (t -> x * Ω * cos(Ω * t)) => tilt)
    floquet_spectrum(H, 2π / Ω).quasienergies
end

p2 = scatter(ratios, quasienergies'; color=1, markersize=2, markerstrokewidth=0,
             label=["quasienergies" fill("", 1, M - 1)], xlabel="K / Ω",
             ylabel="Quasienergy", title="One magnon in a shaken tilt")
edge(x) = cos(π / (M + 1)) * abs(besselj0(x))
plot!(p2, 0:0.02:6, [edge, x -> -edge(x)]; color=2, linewidth=1.5,
      label=["±cos(π/$(M + 1)) |J₀(K/Ω)|" ""])

outfile = joinpath(@__DIR__, "floquet.png")
savefig(plot(p1, p2; layout=(1, 2), size=(1000, 400), margin=6Plots.mm), outfile)
println("Saved figure to: ", outfile)
