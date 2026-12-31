#!/usr/bin/env julia

using SpinDynamics
using ITensorMPS
using LinearAlgebra
using Plots

# ------------------------------------------------------------
# S(q, ω) of a 100-site Heisenberg chain with matrix product states
#
# Left:   correlations ⟨Sᶻⱼ(t) Sᶻ_c⟩ spreading from the center of the chain.
# Middle: their Fourier transform S(q, ω), with the exact edges of the
#         two-spinon continuum of the infinite chain.
# Right:  the same method against exact Lanczos for a 12-site chain.
#
# The long chain takes about 40 minutes. Two threads are enough for it, because
# the chain has two central sites.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=4 examples/example_mpsSqw.jl
# ------------------------------------------------------------

BLAS.set_num_threads(1)     # the sources already run in parallel

chain(L; kwargs...) = XXZChain(L; nup=L ÷ 2, kwargs...)
ω = collect(0.0:0.02:4.0)

# Short chain, with every site as a source: same quantity as from Lanczos
short = chain(12)
q_short = [π / 3, 2π / 3, π]
_, ψ_exact = groundstate(short)
exact = dynamical_structure_factor(short, ψ_exact, q_short, ω; eta=0.2, broaden=:gauss)
_, ψ = groundstate(short; method=:dmrg)
@time tdvp = dynamical_structure_factor(
    short, ψ, q_short, ω; eta=0.2, tmax=25, sources=:all)
println("Largest deviation from exact: ", maximum(abs, tdvp - exact))

# Long chain, with the two central sites as sources
long = chain(100; basis=false)
@time _, ψ = groundstate(long; method=:dmrg, cutoff=1e-9, maxdim=[20, 50, 100, 200])
@time C = spin_correlations(long, ψ; tmax=40, outputlevel=1)
q = collect(range(0, 2π; length=201))
S = dynamical_structure_factor(long, C, q, ω; eta=0.1)

p1 = heatmap(
    (1:long.L) .- C.sources[1], C.times, real.(C.values[:, 1, :])';
    xlabel="Distance from the source", ylabel="Time × J",
    title="Correlations in space and time, L = $(long.L)", color=:balance, clims=(-0.03, 0.03),
)
v = π / 2                                   # spinon velocity
plot!(p1, [-v * 30, 0, v * 30], [30, 0, 30]; color=:black, linestyle=:dash, label="",
      xlims=(-49, 50), ylims=(0, 40))

p2 = heatmap(
    q, ω, S';
    xlabel="q", ylabel="ω / J", title="S(q, ω), L = $(long.L)", color=:viridis,
    clims=(0, 0.6), xticks=([0, π, 2π], ["0", "π", "2π"]),
)
plot!(p2, q, (π / 2) .* abs.(sin.(q)); color=:white, linestyle=:dash, label="")
plot!(p2, q, π .* abs.(sin.(q ./ 2)); color=:white, linestyle=:dash, label="",
      xlims=(0, 2π), ylims=(0, 4))

p3 = plot(; xlabel="ω / J", ylabel="S(q, ω)", title="TDVP (dots) and Lanczos, L = $(short.L)")
for (k, name) in enumerate(("π/3", "2π/3", "π"))
    plot!(p3, ω, exact[k, :]; color=k, linewidth=2, label="q = $name")
    scatter!(p3, ω[1:8:end], tdvp[k, 1:8:end]; color=k, markersize=4, label="")
end

outfile = joinpath(@__DIR__, "mps_sqw_L$(long.L).png")
savefig(plot(p1, p2, p3; layout=(1, 3), size=(1700, 480), left_margin=10Plots.mm,
             bottom_margin=10Plots.mm, top_margin=4Plots.mm, titlefontsize=13,
             guidefontsize=12, tickfontsize=11, legendfontsize=11, dpi=130), outfile)
println("Saved figure to: ", outfile)
