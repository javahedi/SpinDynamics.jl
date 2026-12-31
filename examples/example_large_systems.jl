#!/usr/bin/env julia

using SpinDynamics
using SpinDynamics.SpinModel: dimension
using LinearAlgebra
using Plots

# ------------------------------------------------------------
# Large Heisenberg chains with momentum, reflection and spin-flip symmetry
#
# Left:   memory of a ground-state calculation, with and without spatial symmetries
# Middle: ground-state energy against the exact result from the Bethe ansatz
# Right:  S(q, ω) of 32 sites
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_large_systems.jl
#
# This takes about 30 minutes on 4 cores. Set the number of sites of the right panel with an
# argument, such as 24, for a run of a few minutes.
# ------------------------------------------------------------

Lmax = isempty(ARGS) ? 32 : parse(Int, ARGS[1])

heisenberg(L) = XXZChain(L; nup=L ÷ 2, boundary=:periodic, basis=false)

# The sector of the ground state of an even chain
function ground_sector(L)
    even = L % 4 == 0
    return SymmetricModel(heisenberg(L); momentum=even ? 0 : π,
                          reflection=even ? 1 : -1, spinflip=even ? 1 : -1)
end

# Ground state of the Haldane–Shastry chain, which is close to that of the Heisenberg chain
function haldane_shastry(L)
    M = L ÷ 2
    scale = M^(-2 / (M - 1))        # the Néel state gets amplitude 1
    chord = [scale * 4 * sinpi(d / L)^2 for d in 1:(L - 1)]
    return function (s::UInt64)
        amplitude = iseven(count_ones(s & 0x5555555555555555)) ? 1.0 : -1.0
        while s != 0
            i = trailing_zeros(s)
            s &= s - 1
            rest = s
            while rest != 0
                amplitude *= chord[trailing_zeros(rest)-i]
                rest &= rest - 1
            end
        end
        return amplitude
    end
end

# Exact ground-state energy from the Bethe equations, solved with Newton's method
function bethe_energy(L)
    M = L ÷ 2
    I = [-(M - 1) / 2 + j for j in 0:(M - 1)]
    x = tan.(π .* I ./ L) ./ 2
    for _ in 1:50
        F = [2L * atan(2x[a]) - 2π * I[a] - 2sum(atan(x[a] - x[b]) for b in 1:M) for a in 1:M]
        K = [2 / (1 + (x[a] - x[b])^2) for a in 1:M, b in 1:M]
        J = K + Diagonal([4L / (1 + 4x[a]^2) - sum(K[a, :]) for a in 1:M])
        step = J \ F
        x -= step
        norm(step) < 1e-13 && break
    end
    return L / 4 - sum(2 / (1 + 4z^2) for z in x)
end

# --- Memory: 5 bytes per basis state for the sector, 8 for a fixed nup, and three vectors
sizes = 20:2:46
GB(bytes) = bytes / 2^30
fixed_nup = [GB((8 + 3 * 8) * binomial(L, L ÷ 2)) for L in sizes]
symmetric = [GB((5 + 3 * 8) * binomial(L, L ÷ 2) / 4L) for L in sizes]

memory_panel = plot(sizes, fixed_nup; label="fixed Sᶻ (estimate)", color=1, linewidth=2,
    linestyle=:dash, yscale=:log10, ylims=(1e-3, 1e5), xlabel="number of spins L",
    ylabel="memory (GiB)", title="Memory for the ground state", legend=:topleft,
    yticks=10.0 .^ (-3:5))
plot!(memory_panel, sizes, symmetric; label="all symmetries (estimate)", color=2,
      linewidth=2, linestyle=:dash)
for (memory, name) in ((16, "laptop, 16 GiB"), (512, "server, 512 GiB"))
    hline!(memory_panel, [memory]; color=:gray, linestyle=:dot, label="")
    annotate!(memory_panel, 20, 1.8memory, text(name, 8, :left, :gray))
end
# Peak memory of the whole process, measured on 4 cores with 15 GiB of memory. Only the energy
# was computed, which needs two vectors, with 40 sites in single precision. Julia itself
# takes about 0.5 GiB of it.
measured = [(32, 0.75), (36, 2.16), (40, 11.55)]
scatter!(memory_panel, first.(measured), last.(measured); color=2, markersize=6,
         label="all symmetries (measured)")

# --- Energy
energy_panel = plot(; xlabel="Lanczos steps", ylabel="E − E(Bethe ansatz)", yscale=:log10,
    ylims=(1e-14, 1), title="Ground-state energy", yticks=10.0 .^ (-14:2:0))
# Errors after each step, from runs on 4 cores that started from the state above. A step took
# 0.9 s, 22 s and 8 minutes. The run with 40 sites was stopped after 5 steps.
errors = [
    32 => [3.2e-02, 4.0e-03, 1.1e-03, 4.0e-04, 1.5e-04, 5.5e-05, 2.0e-05, 6.8e-06,
        2.2e-06, 6.9e-07, 2.0e-07, 5.8e-08, 1.6e-08, 4.1e-09, 1.1e-09, 2.9e-10,
        9.2e-11, 3.5e-11, 1.7e-11, 8.2e-12, 3.6e-12, 1.2e-12, 3.3e-13],
    36 => [3.6e-02, 4.6e-03, 1.4e-03, 5.2e-04, 2.1e-04, 8.8e-05, 3.6e-05, 1.5e-05,
        5.6e-06, 2.1e-06, 7.4e-07, 2.5e-07, 8.4e-08, 2.7e-08, 8.4e-09, 2.5e-09,
        7.7e-10, 2.4e-10, 8.2e-11, 3.4e-11, 1.7e-11, 9.1e-12, 4.7e-12, 2.0e-12,
        7.1e-13],
    40 => [4.1e-02, 5.3e-03, 1.7e-03, 6.4e-04, 2.8e-04],
]
for (n, (L, error)) in enumerate(errors)
    plot!(energy_panel, error; label="L = $L" * (L == 40 ? " (stopped)" : ""), color=n,
          marker=:circle, markersize=4, linewidth=2)
end

# --- S(q, ω)
sector = ground_sector(Lmax)
println(sector)
E0, ψ0 = @time groundstate(sector; start=haldane_shastry(Lmax))
println("E0 = $E0, error = $(E0 - bethe_energy(Lmax))")
q = momenta(sector)[1:(Lmax ÷ 2 + 1)]       # the spectrum is symmetric around q = π
ω = range(0.0, 4.0; length=400)
S = @time dynamical_structure_factor(sector, ψ0, q, ω; lanc_m=50, eta=0.08, broaden=:gauss)

sqw_panel = heatmap([q; 2π .- reverse(q)[2:end]] ./ π, ω, [S; reverse(S; dims=1)[2:end, :]]';
    clims=(0, 0.2maximum(S)), color=:viridis, xlabel="q / π", ylabel="ω / J",
    title="S(q, ω), $Lmax spins", colorbar=false)
k = range(0, 2π; length=200)
plot!(sqw_panel, k ./ π, π / 2 .* abs.(sin.(k)); color=:white, linestyle=:dash, label="")
plot!(sqw_panel, k ./ π, π .* sin.(k ./ 2); color=:white, linestyle=:dash, label="",
      xlims=(0, 2), ylims=(0, 4))

outfile = joinpath(@__DIR__, "large_systems.png")
savefig(plot(memory_panel, energy_panel, sqw_panel; layout=(1, 3), size=(1500, 460),
             margin=7Plots.mm, bottom_margin=9Plots.mm, titlelocation=:left,
             titlefontsize=13, guidefontsize=12, tickfontsize=10, legendfontsize=9,
             dpi=150), outfile)
println("Saved figure to: ", outfile)
