#!/usr/bin/env julia

using SpinDynamics
using ITensorMPS
using Plots

# ------------------------------------------------------------
# Matrix product states: melting of a domain wall
#
# Left:  a chain that is too long for exact methods.
# Right: TDVP against exact Krylov evolution for a short chain.
#
# Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_mps.jl
# ------------------------------------------------------------

chain(L; kwargs...) = XXZChain(L; Jxy=1.0, Jz=0.5, nup=L ÷ 2, kwargs...)

# Magnetization profile at each time, starting from ↑↑…↑↓…↓↓
function melt(model, ψ, times; kwargs...)
    profile = zeros(model.L, length(times))
    profile[:, 1] = magnetization_per_site(ψ, model)
    for k in 2:length(times)
        ψ = time_evolve(model, ψ, times[k] - times[k - 1]; kwargs...)
        profile[:, k] = magnetization_per_site(ψ, model)
    end
    return profile, ψ
end

times = 0.0:0.25:10.0

# Long chain: the 2^40-dimensional basis is never built.
long = chain(40; basis=false)
@time profile, ψ = melt(long, domain_wall_state(MPS, long), times; cutoff=1e-8)
println("Largest bond dimension: ", maxlinkdim(ψ))

# Short chain: compare with the exact result.
short = chain(12)
exact, _ = melt(short, domain_wall_state(short), times)
@time tdvp_profile, _ = melt(short, domain_wall_state(MPS, short), times)
println("Largest deviation from exact: ", maximum(abs, tdvp_profile - exact))

p1 = heatmap(
    1:long.L, times, profile';
    xlabel="Site", ylabel="Time", title="TDVP, L = $(long.L)",
    colorbar_title="⟨Sᶻ⟩", color=:balance, clims=(-0.5, 0.5),
)

p2 = plot(; xlabel="Time", ylabel="⟨Sᶻ⟩", title="TDVP and exact, L = $(short.L)",
          legend=:outerright)
for (color, site) in enumerate((2, 4, 6))
    plot!(p2, times, exact[site, :]; color, linewidth=2, label="site $site, exact")
    scatter!(p2, times[1:2:end], tdvp_profile[site, 1:2:end];
             color, markersize=4, label="site $site, TDVP")
end

outfile = joinpath(@__DIR__, "mps_domain_wall_L$(long.L).png")
savefig(plot(p1, p2; size=(1200, 450), margin=6Plots.mm), outfile)
println("Saved figure to: ", outfile)
