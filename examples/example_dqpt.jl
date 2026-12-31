#!/usr/bin/env julia

using ITensorMPS
using ITensorMPS: noprime, op, siteind
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Dynamical quantum phase transitions in the transverse-field Ising chain
#
#   H = -J Σ SᶻSᶻ + hx Σ Sˣ,   hx = g J/2,   critical point at g = 1
#
# The chain starts in the ground state at g0, and the field is suddenly changed to g1. The
# rate function λ(t) = -log(P(t)) / L of the return probability P has kinks at critical times
# if the quench crosses the critical point.
#
# Left:    a quench across the critical point and one that stays in the paramagnet.
# Middle:  the same quench across the critical point in a 100-site chain with open ends. The
#          return to the initial state has no kink there. It appears together with a second
#          state, which differs from the initial one only at the two ends.
# Right:   the chain starts with all spins up. At the first critical time, all spins down
#          becomes the more likely of the two ground states.
#
# Takes about 4 minutes. Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_dqpt.jl
# ------------------------------------------------------------

J = 1.0
ising(L, g; kwargs...) = XXZChain(L; Jxy=0.0, Jz=-J, hx=g * J / 2, kwargs...)

# ---------------- infinite chain ----------------
# The chain maps to free fermions, and each momentum k is a two-level system with
# H_k = J/2 [(g - cos k) σᶻ + sin k σˣ] = ε_k n_k⋅σ.
ε(k, g) = J / 2 * sqrt(1 + g^2 - 2g * cos(k))

function infinite_rate(g0, g1, t; momenta=20_000)
    ks = π / momenta .* ((1:momenta) .- 1 / 2)
    return -sum(ks) do k
        overlap = (J / 2)^2 * ((g0 - cos(k)) * (g1 - cos(k)) + sin(k)^2) / (ε(k, g0) * ε(k, g1))
        log(1 - (1 - overlap^2) * sin(ε(k, g1) * t)^2)
    end / 2momenta
end

# Times at which one momentum k* has no overlap with its initial state
function critical_times(g0, g1, tmax)
    c = (1 + g0 * g1) / (g0 + g1)
    abs(c) <= 1 || return Float64[]
    step = π / ε(acos(c), g1)
    return collect(step/2:step:tmax)
end

# ---------------- run ----------------
paramagnet, across, within = 2.0, 0.2, 1.5
times = 0:0.02:12
tc = critical_times(paramagnet, across, last(times))
println("critical times: ", round.(tc; digits=3))

L = 100
coarse = 0:0.1:6
rate(model, ψ0, φ) =
    rate_function(loschmidt_echo(model, ψ0, coarse; targets=(φ,), dt=0.1), L)

# Paramagnet, and the same state with 4 Sᶻ₁ Sᶻ_L applied to it
_, ψ0 = groundstate(ising(L, paramagnet; basis=false); method=:dmrg)
ends = copy(ψ0)
for n in (1, L)
    ends[n] = noprime(2 * op("Sz", siteind(ψ0, n)) * ends[n])
end
model = ising(L, across; basis=false)
@time λ_same = rate(model, ψ0, ψ0)
@time λ_ends = rate(model, ψ0, ends)

# Start in one of the two ground states at g = 0.
strong = 2.0
model = ising(L, strong; basis=false)
up = polarized_state(MPS, model)
down = polarized_state(MPS, model; up=false, sites=siteinds(up))
@time λ_up = rate(model, up, up)
@time λ_down = rate(model, up, down)

# ---------------- plot ----------------
p1 = plot(times, infinite_rate.(paramagnet, across, times); linewidth=2,
          label="g = 2 → 0.2, across", xlabel="Time t", ylabel="Rate function λ(t)",
          title="Infinite chain", ylims=(0, 0.8), legend=:topright)
plot!(p1, times, infinite_rate.(paramagnet, within, times); linewidth=2,
      label="g = 2 → 1.5, same phase")
vline!(p1, tc; color=:gray, linestyle=:dot, label="critical times")

early = times[times.<=last(coarse)]
p2 = plot(coarse, λ_same; linewidth=2, label="back to ψ0", xlabel="Time t",
          ylabel="-log(probability) / L", title="Open ends, g = 2 → 0.2, L = 100",
          ylims=(0, 1), legend=:topleft)
plot!(p2, coarse, λ_ends; linewidth=2, label="to ψ0 with changed ends")
plot!(p2, early, infinite_rate.(paramagnet, across, early); color=:black, linestyle=:dash,
      label="periodic, L = ∞")
vline!(p2, critical_times(paramagnet, across, 6); color=:gray, linestyle=:dot,
       label="critical times")

p3 = plot(coarse, λ_up; linewidth=2, label="back to all up", xlabel="Time t",
          ylabel="-log(probability) / L", title="All up, g = 0 → 2, L = 100",
          ylims=(0, 1.3), legend=:topright)
plot!(p3, coarse, λ_down; linewidth=2, label="to all down")
plot!(p3, early, infinite_rate.(0.0, strong, early); color=:black,
      linestyle=:dash, label="either one, L = ∞")
vline!(p3, critical_times(0.0, strong, 6); color=:gray, linestyle=:dot, label="critical times")

outfile = joinpath(@__DIR__, "dqpt.png")
savefig(plot(p1, p2, p3; layout=(1, 3), size=(1500, 420), margin=8Plots.mm), outfile)
println("Saved figure to: ", outfile)
