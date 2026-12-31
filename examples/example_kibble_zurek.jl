#!/usr/bin/env julia

using ITensorMPS
using LinearAlgebra
using SpinDynamics
using Plots

# ------------------------------------------------------------
# Kibble-Zurek mechanism in the transverse-field Ising chain
#
#   H = -J Σ SᶻSᶻ + hx(t) Σ Sˣ,   hx(t) = g(t) J/2,   g(t) = 2 - t/τ
#
# The ramp starts in the paramagnet (g = 2), crosses the critical point g = 1 and ends in
# the ferromagnet at g = 0, where the state is a mixture of domains separated by kinks.
#
# Left:    the response time 1/Δ against the time left until the transition. The system
#          freezes where the two are equal.
# Middle:  density of kinks during the ramp, for a 60-site chain with TDVP.
# Right:   density of kinks after the ramp, against τ. A 12-site chain is too short for
#          slow ramps; the 60-site chain follows the infinite system.
#
# Takes about 4 minutes. Run from the repository root; see examples/README.md for the setup:
#   julia --project=examples --threads=auto examples/example_kibble_zurek.jl
# ------------------------------------------------------------

BLAS.set_num_threads(1)     # the ramps run in parallel instead

J = 1.0
g_start = 2.0
g(t, τ) = g_start - t / τ

ising(L, τ; kwargs...) =
    XXZChain(L; Jxy=0.0, Jz=-J, hx=t -> g(t, τ) * J / 2, kwargs...)

# A neighbouring pair of opposite spins is a kink: 1/2 - 2⟨SᶻᵢSᶻᵢ₊₁⟩ is 1 for a kink and
# 0 for two parallel spins.

# ---------------- short chain, exact state ----------------
function exact_kinks(L, τ)
    H = ising(L, τ; boundary=:periodic)
    _, ψ = groundstate(H(0.0))
    ψ = time_evolve(H, ψ, g_start * τ)
    # At g = 0, only the Ising coupling is left in the energy.
    energy = real(dot(ψ, apply_H!(similar(ψ), ψ, H(g_start * τ))))
    return 1 / 2 + 2 * energy / (J * L)
end

# ---------------- long chain, matrix product state ----------------
# TDVP needs a constant Hamiltonian, so the ramp becomes a staircase of small steps.
function mps_kinks(L, τ; steps=max(40, ceil(Int, 5 * τ)))
    H = ising(L, τ; basis=false)
    middle = (L ÷ 4):(3L ÷ 4)       # away from the open ends
    function kinks(ψ)
        C = real(correlation_matrix(ψ, "Sz", "Sz"; sites=middle))
        return 1 / 2 - 2 * sum(diag(C, 1)) / (length(middle) - 1)
    end

    _, ψ = groundstate(H(0.0); method=:dmrg)
    dt = g_start * τ / steps
    density = [kinks(ψ)]
    for k in 1:steps
        ψ = time_evolve(H((k - 1 / 2) * dt), ψ, dt; dt, cutoff=1e-9)
        push!(density, kinks(ψ))
    end
    return g.((0:steps) .* dt, τ), density
end

# ---------------- infinite chain ----------------
# The chain maps to free fermions, and each momentum k is a two-level system with
# H_k = J/2 [(g - cos k) σᶻ + sin k σˣ].
function infinite_kinks(τ; momenta=400, dt=0.02)
    ks = π / momenta .* ((1:momenta) .- 1 / 2)
    steps = ceil(Int, g_start * τ / dt)
    δ = g_start * τ / steps
    total = 0.0
    for k in ks
        block(g) = Symmetric(J / 2 * [g-cos(k) sin(k); sin(k) cos(k)-g])
        ψ = ComplexF64.(eigvecs(block(g_start))[:, 1])
        for m in 1:steps
            x, z = J / 2 * sin(k), J / 2 * (g((m - 1 / 2) * δ, τ) - cos(k))
            ε = hypot(x, z)
            c, s = cos(ε * δ), -im * sin(ε * δ) / ε
            ψ = [(c + s * z) * ψ[1] + s * x * ψ[2], s * x * ψ[1] + (c - s * z) * ψ[2]]
        end
        total += abs2(dot(eigvecs(block(0.0))[:, 2], ψ))
    end
    return total / momenta
end

# Kinks in the ground state of the infinite chain at field g
function groundstate_kinks(g; momenta=2000)
    ks = π / momenta .* ((1:momenta) .- 1 / 2)
    return 1 / 2 - sum(k -> (1 - g * cos(k)) / sqrt(1 + g^2 - 2g * cos(k)), ks) / 2momenta
end

kibble_zurek(τ) = sqrt(2 / (J * τ)) / 2π

# ---------------- run ----------------
τ_long = [1, 2, 4, 8, 16, 32]
ramps = Vector{Any}(undef, length(τ_long))
@time Threads.@threads :dynamic for n in reverse(eachindex(τ_long))
    ramps[n] = mps_kinks(60, τ_long[n])
end
τ_short = 2.0 .^ (0:0.5:5)
short = @time exact_kinks.(12, τ_short)
τ_all = 2.0 .^ (0:0.25:6)
infinite = @time infinite_kinks.(τ_all)

println("   τ   L = 60   infinite   Kibble-Zurek")
for (τ, (_, density)) in zip(τ_long, ramps)
    println(lpad(τ, 4), "   ", join(round.(
        (last(density), infinite_kinks(τ), kibble_zurek(τ)); digits=4), "   "))
end

# ---------------- plot ----------------
τ = 8.0
t̂ = sqrt(2τ / J)
t = range(-1.5t̂, 1.5t̂; length=601)
p1 = plot(t, min.(2τ ./ (J .* abs.(t)), 3t̂); linewidth=2, label="response time 1/Δ",
          xlabel="Time from the transition, t", ylabel="Time", ylims=(0, 2.5t̂),
          title="Freeze-out, τ = 8", legend=:outertop)
plot!(p1, t, abs.(t); linewidth=2, label="time to the transition |t|")
vspan!(p1, [-t̂, t̂]; color=:gray, alpha=0.2, label="frozen")

p2 = plot(xlabel="g(t)", ylabel="Kinks per bond", title="During the ramp, L = 60",
          xflip=true, legend=:bottomleft)
for n in (1, 3, 5)
    plot!(p2, ramps[n]...; linewidth=2, label="τ = $(τ_long[n])")
end
gs = range(0, g_start; length=101)
plot!(p2, gs, groundstate_kinks.(gs); color=:black, linestyle=:dash, label="ground state")
vline!(p2, [1.0]; color=:gray, linestyle=:dot, label="transition")

p3 = plot(τ_all, infinite; linewidth=2, xscale=:log10, yscale=:log10, label="L = ∞, exact",
          xlabel="Ramp time τ", ylabel="Kinks per bond", title="After the ramp",
          legend=:bottomleft, ylims=(1e-3, 0.5), xticks=([1, 3, 10, 30], ["1", "3", "10", "30"]))
plot!(p3, τ_all, kibble_zurek.(τ_all); color=:black, linestyle=:dash, label="Kibble-Zurek, τ^(-1/2)")
scatter!(p3, τ_long, [last(density) for (_, density) in ramps]; label="L = 60, TDVP")
scatter!(p3, τ_short, max.(short, 1e-12); marker=:diamond, label="L = 12, exact state")

outfile = joinpath(@__DIR__, "kibble_zurek.png")
savefig(plot(p1, p2, p3; layout=(1, 3), size=(1500, 420), margin=8Plots.mm), outfile)
println("Saved figure to: ", outfile)
