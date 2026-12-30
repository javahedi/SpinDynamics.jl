using Test
using LinearAlgebra
using Random
using SpinDynamics

@testset "Quantum typicality" begin
    L = 6
    model = build_model(
        L;
        nup=3,
        hopping=nn_hopping(L, 0.5),
        zz=nn_hopping(L, 0.7),
        onsite_field=[0.3 * sin(i) for i in 1:L],
    )
    N = length(model.states)
    basis = [Matrix{Float64}(I, N, N)[:, j] for j in 1:N]
    H = reduce(hcat, [apply_H!(zeros(N), e, model) for e in basis])
    F = eigen(Symmetric(H))
    boltzmann(β) = (p = exp.(-β .* (F.values .- F.values[1])); p ./ sum(p))
    exact_state(β) = F.vectors * Diagonal(boltzmann(β)) * F.vectors'

    T = SpinDynamics.Typicality
    energy(ψ, model) = real(dot(ψ, apply_H!(similar(ψ), ψ, model)))
    # Averaging over a complete basis instead of random vectors gives the exact trace.
    trace(f, β) = T._average(f, model, β, basis; kry_m=30, tol=1e-10).value

    @testset "exact trace, β = $β" for β in (0.0, 0.5, 5.0, 200.0, -1.0)
        ρ = exact_state(β)
        @test trace(ψ -> energy(ψ, model), β) ≈ tr(ρ * H) atol=1e-8
        mags = trace(ψ -> magnetization_per_site(ψ, model), β)
        Sz = [diag([T.Hamiltonian.bit_at(s, i - 1) - 0.5 for s in model.states] .* ρ) for i in 1:L]
        @test mags ≈ sum.(Sz) atol=1e-8
    end

    @testset "correlation function" begin
        β, times = 0.8, [0.0, 0.7, 3.0]
        A, B = create_spin_operator(2, :z), create_spin_operator(4, :z)
        Am = reduce(hcat, [A(e, model) for e in basis])
        Bm = reduce(hcat, [B(e, model) for e in basis])
        exact = map(times) do t
            U = F.vectors * Diagonal(cis.(-t .* F.values)) * F.vectors'
            tr(exact_state(β) * U' * Am * U * Bm)
        end
        C = trace(ψ -> T._correlation(model, ψ, A, B, times; kry_m=30, tol=1e-10), β)
        @test C ≈ exact atol=1e-7
    end

    @testset "dynamical structure factor" begin
        β, η = 0.8, 0.15
        q, ω = [0.0, π / 3, 2.0], collect(-3.0:0.1:4.0)
        exact = zeros(length(q), length(ω))
        for (iq, qi) in enumerate(q)
            Sq = F.vectors' * reduce(hcat, [Sz_q_vector(model, e, qi) for e in basis]) *
                 F.vectors
            for m in 1:N, n in 1:N
                @. exact[iq, :] += boltzmann(β)[n] * abs2(Sq[m, n]) *
                    exp(-(ω - F.values[m] + F.values[n])^2 / (2η^2)) / (η * sqrt(2π))
            end
        end
        S = dynamical_structure_factor(model, q, ω; β, eta=η, starts=basis)
        @test S ≈ exact atol=1e-6

        # The public path with random states only has a statistical error.
        S = dynamical_structure_factor(model, q, ω; β, eta=η, samples=50, rng=Xoshiro(1))
        @test maximum(abs, S - exact) < 0.15 * maximum(exact)
    end

    @testset "random sampling" begin
        exact = tr(exact_state(1.0) * H)
        E = thermal_average(energy, model, 1.0; samples=200, rng=Xoshiro(2))
        @test 0 < E.error < 0.1
        @test abs(E.value - exact) < 4 * E.error
        @test isnan(thermal_average(energy, model, 1.0; samples=1).error)

        C = thermal_correlation(
            model, 1.0, create_spin_operator(1, :z), create_spin_operator(1, :z), [0.0];
            samples=3)
        @test only(C.value) ≈ 0.25

        # Low temperature: any random state cools to the ground state.
        ψ = thermal_state(model, 200.0; rng=Xoshiro(3))
        @test norm(ψ) ≈ 1
        @test energy(ψ, model) ≈ F.values[1] atol=1e-8
    end

    @test_throws ArgumentError thermal_average(energy, model, Inf)
    @test_throws ArgumentError thermal_average(energy, model, 1.0; samples=0)
    @test_throws ArgumentError thermal_state(XXZChain(6; nup=3, basis=false), 1.0)
end
