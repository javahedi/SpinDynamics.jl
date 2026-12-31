using Test
using LinearAlgebra
using Random
using SpinDynamics

@testset "S⁺S⁻ and S⁻S⁺ spectra" begin
    L = 6
    chain(nup) = build_model(
        L; nup, hopping=nn_hopping(L, 0.5), zz=nn_hopping(L, 0.7),
        onsite_field=[0.4 + 0.3 * sin(i) for i in 1:L],
    )
    full = chain(nothing)
    N = length(full.states)
    unit(j) = Float64.(1:N .== j)
    H = reduce(hcat, [apply_H!(zeros(N), unit(j), full) for j in 1:N])
    F = eigen(Symmetric(H))
    lowering, raising = map((:minus, :plus)) do op
        [reduce(hcat, [create_spin_operator(r, op)(unit(j), full) for j in 1:N]) for r in 1:L]
    end
    # O_q in the basis of eigenstates of the full Hilbert space
    O(q, component) = F.vectors' * sum(
        cis(q * (r - 1)) / sqrt(L) * (component === :pm ? lowering : raising)[r]
        for r in 1:L) * F.vectors

    q, ω, η = [0.0, π / 3, 2.0], collect(-3.0:0.1:5.0), 0.15
    embed(ψ, model) = (Ψ = zeros(eltype(ψ), N); Ψ[Int.(model.states) .+ 1] = ψ; Ψ)

    @testset "zero temperature, $component, nup = $nup" for
            component in (:pm, :mp), nup in (3, 2, 1, 5)
        model = chain(nup)
        E0, ψ0 = groundstate(model)
        # A global phase must not matter.
        ψ0 = cis(0.7) .* ψ0
        Ψ = F.vectors' * embed(ψ0, model)
        exact = zeros(length(q), length(ω))
        for (iq, qi) in enumerate(q)
            weights = abs2.(O(qi, component) * Ψ)
            for m in 1:N
                @. exact[iq, :] += weights[m] * η / π / ((ω - F.values[m] + E0)^2 + η^2)
            end
        end

        S = dynamical_structure_factor(model, ψ0, q, ω; component, eta=η)
        @test S ≈ exact atol=1e-8
        S = dynamical_structure_factor(full, embed(ψ0, model), q, ω; component, eta=η)
        @test S ≈ exact atol=1e-8
    end

    @testset "KPM, $component" for component in (:pm, :mp)
        model = chain(3)
        E0, ψ0 = groundstate(model)
        grid = collect(-6.0:0.002:8.0)
        S = dynamical_structure_factor(
            model, ψ0, q, grid; component, method=:kpm, kpm_m=800)
        # KPM has its own broadening, so compare after smoothing with a wider Gaussian.
        σ = 0.2
        gauss(x) = exp(-x^2 / 2σ^2) / (σ * sqrt(2π))
        for (iq, qi) in enumerate(q)
            weights = abs2.(O(qi, component) * F.vectors' * embed(ψ0, model))
            exact = [sum(weights .* gauss.(x .- F.values .+ E0)) for x in ω]
            smooth = [sum(S[iq, :] .* gauss.(x .- grid)) * 0.002 for x in ω]
            @test smooth ≈ exact rtol=1e-2
        end
    end

    @testset "finite temperature, $component" for component in (:pm, :mp)
        β, model = 0.8, chain(2)
        states = Int.(model.states) .+ 1
        # Eigenstates in the sector of the model
        sector = [n for n in 1:N if norm(F.vectors[states, n]) > 0.5]
        p = exp.(-β .* F.values[sector])
        p ./= sum(p)
        exact = zeros(length(q), length(ω))
        for (iq, qi) in enumerate(q)
            Oq = O(qi, component)
            for (k, n) in enumerate(sector), m in 1:N
                @. exact[iq, :] += p[k] * abs2(Oq[m, n]) *
                    exp(-(ω - F.values[m] + F.values[n])^2 / (2η^2)) / (η * sqrt(2π))
            end
        end
        basis = [Float64.(1:length(states) .== j) for j in eachindex(states)]
        S = dynamical_structure_factor(model, q, ω; β, component, eta=η, starts=basis)
        @test S ≈ exact atol=1e-6
    end

    @testset "rotational symmetry" begin
        # In a singlet, ⟨S⁺S⁻⟩ = 2⟨SᶻSᶻ⟩.
        model = XXZChain(8; nup=4, boundary=:periodic)
        _, ψ0 = groundstate(model)
        S(component) = dynamical_structure_factor(
            model, ψ0, momenta(model), ω; component, eta=0.1)
        @test S(:pm) ≈ 2 .* S(:zz) atol=1e-6
        @test S(:mp) ≈ S(:pm) atol=1e-6
    end

    @testset "edges of the magnetization range" begin
        # One magnon above the polarized state has energy -h - J(1 - cos q).
        L, h = 8, 5.0
        k = 2π / L * 3
        up = XXZChain(L; hz=-h, nup=L, boundary=:periodic)
        ψ0 = polarized_state(up)
        grid = collect(0.0:0.01:8.0)
        S = dynamical_structure_factor(up, ψ0, [k], grid; component=:pm, eta=0.05)
        @test grid[argmax(vec(S))] ≈ h - (1 - cos(k)) atol=0.011
        @test iszero(dynamical_structure_factor(up, ψ0, [k], grid; component=:mp))
        @test iszero(dynamical_structure_factor(up, ψ0, [k], grid; component=:mp, method=:kpm))
        @test iszero(dynamical_structure_factor(up, [k], grid; β=1.0, component=:mp))

        # A target sector with a single state
        magnon = XXZChain(L; hz=h, nup=1, boundary=:periodic)
        E, ψ = groundstate(magnon)
        grid = collect(-8.0:0.01:0.0)
        S = dynamical_structure_factor(magnon, ψ, [0.0, π], grid;
                                       component=:pm, method=:kpm, kpm_m=400)
        @test all(isfinite, S)
        vacuum = -h * L / 2 + L / 4
        @test grid[argmax(S[2, :])] ≈ vacuum - E atol=0.02
    end

    @test_throws ArgumentError dynamical_structure_factor(
        full, F.vectors[:, 1], q, ω; component=:xx)
end

@testset "Lanczos spectra with repeated eigenvalues" begin
    # Many Lanczos steps in a small space produce copies of the same eigenvalues, for
    # which LAPACK's default tridiagonal solver fails now and then.
    L = 6
    model = build_model(
        L; hopping=nn_hopping(L, 0.5), zz=nn_hopping(L, 0.7),
        onsite_field=[0.4 + 0.3 * sin(i) for i in 1:L],
    )
    rng = MersenneTwister(1)
    finite = map(1:3000) do _
        # Confined to the states with two spins up, so that Lanczos exhausts them early.
        ψ = [count_ones(state) == 2 ? randn(rng, ComplexF64) : 0.0im for state in 0:(2^L - 1)]
        α, β, scale = lanczos_tridiag(apply_H!, model, ψ; lanc_m=200)
        S = SpinDynamics.LanczosSqw.spectral_from_tridiagonal(α, β, scale, 0.0, [0.0])
        all(isfinite, S)
    end
    @test all(finite)
end
