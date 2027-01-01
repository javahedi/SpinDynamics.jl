using Test
using LinearAlgebra
using SpinDynamics

@testset "KPM rescaling contains estimated spectrum" begin
    model = XXZChain(6; Jxy=1.0, Jz=1.0, nup=3)

    Emin, Emax = estimate_energy_bounds(
        apply_H!,
        model;
        lanc_m=20,
    )

    a, b = SpinDynamics.KPM_Sqw.get_rescaling_params(
        apply_H!,
        model;
        lanc_m=20,
    )

    xmin = (Emin - b) / a
    xmax = (Emax - b) / a

    @test xmin > -1.0
    @test xmax < 1.0
end


@testset "KPM rescaling keeps spectral bounds inside [-1, 1]" begin
    Emin = -3.0
    Emax = 5.0

    a, b = SpinDynamics.KPM_Sqw._rescaling_from_bounds(Emin, Emax)

    xmin = (Emin - b) / a
    xmax = (Emax - b) / a

    @test xmin ≈ -0.99 atol=1e-12
    @test xmax ≈  0.99 atol=1e-12

    @test -1.0 < xmin < 0.0
    @test  0.0 < xmax < 1.0
end


@testset "KPM spectral weight is on excitation-energy scale" begin
    model = XXZChain(6; Jxy=1.0, Jz=1.0, nup=3)
    E0, ψ0 = groundstate(model; lanc_m=20)

    q = [Float64(π)]
    ω = collect(range(0.0, 5.0; length=300))

    S = dynamical_structure_factor(
        model,
        ψ0,
        q,
        ω;
        method=:kpm,
        kpm_m=100,
    )

    @test all(isfinite, S)
    @test all(S .>= 0.0)

    # No artificial edge plateau at the top of the requested ω window.
    @test maximum(S[:, end-10:end]) < maximum(S)
end

@testset "KPM dynamical structure-factor sum rule" begin
    model = XXZChain(6; Jxy=1.0, Jz=1.0, nup=3)
    _, ψ0 = groundstate(model; lanc_m=20)

    q = Float64(π)
    ω = collect(0.0:0.01:5.0)
    dω = ω[2] - ω[1]

    phi = Sz_q_vector(model, ψ0, q)
    exact_weight = norm(phi)^2

    S = dynamical_structure_factor(
        model,
        ψ0,
        [q],
        ω;
        method=:kpm,
        kpm_m=120,
        kernel=:jackson,
    )

    integrated_weight = sum(S[1, :]) * dω

    @test integrated_weight ≈ exact_weight rtol=5e-3
end

@testset "Site-resolved KPM correlations" begin
    L = 6
    # Fields break all lattice symmetries, so that every element of C is tested.
    model = build_model(
        L; nup=3, hopping=nn_hopping(L, 0.5), zz=nn_hopping(L, 0.7),
        onsite_field=[0.3 * sin(i) for i in 1:L])
    N = length(model.states)
    H = zeros(N, N)
    for j in 1:N
        H[:, j] = apply_H!(zeros(N), Float64.(1:N .== j), model)
    end
    F = eigen(Symmetric(H))
    ψ = F.vectors[:, 1]
    n = 200
    ω = collect(-1.0:0.01:9.0)      # beyond the largest excitation energy
    a, b = SpinDynamics.TimeEvolution.KPM.get_rescaling_params(apply_H!, model)
    @test all(abs.((F.values .- b) ./ a) .< 1)

    # Jackson-broadened spectrum of ⟨χ|δ(ω - H + E₀)|ϕ⟩, summed over exact eigenstates
    jackson = SpinDynamics.TimeEvolution.KPM.get_jackson_kernel(n)
    function exact(χ, ϕ)
        weights = conj.(F.vectors' * χ) .* (F.vectors' * ϕ)
        θ = acos.((F.values .- b) ./ a)
        return map(ω) do w
            x = (w + F.values[1] - b) / a
            abs(x) < 1 || return zero(eltype(weights))
            kernel(θm) = 1 + 2 * sum(
                jackson[k + 1] * cos(k * θm) * cos(k * acos(x)) for k in 1:(n - 1))
            sum(weights .* kernel.(θ)) / (π * a * sqrt(1 - x^2))
        end
    end
    Sz(i) = create_spin_operator(i, :z)

    @testset "sites $i, $j" for (i, j) in ((2, 2), (1, 3), (5, 2))
        S = kpm_dynamical_correlation(ψ, Sz(i), Sz(j), ω, apply_H!, model; n, a, b)
        @test eltype(S) == Float64
        @test S ≈ exact(Sz(i)(ψ, model), Sz(j)(ψ, model)) atol=1e-8
        # Sum rule, with ⟨SᶻᵢSᶻᵢ⟩ = 1/4
        @test sum(S) * 0.01 ≈ dot(Sz(i)(ψ, model), Sz(j)(ψ, model)) atol=2e-3
        i == j && @test all(>=(-1e-12), S)
    end

    @testset "complex states" begin
        phase = cis(0.7)
        real_S = kpm_dynamical_correlation(ψ, Sz(1), Sz(3), ω, apply_H!, model; n, a, b)
        S = kpm_dynamical_correlation(
            phase .* ψ, Sz(1), Sz(3), ω, apply_H!, model; n, a, b)
        @test S ≈ real_S

        # A superposition of operators gives a genuinely complex correlation function.
        A(ψ, m) = Sz(1)(ψ, m) .+ 2im .* Sz(4)(ψ, m)
        S = kpm_dynamical_correlation(ψ, A, Sz(3), ω, apply_H!, model; n, a, b)
        @test S ≈ exact(A(ψ, model), Sz(3)(ψ, model)) atol=1e-8
        @test maximum(abs ∘ imag, S) > 0.01
    end

    @testset "correlation matrix and S(q, ω)" begin
        C = run_kpm_dynamical(model, ω; n, ψ)
        @test size(C) == (L, L, length(ω))
        @test C ≈ run_kpm_dynamical(model, ω; n) rtol=1e-3
        for q in (0.4, π)
            direct = dynamical_structure_factor(model, ψ, [q], ω; method=:kpm, kpm_m=n)
            @test Sqω(C, q, 1:L) ≈ vec(direct) rtol=1e-3
        end
    end

    @testset "transverse operators in the full space" begin
        full = build_model(4; hopping=nn_hopping(4, 0.5), zz=nn_hopping(4, 1.0))
        kwargs = (; n=100)
        # The Heisenberg ground state is a singlet, so all spin components agree.
        Cz = run_kpm_dynamical(full, ω; kwargs...)
        for op in (:x, :y)
            C = run_kpm_dynamical(full, ω; opA_type_a=op, opB_type_b=op, kwargs...)
            @test C ≈ Cz rtol=1e-3
        end
    end
end


@testset "KPM fails if the spectrum is not in [-1, 1]" begin
    model = XXZChain(8; nup=4)
    _, ψ0 = groundstate(model)
    H = SpinDynamics.KPM_Sqw
    a, b = H.get_rescaling_params(apply_H!, model)
    ϕ = normalize!(Sz_q_vector(model, ψ0, π))
    @test maximum(abs, H.compute_chebyshev_moments(apply_H!, ϕ, 200, a, b, model)) <= 1 + 1e-10
    @test_throws ArgumentError H.compute_chebyshev_moments(apply_H!, ϕ, 200, a / 2, b, model)
end
