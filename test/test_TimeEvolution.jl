using Test
using LinearAlgebra
using SpinDynamics

function exact_evolution(model, ψ0, t)
    N = length(model.states)
    H = zeros(Float64, N, N)
    for j in 1:N
        e = zeros(Float64, N)
        e[j] = 1.0
        apply_H!(view(H, :, j), e, model)
    end
    F = eigen(Symmetric(H))
    return F.vectors * (cis.(-t .* F.values) .* (F.vectors' * ψ0))
end

@testset "Time evolution over long times" begin
    model = build_model(
        10;
        nup=5,
        hopping=nn_hopping(10, 0.5),
        zz=nn_hopping(10, 0.7),
        onsite_field=[0.3 * sin(i) for i in 1:10],
    )
    ψ0 = neel_state(model)

    @testset "$method, t = $t" for method in (:krylov, :chebyshev),
                                   t in (0.1, 10.0, 60.0, -25.0)
        @test norm(time_evolve(model, ψ0, t; method=method) -
                   exact_evolution(model, ψ0, t)) < 1e-8
    end

    @testset "small expansion order" begin
        exact = exact_evolution(model, ψ0, 20.0)
        @test norm(time_evolve(model, ψ0, 20.0; kry_m=8) - exact) < 1e-8
        @test norm(time_evolve(model, ψ0, 20.0; method=:chebyshev, cheb_n=12) -
                   exact) < 1e-8
    end

    @testset "in-place Krylov" begin
        ψ = ComplexF64.(ψ0)
        ws = KrylovWorkspace(length(ψ), 30)
        krylov_time_evolve!(ψ, ψ, 30.0, apply_H!, model, ws)
        @test norm(ψ - exact_evolution(model, ψ0, 30.0)) < 1e-8
    end

    @testset "too many substeps" begin
        @test_throws ArgumentError time_evolve(model, ψ0, 50.0; kry_m=2, max_steps=10)
        @test_throws ArgumentError time_evolve(
            model, ψ0, 50.0; method=:chebyshev, cheb_n=3, max_steps=10)
    end
end

@testset "Time evolution of an eigenstate only adds a phase" begin
    model = XXZChain(6; Jz=0.8, hz=0.4, nup=6)     # one-dimensional sector
    ψ0 = polarized_state(model)
    E = 5 * 0.8 / 4 + 6 * 0.4 / 2

    @test time_evolve(model, ψ0, 7.0) ≈ cis(-7.0 * E) .* ψ0
    @test time_evolve(model, ψ0, 7.0; method=:chebyshev) ≈ cis(-7.0 * E) .* ψ0
end

@testset "run_krylov and run_chebyshev agree" begin
    model = XXZChain(8; nup=4)
    mags_k, Sq_k = run_krylov(model, 0.5)
    mags_c, Sq_c, _ = run_chebyshev(model, 0.5)

    @test mags_k ≈ mags_c atol=1e-8
    @test all(isapprox(Sq_k[q], Sq_c[q]; atol=1e-8) for q in keys(Sq_k))
end


@testset "Time evolution keeps the norm" begin
    model = XXZChain(8; nup=4)
    driven = XXZChain(8; nup=4, Jz=t -> 1 + 0.5sin(t))
    ψ0 = neel_state(model)
    for method in (:krylov, :chebyshev)
        @test time_evolve(model, 2 .* ψ0, 3.0; method) ≈ 2 .* time_evolve(model, ψ0, 3.0)
    end
    @test time_evolve(driven, 2 .* ψ0, 3.0) ≈ 2 .* time_evolve(driven, ψ0, 3.0)
end
