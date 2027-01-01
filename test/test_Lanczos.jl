using Test
using LinearAlgebra
using SpinDynamics
using Random

@testset "Lanczos tridiagonalization with complex vector" begin
    model = XXZChain(2; Jxy=1.0, Jz=1.0, nup=1)

    v = ComplexF64[1.0, im]
    v ./= norm(v)

    Hv = similar(v)
    apply_H!(Hv, v, model)

    α_expected = real(dot(v, Hv))

    α, β, normv = lanczos_tridiag(
        apply_H!,
        model,
        v;
        lanc_m=2,
    )

    @test α[1] ≈ α_expected atol=1e-12
    @test normv ≈ 1.0 atol=1e-12
end


@testset "Lanczos ground state against exact diagonalization" begin
    model = XXZChain(6; Jxy=1.0, Jz=1.0, nup=3)

    N = length(model.states)
    

    H = zeros(Float64, N, N)
    e = zeros(Float64, N)
    out = zeros(Float64, N)

    for j in 1:N
        fill!(e, 0.0)
        e[j] = 1.0
        apply_H!(out, e, model)
        H[:, j] .= out
    end

    E_exact = minimum(eigvals(H))

    E0, ψ0 = groundstate(model; lanc_m=N)

    @test E0 ≈ E_exact atol=1e-12
    @test norm(ψ0) ≈ 1.0 atol=1e-12
    @test norm(H * ψ0 - E0 * ψ0) < 1e-10
end



@testset "Lanczos dimension is capped by Hilbert space" begin
    model = XXZChain(4; nup=2)

    N = length(model.states)

    E0, ψ0 = groundstate(model; lanc_m=100)

    @test length(ψ0) == N
    @test norm(ψ0) ≈ 1.0 atol=1e-12

    Hψ = similar(ψ0)
    apply_H!(Hψ, ψ0, model)

    @test norm(Hψ - E0 * ψ0) < 1e-10
end


@testset "Lanczos extremal dimension is capped" begin
    model = XXZChain(4; Jxy=1.0, Jz=1.0, nup=2)

    N = length(model.states)

    H = zeros(Float64, N, N)
    e = zeros(Float64, N)
    out = zeros(Float64, N)

    for j in 1:N
        fill!(e, 0.0)
        e[j] = 1.0
        apply_H!(out, e, model)
        H[:, j] .= out
    end

    exact = eigvals(Hermitian(H))

    Emin, Emax = lanczos_extremal(
        apply_H!,
        model;
        lanc_m=100,
    )

    @test Emin ≈ first(exact) atol=1e-12
    @test Emax ≈ last(exact) atol=1e-12
end


@testset "Lanczos tridiagonal dimension is capped" begin
    model = XXZChain(4; nup=2)
    N = length(model.states)

    v = randn(ComplexF64, N)
    v ./= norm(v)

    α, β, _ = lanczos_tridiag(
        apply_H!,
        model,
        v;
        lanc_m=100,
    )

    @test length(α) <= N
    @test length(β) == length(α) - 1
end


@testset "Lanczos reproducibility with explicit RNG" begin
    model = XXZChain(6; Jxy=1.0, Jz=1.0, nup=3)

    rng1 = MersenneTwister(1234)
    rng2 = MersenneTwister(1234)

    E1, ψ1 = groundstate(
        model;
        lanc_m=10,
        rng=rng1,
    )

    E2, ψ2 = groundstate(
        model;
        lanc_m=10,
        rng=rng2,
    )

    @test E1 ≈ E2 atol=1e-14
    @test ψ1 ≈ ψ2 atol=1e-14
end


@testset "Lanczos extremal reproducibility" begin
    model = XXZChain(6; nup=3)

    rng1 = MersenneTwister(42)
    rng2 = MersenneTwister(42)

    bounds1 = lanczos_extremal(
        apply_H!,
        model;
        lanc_m=10,
        rng=rng1,
    )

    bounds2 = lanczos_extremal(
        apply_H!,
        model;
        lanc_m=10,
        rng=rng2,
    )

    @test all(isapprox.(bounds1, bounds2; atol=1e-14))
end


@testset "Ground state without its vector, and early stop" begin
    model = XXZChain(12; Jz=0.7, nup=6)
    E0, ψ0 = groundstate(model; lanc_m=300)
    @test groundstate(model; lanc_m=300, vector=false)[1] ≈ E0 atol=1e-11
    @test groundstate(model; lanc_m=300, vector=false)[2] === nothing
    @test norm(apply_H!(similar(ψ0), ψ0, model) - E0 * ψ0) < 1e-10

    # Any function that applies H can be used.
    custom!(out, ψ, model) = apply_H!(out, ψ, model)
    @test lanczos_groundstate(custom!, model; lanc_m=300)[1] ≈ E0 atol=1e-11
end


@testset "Lanczos does not store its vectors" begin
    model = XXZChain(16; nup=8)
    vector = 8 * length(model.states)
    groundstate(model; lanc_m=2)
    lanczos_tridiag(apply_H!, model, ones(ComplexF64, length(model.states)); lanc_m=2)

    @test (@allocated groundstate(model; lanc_m=60)) < 20 * vector
    v = randn(ComplexF64, length(model.states))
    @test (@allocated lanczos_tridiag(apply_H!, model, v; lanc_m=60)) < 20 * vector
end


@testset "Lowest eigenpair of small matrices" begin
    # The largest eigenvalue by magnitude can be the lowest or the highest one.
    for α in ([0.2], [-0.4, -0.1], [0.4, 0.1], [0.3, -0.2, 0.5]), β in (0.35,)
        βs = fill(β, length(α) - 1)
        E, y = SpinDynamics.Lanczos._lowest_eigenpair(α, βs)
        T = SymTridiagonal(α, βs)
        @test E ≈ minimum(eigvals(Matrix(T)))
        @test T * y ≈ E * y
    end
end


@testset "Warning if the ground state has not converged" begin
    model = XXZChain(12; nup=6)
    @test_logs (:warn, r"not converged") groundstate(model; lanc_m=10)
    @test_logs groundstate(model; lanc_m=10, warn=false)
    @test_logs groundstate(model)
    @test_logs groundstate(model; precision=Float32)
    @test_logs groundstate(XXZChain(4; nup=2); lanc_m=6)        # the whole space
end
