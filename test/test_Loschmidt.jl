using Test
using LinearAlgebra
using SpinDynamics
using ITensorMPS: ITensorMPS, MPS, siteinds

# Loschmidt echo of the periodic transverse-field Ising chain after a quench g0 → g1, with
# Jz = -1 and hx = g/2. Each pair of fermions (k, -k) is a two-level system.
function ising_echo(L, g0, g1, t)
    P = 1.0
    for k in π / L * (1:2:(L - 1))
        block(g) = Symmetric(0.5 * [g-cos(k) sin(k); sin(k) cos(k)-g])
        ψ = eigvecs(block(g0))[:, 1]
        P *= abs2(dot(ψ, cis(-t * Hermitian(Matrix(block(g1)))) * ψ))
    end
    return P
end

@testset "Loschmidt echo" begin
    ising(L, g; kwargs...) = XXZChain(L; Jxy=0.0, Jz=-1.0, hx=g / 2, kwargs...)
    times = [0.0, 0.7, 2.5, 3.0, 8.0]

    @testset "Ising chain, g = $g0 → $g1" for (g0, g1) in ((2.0, 0.5), (0.5, 2.0), (2.0, 1.5))
        L = 10
        _, ψ0 = groundstate(ising(L, g0; boundary=:periodic))
        exact = ising_echo.(L, g0, g1, times)
        for method in (:krylov, :chebyshev)
            P = loschmidt_echo(ising(L, g1; boundary=:periodic), ψ0, times; method)
            @test P ≈ exact rtol = 1e-6
            @test rate_function(P, L) ≈ -log.(exact) ./ L atol = 1e-6
        end
    end

    @testset "several targets" begin
        L = 6
        model = ising(L, 2.0)
        up, down = polarized_state(model), polarized_state(model; up=false)
        H = zeros(2^L, 2^L)
        for n in 1:2^L
            H[:, n] = apply_H!(zeros(2^L), [Float64(m == n) for m in 1:2^L], model)
        end
        exact = map(times) do t
            ψ = cis(-t * Hermitian(H)) * up
            abs2(ψ[1]) + abs2(ψ[end])
        end
        @test loschmidt_echo(model, up, times; targets=(up, down)) ≈ exact
        # Every state is a target, so nothing is lost.
        all_states = [Float64.(1:2^L .== n) for n in 1:2^L]
        @test loschmidt_echo(model, up, times; targets=all_states) ≈ ones(length(times))

        s = siteinds("S=1/2", L)
        mps = [polarized_state(MPS, model; up=u, sites=s) for u in (true, false)]
        @test loschmidt_echo(model, mps[1], times; targets=mps, cutoff=1e-13) ≈ exact rtol = 1e-3
        @test loschmidt_echo(model, mps[1], times; targets=mps[2:2], cutoff=1e-13) ≈
              loschmidt_echo(model, up, times; targets=(down,)) atol = 1e-4
        other = polarized_state(MPS, model)     # has site indices of its own
        @test_throws ArgumentError loschmidt_echo(model, mps[1], times; targets=(other,))
        complex_state = time_evolve(model, mps[1], 0.1)
        @test_throws ArgumentError loschmidt_echo(model, complex_state, times)
    end

    @testset "fixed nup" begin
        model = XXZChain(8; Jz=2.0, nup=4)
        exact = loschmidt_echo(XXZChain(8; Jz=2.0), neel_state(XXZChain(8)), times)
        @test loschmidt_echo(model, neel_state(model), times) ≈ exact
        @test loschmidt_echo(model, neel_state(MPS, model), times; cutoff=1e-13) ≈ exact rtol = 1e-2
    end

    @testset "driven model" begin
        ψ0 = groundstate(ising(6, 2.0))[2]
        constant = XXZChain(6; Jxy=0.0, Jz=-1.0, hx=t -> 0.25)
        @test loschmidt_echo(constant, ψ0, times) ≈
              loschmidt_echo(ising(6, 0.5), ψ0, times) rtol = 1e-6
        H = XXZChain(6; Jxy=0.0, Jz=-1.0, hx=t -> cos(t))
        ψ = time_evolve(H, ψ0, 3.0)
        @test loschmidt_echo(H, ψ0, [1.0, 3.0])[2] ≈ abs2(dot(ψ0, ψ)) rtol = 1e-6
    end

    model = ising(4, 1.0)
    ψ0 = polarized_state(model)
    @test_throws ArgumentError loschmidt_echo(model, ψ0, [1.0, 0.5])
    @test_throws ArgumentError loschmidt_echo(model, ψ0, [-1.0, 0.5])
    @test_throws DimensionMismatch loschmidt_echo(model, ψ0, [1.0]; targets=(ones(3),))
    @test_throws ArgumentError rate_function([0.5], 0)
end
