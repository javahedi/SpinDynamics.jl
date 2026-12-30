using Test
using LinearAlgebra
using SpinDynamics

function dense(model)
    N = length(model.states)
    H = zeros(N, N)
    for j in 1:N
        apply_H!(view(H, :, j), Float64.(1:N .== j), model)
    end
    return H
end

# Reference: classical Runge-Kutta for the dense Schrödinger equation
function rk4(H, ψ0, t1, t2; n)
    f(t, ψ) = -im .* (dense(H(t)) * ψ)
    h = (t2 - t1) / n
    ψ = ComplexF64.(ψ0)
    for k in 0:(n - 1)
        t = t1 + k * h
        k1 = f(t, ψ)
        k2 = f(t + h / 2, ψ .+ h / 2 .* k1)
        k3 = f(t + h / 2, ψ .+ h / 2 .* k2)
        k4 = f(t + h, ψ .+ h .* k3)
        ψ .+= h / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
    end
    return ψ
end

staggered(L; nup) = build_model(L; nup, onsite_field=[(-1.0)^i for i in 1:L])

@testset "DrivenModel" begin
    H = XXZChain(6; Jxy=t -> 1 + t, Jz=t -> 2t, hz=0.3, nup=3, boundary=:periodic)
    @test H isa DrivenModel
    @test dense(H(0.7)) ≈
          dense(XXZChain(6; Jxy=1.7, Jz=1.4, hz=0.3, nup=3, boundary=:periodic))
    @test XXZChain(6; nup=3) isa Model

    # Terms that share bonds, written in either order
    A = build_model(4; hopping=[(1, 2, 0.5)], zz=[(1, 2, 1.0), (3, 2, 0.4)])
    B = build_model(4; hopping=[(2, 1, 0.3)], zz=[(2, 3, 1.0)], onsite_field=1.0:4.0)
    @test dense(DrivenModel(A, sin => B, cos => A)(0.4)) ≈
          (1 + cos(0.4)) * dense(A) + sin(0.4) * dense(B)

    @test_throws ArgumentError DrivenModel(A, sin => XXZChain(4; nup=2))
    @test_throws ArgumentError DrivenModel(A, sin => 1.0)
    @test_throws ArgumentError DrivenModel(A, (t -> 1 / t) => B)(0.0)
end

@testset "Driven time evolution" begin
    chain = XXZChain(6; Jz=0.6, nup=3)
    H = DrivenModel(chain, (t -> 1.5cos(3t)) => staggered(6; nup=3),
                    (t -> 0.2t) => XXZChain(6; Jxy=0.0, nup=3))
    ψ0 = neel_state(chain)

    @testset "against Runge-Kutta" begin
        exact = rk4(H, ψ0, 0.0, 4.0; n=8000)
        for tol in (1e-5, 1e-8, 1e-10)
            @test norm(time_evolve(H, ψ0, 4.0; tol) - exact) < tol
        end
        @test norm(time_evolve(H, ψ0, 4.0; kry_m=4) - exact) < 1e-8
        @test norm(time_evolve(H, ψ0, 4.0; dtmax=0.05) - exact) < 1e-8
    end

    @testset "time intervals" begin
        ψ = time_evolve(H, ψ0, 5.0)
        @test norm(time_evolve(H, time_evolve(H, ψ0, 2.0), (2.0, 5.0)) - ψ) < 1e-7
        @test norm(time_evolve(H, ψ, (5.0, 0.0)) - ψ0) < 1e-7
        @test time_evolve(H, ψ0, (1.0, 1.0)) == ψ0
    end

    @testset "constant Hamiltonian" begin
        constant = DrivenModel(chain, (t -> 0.5) => staggered(6; nup=3))
        @test norm(time_evolve(constant, ψ0, 30.0) -
                   time_evolve(constant(0.0), ψ0, 30.0)) < 1e-7
    end

    @testset "jump" begin
        for t0 in range(1.0, 2.0; length=40)
            quench = DrivenModel(chain, (t -> t < t0 ? 0.0 : 2.0) => staggered(6; nup=3))
            exact = time_evolve(quench(t0), time_evolve(chain, ψ0, t0), 3.0 - t0)
            @test norm(time_evolve(quench, ψ0, 3.0) - exact) < 1e-7
        end
    end

    @testset "slow ramp follows the ground state" begin
        τ = 100.0
        ramp = XXZChain(6; Jz=t -> 2t / τ, nup=3)
        ψ = time_evolve(ramp, groundstate(ramp(0.0))[2], τ)
        @test abs2(dot(groundstate(ramp(τ))[2], ψ)) > 0.999
    end

    @testset "invalid input" begin
        @test_throws ArgumentError time_evolve(H, ψ0, 1.0; method=:chebyshev)
        @test_throws ArgumentError time_evolve(H, ψ0, 1.0; max_steps=2)
        @test_throws ArgumentError time_evolve(H, ψ0, 1.0; tol=0.0)
        @test_throws ArgumentError time_evolve(H, ψ0, Inf)
        @test_throws DimensionMismatch time_evolve(H, ones(3), 1.0)
        @test_throws ArgumentError time_evolve(XXZChain(6; Jz=sin, basis=false), ψ0, 1.0)
    end
end

@testset "Floquet" begin
    L, Ω = 6, 4.0
    T = 2π / Ω
    chain = XXZChain(L; Jz=0.6, nup=3)
    H = DrivenModel(chain, (t -> 1.5cos(Ω * t)) => staggered(L; nup=3))
    ψ0 = neel_state(chain)

    U = floquet_operator(H, T)
    @test norm(U' * U - I) < 1e-7

    states = stroboscopic((ψ, model) -> copy(ψ), H, ψ0, T, 5)
    @test length(states) == 6
    @test all(norm(states[k+1] - U^k * ψ0) < 1e-6 for k in 0:5)

    ε, Φ = floquet_spectrum(H, T)
    @test issorted(ε) && all(-π / T .< ε .<= π / T)
    @test norm(Φ' * Φ - I) < 1e-10
    @test norm(U * Φ - Φ * Diagonal(cis.(-T .* ε))) < 1e-7

    # The quasienergies do not depend on the starting phase of the drive.
    @test floquet_spectrum(H, T; t0=0.3).quasienergies ≈ ε atol = 1e-6

    @testset "square wave" begin
        square = DrivenModel(
            chain, (t -> sign(sin(Ω * t))) => staggered(L; nup=3))
        half(s) = exp(-im * T / 2 * (dense(chain) + s * dense(staggered(L; nup=3))))
        @test norm(floquet_operator(square, T) - half(-1) * half(1)) < 1e-6
    end

    @testset "undriven model" begin
        E = eigvals(Symmetric(dense(chain)))
        folded = sort(rem.(E, 2π / T, RoundNearest))
        static = DrivenModel(chain, zero => chain)
        @test floquet_spectrum(static, T).quasienergies ≈ folded atol = 1e-6
    end

    # A tilt oscillating fast with amplitude K rescales the hopping by J₀(K/Ω).
    @testset "dynamical localization" begin
        fast = 60.0
        tilt = build_model(L; nup=1, onsite_field=1.0:L)
        bandwidth(x) = begin
            shaken = DrivenModel(XXZChain(L; Jz=0.0, nup=1),
                                 (t -> x * fast * cos(fast * t)) => tilt)
            ε = floquet_spectrum(shaken, 2π / fast).quasienergies
            # The tilt sums to zero over a period, so ε = J₀ cos(k) up to O(1/Ω).
            maximum(ε) - minimum(ε)
        end
        @test bandwidth(1.0) / bandwidth(0.0) ≈ 0.7651976866 atol = 1e-2
        @test bandwidth(2.404825558) / bandwidth(0.0) < 1e-2
    end

    @test_throws ArgumentError floquet_operator(H, 1.1T)
    @test_throws ArgumentError floquet_spectrum(H, -T)
    @test_throws ArgumentError stroboscopic(magnetization_per_site, H, ψ0, T, -1)
end
