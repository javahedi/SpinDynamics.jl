using Test
using LinearAlgebra
using Random
using SpinDynamics
using ITensorMPS: ITensorMPS, MPS

# Dense matrix of Σ J (S⁺S⁻ + S⁻S⁺) + Σ Jz SᶻSᶻ + Σ h Sᶻ + Σ hx Sˣ from Kronecker products
function kron_hamiltonian(L; hopping, zz, h, hx)
    sx, sz = [0 0.5; 0.5 0], [-0.5 0; 0 0.5]       # basis order: down, up
    sp = [0 0; 1.0 0]
    # Site 1 is the lowest bit, so it is the last factor.
    at(op, i) = kron(Matrix(I, 2^(L - i), 2^(L - i)), op, Matrix(I, 2^(i - 1), 2^(i - 1)))
    H = sum(h[i] * at(sz, i) + hx[i] * at(sx, i) for i in 1:L)
    for (i, j, J) in hopping
        flip = at(sp, i) * at(sp', j)
        H += J * (flip + flip')
    end
    for (i, j, Jz) in zz
        H += Jz * at(sz, i) * at(sz, j)
    end
    return H
end

# Kinks left by a ramp g: 2 → 0 with dg/dt = -1/τ in a periodic Ising chain with Jz = -J and
# hx = gJ/2, per site. Each pair of fermions (k, -k) is an independent two-level system.
function exact_kink_density(L, J, τ; n=4000)
    dt = 2τ / n
    total = 0.0
    for k in π / L * (1:2:(L - 1))
        block(g) = J / 2 * [g-cos(k) sin(k); sin(k) cos(k)-g]
        ψ = ComplexF64.(eigvecs(Symmetric(block(2.0)))[:, 1])
        for m in 1:n
            ψ = cis(-dt * Hermitian(block(2 - (m - 0.5) * dt / τ))) * ψ
        end
        total += abs2(dot(eigvecs(Symmetric(block(0.0)))[:, 2], ψ))
    end
    return 2total / L
end

@testset "Transverse field" begin
    L = 6
    rng = Xoshiro(1)
    hopping = [(1, 2, 0.4), (2, 3, 0.7), (6, 1, -0.3)]
    zz = [(1, 2, 0.9), (4, 6, -0.5)]
    h, hx = randn(rng, L), randn(rng, L)
    model = build_model(L; hopping, zz, onsite_field=h, transverse_field=hx)
    H = kron_hamiltonian(L; hopping, zz, h, hx)

    @testset "against Kronecker products" begin
        for ψ in (randn(rng, 2^L), randn(rng, ComplexF64, 2^L))
            @test apply_H!(similar(ψ), ψ, model) ≈ H * ψ
        end
        @test groundstate(model)[1] ≈ eigmin(Symmetric(H))
        ψ0 = neel_state(model)
        for method in (:krylov, :chebyshev)
            @test time_evolve(model, ψ0, 3.0; method) ≈ cis(-3.0 * Hermitian(H)) * ψ0
        end
    end

    @testset "constructors" begin
        @test XXZChain(L; hx=0.3).transverse_field == fill(0.3, L)
        @test XXZModel(Ladder(3); hx=0.3).transverse_field == fill(0.3, L)
        @test XXZChain(L; hx=0.0, nup=3) isa Model
        @test_throws ArgumentError XXZChain(L; hx=0.3, nup=3)
        @test_throws ArgumentError XXZChain(L; hx=t -> t, nup=3)
        @test_throws ArgumentError build_model(L; transverse_field=ones(L + 1))

        driven = XXZChain(L; Jz=t -> -t, hx=t -> 2t, hz=0.1)
        @test driven(0.4).transverse_field ≈ fill(0.8, L)
        @test driven(0.4).zz_list == XXZChain(L; Jz=-0.4).zz_list
    end

    @testset "DTWA and cTWA" begin
        # Without couplings between clusters, the spins precess exactly.
        free = build_model(4; onsite_field=h[1:4], transverse_field=hx[1:4])
        times = 0.0:0.5:2.0
        up = [true, false, true, true]
        exact = map(times) do t
            ψ = time_evolve(free, polarized_state_with_flips(free, [2]), t)
            magnetization_per_site(ψ, free)
        end
        for (method, kwargs) in ((dtwa, (;)), (ctwa, (; cluster_size=2)))
            # The mean over the samples is exact only up to the sampling error.
            result = method(free, up, times; samples=4000, rng=Xoshiro(2), kwargs...)
            for (k, m) in enumerate(exact)
                @test result.spins[3, :, k] ≈ m atol = 0.05
            end
        end
        # A single cluster is exact in the couplings too.
        coupled = build_model(3; hopping=[(1, 2, 0.4)], zz=[(2, 3, 0.9)],
                              onsite_field=h[1:3], transverse_field=hx[1:3])
        whole = ctwa(coupled, trues(3), [1.0]; cluster_size=3, samples=4000, rng=Xoshiro(3))
        ψ = time_evolve(coupled, polarized_state(coupled), 1.0)
        @test whole.spins[3, :, 1] ≈ magnetization_per_site(ψ, coupled) atol = 0.05
    end

    @testset "matrix product states" begin
        E, ψ = groundstate(model; method=:dmrg)
        @test E ≈ eigmin(Symmetric(H)) atol = 1e-6
        evolved = time_evolve(model, neel_state(MPS, model), 1.0)
        exact = time_evolve(model, neel_state(model), 1.0)
        @test magnetization_per_site(evolved, model) ≈
              magnetization_per_site(exact, model) atol = 1e-4
    end
end

@testset "Transverse-field Ising chain" begin
    L = 10
    ising(g) = XXZChain(L; Jxy=0.0, Jz=-1.0, hx=g isa Function ? t -> g(t) / 2 : g / 2,
                        boundary=:periodic)

    @testset "ground-state energy, g = $g" for g in (0.5, 1.0, 2.0)
        momenta = π / L * (1:2:(L - 1))
        exact = -0.5 * sum(k -> sqrt(1 + g^2 - 2g * cos(k)), momenta)
        @test groundstate(ising(g))[1] ≈ exact
    end

    @testset "kinks after a ramp, τ = $τ" for τ in (1.0, 8.0)
        H = ising(t -> 2 - t / τ)
        ψ = time_evolve(H, groundstate(H(0.0))[2], 2τ)
        # The final Hamiltonian counts the kinks: each one costs J/2.
        energy = real(dot(ψ, apply_H!(similar(ψ), ψ, H(2τ))))
        @test 2 * (energy + L / 4) / L ≈ exact_kink_density(L, 1.0, τ) atol = 1e-5
    end
end
