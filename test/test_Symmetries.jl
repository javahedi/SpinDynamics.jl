using Test
using LinearAlgebra
using Random
using SpinDynamics
using SpinDynamics.SpinModel: dimension, scalartype

function dense_matrix(model)
    N, T = dimension(model), scalartype(model)
    H = zeros(T, N, N)
    for j in 1:N
        e = zeros(T, N)
        e[j] = 1
        apply_H!(view(H, :, j), e, model)
    end
    return H
end

# The sectors together must hold every eigenvalue of the full model exactly once.
function test_spectrum(model, sectors)
    full = eigvals(Hermitian(dense_matrix(model)))
    parts = Float64[]
    for sector in sectors
        dimension(sector) == 0 && continue
        H = dense_matrix(sector)
        @test H ≈ H'
        append!(parts, eigvals(Hermitian(H)))
    end
    @test length(parts) == length(full)
    @test sort(parts) ≈ full
end

@testset "Sectors of a chain have the full spectrum" begin
    for (L, nup, hx) in ((8, 4, 0.0), (7, 3, 0.0), (10, 5, 0.0), (6, nothing, 0.4))
        model = XXZChain(L; Jxy=1.0, Jz=0.6, hx, nup, boundary=:periodic)
        flips = 2 * something(nup, 0) == L || isnothing(nup) ? (1, -1) : (nothing,)
        test_spectrum(model, [SymmetricModel(model; momentum=k) for k in momenta(model)])
        test_spectrum(model, [SymmetricModel(model; momentum=k, spinflip=f)
                              for k in momenta(model) for f in flips])
        special = iseven(L) ? (0.0, Float64(π)) : (0.0,)
        test_spectrum(model, [
            [SymmetricModel(model; momentum=k, reflection=r, spinflip=f)
             for k in special for r in (1, -1) for f in flips];
            [SymmetricModel(model; momentum=k, spinflip=f)
             for k in momenta(model) if !any(≈(k), special) for f in flips]
        ])
    end

    # A field, longer bonds, and a model without any reflection-independent simplification
    L = 8
    bonds = [(i, mod1(i + d, L), J) for i in 1:L for (d, J) in ((1, 0.5), (2, 0.2))]
    model = build_model(L; nup=3, hopping=bonds, zz=bonds, onsite_field=fill(0.3, L))
    test_spectrum(model, [SymmetricModel(model; momentum=k) for k in momenta(model)])
end

@testset "Sectors of lattices and open chains" begin
    for lattice in (SquareLattice(4, 2; boundary=:periodic),
                    TriangularLattice(3, 3; boundary=:periodic),
                    HoneycombLattice(2, 2; boundary=:periodic))
        L = size(lattice.positions, 2)
        model = XXZModel(lattice; Jz=0.7, nup=L ÷ 2)
        flips = iseven(L) ? (1, -1) : (nothing,)
        test_spectrum(model, [SymmetricModel(model; lattice, momentum=k, spinflip=f)
                              for k in momenta(lattice) for f in flips])
    end

    model = XXZChain(8; Jz=0.7, nup=4)
    test_spectrum(model, [SymmetricModel(model; reflection=r, spinflip=f)
                          for r in (1, -1) for f in (1, -1)])
    test_spectrum(model, [SymmetricModel(model; symmetries=[8:-1:1 => r]) for r in (1, -1)])
    test_spectrum(model, [SymmetricModel(model)])
end

@testset "Ground state in a symmetry sector" begin
    for (L, k, r, f) in ((12, 0, 1, 1), (10, π, -1, -1))
        full = XXZChain(L; nup=L ÷ 2, boundary=:periodic)
        E0, ψ0 = groundstate(full; lanc_m=200)
        small = XXZChain(L; nup=L ÷ 2, boundary=:periodic, basis=false)
        sector = SymmetricModel(small; momentum=k, reflection=r, spinflip=f)
        E, ψ = groundstate(sector; lanc_m=200)
        @test ψ isa Vector{Float64}
        @test E ≈ E0 atol=1e-10
        expanded = expand_state(sector, ψ, full)
        @test abs(dot(expanded, ψ0)) ≈ 1 atol=1e-10
        @test groundstate(sector; precision=Float32, vector=false)[1] ≈ E0 atol=1e-5
        @test groundstate(sector; start=s -> 1.0 + count_ones(s & 0b11), lanc_m=200)[1] ≈ E0

        # Observables
        q = momenta(sector)
        @test structure_factor(sector, ψ, q) ≈ structure_factor(full, ψ0, q) atol=1e-8
        ω = 0.0:0.1:4.0
        for component in (:zz, :pm, :mp)
            @test dynamical_structure_factor(sector, ψ, q, ω; component) ≈
                  dynamical_structure_factor(full, ψ0, q, ω; component) atol=1e-6
            scale = (; a=1.1L / 2, b=0.0)
            @test dynamical_structure_factor(sector, ψ, q, ω; component, method=:kpm, scale...) ≈
                  dynamical_structure_factor(full, ψ0, q, ω; component, method=:kpm, scale...) atol=1e-8
        end
        # With bounds estimated for each sector: the integral over ω is S(q).
        fine = -0.5:0.001:10
        S = dynamical_structure_factor(sector, ψ, [π], fine; method=:kpm)
        @test sum(S) * step(fine) ≈ only(structure_factor(sector, ψ, [π])) rtol=0.01
    end
end

@testset "Spectra from complex sectors and on lattices" begin
    full = XXZChain(9; nup=4, boundary=:periodic)
    small = XXZChain(9; nup=4, boundary=:periodic, basis=false)
    q = momenta(full)
    ω = 0.0:0.1:4.0
    sector = SymmetricModel(small; momentum=q[3])
    E, ψ = groundstate(sector; lanc_m=200)
    @test ψ isa Vector{ComplexF64}
    φ = expand_state(sector, ψ, full)
    @test norm(φ) ≈ 1
    @test norm(apply_H!(similar(φ), φ, full) - E * φ) < 1e-9
    @test structure_factor(sector, ψ, q) ≈ structure_factor(full, φ, q)
    @test dynamical_structure_factor(sector, ψ, q, ω; component=:pm) ≈
          dynamical_structure_factor(full, φ, q, ω; component=:pm) atol=1e-6

    lattice = SquareLattice(4, 3; boundary=(:periodic, :periodic))
    full = XXZModel(lattice; nup=6)
    sector = SymmetricModel(XXZModel(lattice; nup=6, basis=false);
                            lattice, momentum=momenta(lattice)[1], spinflip=1)
    _, ψ = groundstate(sector; lanc_m=200)
    φ = expand_state(sector, ψ, full)
    q = momenta(lattice)
    @test dynamical_structure_factor(sector, ψ, q, ω) ≈
          dynamical_structure_factor(full, φ, q, ω) atol=1e-6
    @test structure_factor(sector, ψ, q) ≈ structure_factor(full, φ, q)
end

@testset "Time evolution in a symmetry sector" begin
    full = XXZChain(10; Jz=0.5, nup=5, boundary=:periodic)
    small = XXZChain(10; Jz=0.5, nup=5, boundary=:periodic, basis=false)
    sector = SymmetricModel(small; momentum=2π / 10, spinflip=-1)
    ψ = normalize!(randn(MersenneTwister(1), ComplexF64, dimension(sector)))
    for method in (:krylov, :chebyshev)
        a = expand_state(sector, time_evolve(sector, ψ, 1.5; method), full)
        b = time_evolve(full, expand_state(sector, ψ, full), 1.5; method)
        @test a ≈ b atol=1e-8
    end
end

@testset "Loschmidt echo in a symmetry sector" begin
    # Transverse-field Ising chain, whose magnetization is not conserved
    ising(hx; basis=true) = XXZChain(8; Jxy=0.0, Jz=-1.0, hx, boundary=:periodic, basis)
    before, after = (SymmetricModel(ising(hx; basis=false); momentum=0, reflection=1, spinflip=1)
                     for hx in (1.0, 0.25))
    _, ψ = groundstate(before)
    _, φ = groundstate(ising(1.0))
    times = 0:0.5:5
    @test loschmidt_echo(after, ψ, times) ≈ loschmidt_echo(ising(0.25), φ, times) atol=1e-8
end

@testset "Invalid symmetries" begin
    periodic = XXZChain(8; nup=4, boundary=:periodic, basis=false)
    @test_throws ArgumentError SymmetricModel(XXZChain(8; nup=4); momentum=0)
    @test_throws ArgumentError SymmetricModel(periodic; momentum=0.1)
    @test_throws ArgumentError SymmetricModel(periodic; momentum=π / 4, reflection=1)
    @test_throws ArgumentError SymmetricModel(periodic; spinflip=2)
    @test_throws ArgumentError SymmetricModel(XXZChain(8; nup=3); spinflip=1)
    @test_throws ArgumentError SymmetricModel(XXZChain(8; hz=0.1); spinflip=1)
    @test_throws ArgumentError SymmetricModel(XXZModel(Ladder(4)); reflection=1)
    @test_throws ArgumentError SymmetricModel(periodic; symmetries=[[2, 1, 3:8...] => 1])
    disordered = build_model(8; onsite_field=randn(8))
    @test_throws ArgumentError SymmetricModel(disordered; reflection=1)
    sector = SymmetricModel(periodic; momentum=0)
    @test_throws ArgumentError groundstate(sector; method=:dmrg)
    @test_throws ArgumentError dynamical_structure_factor(
        sector, ones(dimension(sector)), [0.1], [0.0])
end
