using Test
using LinearAlgebra
using SpinDynamics

@testset "Lattices" begin
    @testset "geometry" begin
        # Distance between sites on the periodic cluster
        function distance(lattice, i, j)
            r = lattice.positions[:, i] - lattice.positions[:, j]
            return minimum(norm(r + lattice.vectors * [n1, n2] .* 1.0)
                for n1 in lattice.size[1] .* (-1:1), n2 in lattice.size[2] .* (-1:1))
        end
        for (build, neighbours) in
                ((SquareLattice, 4), (TriangularLattice, 6), (HoneycombLattice, 3))
            lattice = build(3, 4; boundary=:periodic)
            bonds = reduce(vcat, lattice.bonds)
            N = size(lattice.positions, 2)
            @test length(bonds) == N * neighbours ÷ 2
            @test allunique(minmax.(first.(bonds), last.(bonds)))
            @test all(count(b -> i in b, bonds) == neighbours for i in 1:N)
            @test all(distance(lattice, i, j) ≈ 1 for (i, j) in bonds)

            q = momenta(lattice)
            @test length(q) == 12
            @test allunique(round.(qi; digits=8) for qi in q)
            for n in 1:2, qi in q
                @test cis(dot(qi, lattice.size[n] * lattice.vectors[:, n])) ≈ 1
            end

            # Open boundaries keep the bonds that do not wrap around.
            open = build(3, 4)
            @test all(norm(open.positions[:, i] - open.positions[:, j]) ≈ 1
                      for (i, j) in reduce(vcat, open.bonds))
            @test issubset(reduce(vcat, open.bonds), bonds)
        end

        ladder = Ladder(4; legs=2, boundary=:periodic)
        @test length.(ladder.bonds) == [8, 4]
        @test (1, 2) in ladder.bonds[2]
        @test ladder.positions[:, 1:3] == [0 0 1; 0 1 0]
        @test momenta(ladder)[1:2] ≈ [[0, 0], [0, π]]
        @test length.(Ladder(4).bonds) == [6, 4]
        @test length.(SquareLattice(4, 3; boundary=(:open, :periodic)).bonds) == [9, 12]
        # Two sites around a periodic direction share one bond.
        @test length.(SquareLattice(4, 2; boundary=:periodic).bonds) == [8, 4]

        @test_throws ArgumentError SquareLattice(4, 4; boundary=:closed)
        @test_throws ArgumentError SquareLattice(0, 4)
    end

    @testset "models" begin
        # Ground-state energy per site of the 4 × 4 Heisenberg model: -0.701780
        square = XXZModel(SquareLattice(4, 4; boundary=:periodic); nup=8)
        E0, _ = groundstate(square)
        @test E0 / 16 ≈ -0.701780 atol=1e-6

        ladder = XXZModel(Ladder(3); Jxy=(1, 2), Jz=(3, 4), hz=0.5, nup=2)
        @test (1, 2, 1.0) in ladder.hopping_list && (1, 3, 0.5) in ladder.hopping_list
        @test (1, 2, 4.0) in ladder.zz_list && (1, 3, 3.0) in ladder.zz_list
        @test ladder.onsite_field == fill(0.5, 6)
        @test_throws ArgumentError XXZModel(Ladder(3); Jxy=(1, 2, 3))

        @test build_model(3).positions == [0 1 2]
        @test build_model(2; positions=[(0, 1.5), (2, 3)]).positions == [0 2; 1.5 3]
        @test_throws ArgumentError build_model(3; positions=[0, 1])
        @test_throws ArgumentError build_model(2; positions=[(0, 1), (0, 1, 2)])

        # Driven models keep the positions.
        H = DrivenModel(ladder, sin => build_model(6; nup=2, onsite_field=1:6))
        @test H(0.3).positions == ladder.positions
    end

    # An open, twisted cluster without any symmetry, against exact diagonalization
    @testset "S(q, ω) against exact diagonalization" begin
        L = 6
        lattice = TriangularLattice(3, 2)
        r = lattice.positions
        field = [0.4 + 0.3 * sin(i) for i in 1:L]
        bonds = reduce(vcat, lattice.bonds)
        cluster(nup) = build_model(
            L; nup, positions=r, onsite_field=field,
            hopping=[(i, j, 0.5 + 0.01i) for (i, j) in bonds],
            zz=[(i, j, 0.7 - 0.02j) for (i, j) in bonds],
        )
        full, model = cluster(nothing), cluster(3)
        N = 2^L
        unit(j) = Float64.(1:N .== j)
        F = eigen(Symmetric(reduce(hcat, [apply_H!(zeros(N), unit(j), full) for j in 1:N])))
        site_operator(s, op) =
            reduce(hcat, [create_spin_operator(s, op)(unit(j), full) for j in 1:N])
        O(q, op) = F.vectors' * sum(
            cis(q[1] * r[1, s] + q[2] * r[2, s]) / sqrt(L) * site_operator(s, op)
            for s in 1:L) * F.vectors

        q = [(0, 0), (1.3, -0.4), (0.2, 2.9)]
        ω, η = collect(-3.0:0.1:5.0), 0.15
        states = Int.(model.states) .+ 1
        E0, ψ0 = groundstate(model)
        Ψ = zeros(N)
        Ψ[states] = ψ0
        lorentz(x) = η / π / (x^2 + η^2)
        gauss(x, σ) = exp(-x^2 / 2σ^2) / (σ * sqrt(2π))

        @testset "$component" for (component, op) in ((:zz, :z), (:pm, :minus), (:mp, :plus))
            weights = [abs2.(O(qi, op) * F.vectors' * Ψ) for qi in q]
            exact(f, x) = [sum(w .* f.(xi .- F.values .+ E0)) for w in weights, xi in x]

            S = dynamical_structure_factor(model, ψ0, q, ω; component, eta=η)
            @test S ≈ exact(lorentz, ω) atol=1e-8

            grid = collect(-6.0:0.002:8.0)
            S = dynamical_structure_factor(
                model, ψ0, q, grid; component, method=:kpm, kpm_m=800)
            smooth = S * [gauss(g - x, 0.2) * 0.002 for g in grid, x in ω]
            @test smooth ≈ exact(x -> gauss(x, 0.2), ω) rtol=1e-2

            β = 0.8
            sector = [n for n in 1:N if norm(F.vectors[states, n]) > 0.5]
            p = exp.(-β .* F.values[sector])
            p ./= sum(p)
            thermal = [
                sum(p[k] * abs2(Oq[m, n]) * gauss(x - F.values[m] + F.values[n], η)
                    for (k, n) in enumerate(sector), m in 1:N)
                for Oq in [O(qi, op) for qi in q], x in ω]
            basis = [Float64.(1:length(states) .== j) for j in eachindex(states)]
            S = dynamical_structure_factor(model, q, ω; β, component, eta=η, starts=basis)
            @test S ≈ thermal atol=1e-6
        end

        # Static structure factor from its definition
        Sz = [real(dot(Ψ, site_operator(s, :z) * Ψ)) for s in 1:L]
        exact = map(q) do qi
            phase = [cis(dot(collect(qi), r[:, s])) for s in 1:L]
            v = sum(phase[s] * site_operator(s, :z) * Ψ for s in 1:L)
            (norm(v)^2 - abs2(sum(phase .* Sz))) / L
        end
        @test structure_factor(model, ψ0, q) ≈ exact atol=1e-10

        # Site-resolved KPM correlations
        C = run_kpm_dynamical(model, ω; ψ=ψ0, n=100)
        direct = dynamical_structure_factor(model, ψ0, q[2:2], ω; method=:kpm, kpm_m=100)
        @test SpinDynamics.Sqω(C, q[2], model.positions) ≈ vec(direct) rtol=1e-2
    end

    @testset "chains" begin
        chain = XXZChain(8; Jz=0.6, nup=3, boundary=:periodic)
        ladder = XXZModel(Ladder(8; legs=1, boundary=:periodic); Jz=0.6, nup=3)
        _, ψ0 = groundstate(chain)
        ω = 0.0:0.1:3.0
        q = momenta(chain)
        S = dynamical_structure_factor(chain, ψ0, q, ω)
        @test dynamical_structure_factor(ladder, ψ0, [(qx, 0) for qx in q], ω) ≈ S
        @test dynamical_structure_factor(chain, ψ0, [(qx,) for qx in q], ω) ≈ S

        Sq = structure_factor(chain, ψ0)
        @test structure_factor(chain, ψ0, q) ≈ [Sq[qx] for qx in q]
    end

    @testset "triplons of a ladder with strong rungs" begin
        # To first order in the leg coupling J, a triplet on one rung moves with energy
        # J⊥ + J cos(k) and appears at ky = π.
        J, η = 0.05, 0.01
        lattice = Ladder(6; boundary=:periodic)
        model = XXZModel(lattice; Jxy=(J, 1), Jz=(J, 1), nup=6)
        _, ψ0 = groundstate(model)
        ω = collect(0.8:0.001:1.2)
        q = filter(q -> q[2] ≈ π, momenta(lattice))
        @test length(q) == 6
        S = dynamical_structure_factor(model, ψ0, q, ω; eta=η)
        for (iq, qi) in enumerate(q)
            @test ω[argmax(S[iq, :])] ≈ 1 + J * cos(qi[1]) atol=2J^2
        end
        # A uniform rung has no matrix element for a single triplon.
        @test maximum(dynamical_structure_factor(model, ψ0, [(π, 0)], ω; eta=η)) <
              1e-2 * maximum(S)
    end

    @testset "momenta must match the lattice" begin
        model = XXZModel(Ladder(2); nup=2)
        _, ψ0 = groundstate(model)
        for q in ([0.0, π], [π, (0, π)], [(0, 0, 0)])
            @test_throws ArgumentError dynamical_structure_factor(model, ψ0, q, [1.0])
            @test_throws ArgumentError dynamical_structure_factor(model, q, [1.0]; β=1.0)
            @test_throws ArgumentError structure_factor(model, ψ0, q)
        end
        @test_throws ArgumentError structure_factor(model, ψ0)
        @test_throws ArgumentError momenta(model)
        chain = XXZChain(4; nup=2)
        @test_throws ArgumentError dynamical_structure_factor(chain, ψ0, [(0, π)], [1.0])
    end
end
