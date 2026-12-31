using Test
using LinearAlgebra
using Random
using SpinDynamics
using ITensorMPS: MPS, siteinds, inner

@testset "Dzyaloshinskii–Moriya interaction" begin
    # Dense H from products of spin operators, independent of apply_H!
    function dense_from_operators(m)
        full = build_model(m.L)
        N = length(full.states)
        op(i, a) = reduce(hcat, [create_spin_operator(i, a)(ComplexF64.(1:N .== k), full)
                                 for k in 1:N])
        S = [op(i, a) for a in (:x, :y, :z), i in 1:m.L]
        M = zeros(ComplexF64, N, N)
        for (i, j, J) in m.hopping_list
            M += 2J * (S[1, i] * S[1, j] + S[2, i] * S[2, j])
        end
        for (i, j, Jz) in m.zz_list
            M += Jz * S[3, i] * S[3, j]
        end
        for (i, j, D) in m.dm_list
            M += D * (S[1, i] * S[2, j] - S[2, i] * S[1, j])
        end
        for i in 1:m.L
            M += m.onsite_field[i] * S[3, i] + m.transverse_field[i] * S[1, i]
        end
        return M
    end
    dense(m) = reduce(hcat, [apply_H!(zeros(ComplexF64, SpinDynamics.SpinModel.dimension(m)),
                                      ComplexF64.(1:SpinDynamics.SpinModel.dimension(m) .== k), m)
                             for k in 1:SpinDynamics.SpinModel.dimension(m)])

    # Long-range couplings, with bonds written in both directions
    L = 6
    long_range(; kwargs...) = build_model(
        L; hopping=long_range_hopping(L, (i, j) -> 0.5 / (j - i)^2),
        zz=long_range_hopping(L, (i, j) -> 0.3 / (j - i)^2),
        dm=[(isodd(i) ? (i, j, 0.8 / (j - i)^2) : (j, i, -0.8 / (j - i)^2))
            for i in 1:L for j in (i + 1):L], onsite_field=0.1 .* (1:L), kwargs...)
    model = long_range(; nup=3)
    H = dense(model)
    keep = [Int(s) + 1 for s in model.states]
    ring(; L=6, nup=3, D=0.7, kwargs...) =
        XXZChain(L; Jz=0.6, D, nup, boundary=:periodic, kwargs...)

    @testset "matrix elements" begin
        full = long_range(; transverse_field=fill(0.2, L))
        @test dense(full) ≈ dense_from_operators(full)
        @test H ≈ dense_from_operators(long_range())[keep, keep]
        @test H ≈ H'
        @test all(b -> b[3] ≈ (b[1] < b[2] ? 1 : -1) * 0.8 / (b[1] - b[2])^2, model.dm_list)
        lattice = SquareLattice(3, 2; boundary=(:periodic, :open))
        m = XXZModel(lattice; D=(0.4, -0.9))
        @test length(m.dm_list) == 9
        @test dense(m) ≈ dense_from_operators(m)
        @test isempty(XXZChain(4).dm_list)
        @test_throws ArgumentError build_model(3; dm=[(1, 1, 0.5)])
        @test_throws ArgumentError apply_H!(zeros(20), ones(20), model)
    end

    @testset "ground state" begin
        E, ψ = groundstate(model)
        @test eltype(ψ) == ComplexF64
        @test E ≈ eigmin(Hermitian(H))
        @test norm(H * ψ - E * ψ) < 1e-8
        # In an open chain with nearest neighbours, a rotation turns D into a larger Jxy.
        rotated = first(groundstate(XXZChain(8; Jxy=hypot(1.0, 0.7), Jz=0.6, nup=4)))
        @test first(groundstate(XXZChain(8; Jz=0.6, D=0.7, nup=4))) ≈ rotated
        # In a ring, the twist does not fit.
        @test !(first(groundstate(ring())) ≈
                first(groundstate(ring(; D=0.0, Jxy=hypot(1.0, 0.7)))))
    end

    @testset "time evolution" begin
        ψ0 = neel_state(model)
        exact(t) = exp(-im * t * H) * ψ0
        for method in (:krylov, :chebyshev)
            @test time_evolve(model, ψ0, 3.0; method) ≈ exact(3.0) atol=1e-7
        end
        @test loschmidt_echo(model, ψ0, [1.0, 2.0]) ≈
              [abs2(dot(ψ0, exact(t))) for t in (1.0, 2.0)] atol=1e-8

        # A ramp of D, compared with many short steps of constant D
        ramp = XXZChain(4; D=t -> 0.5t, nup=2)
        ψ = complex(neel_state(XXZChain(4; nup=2)))
        for k in 1:400
            t = (k - 0.5) / 200
            ψ = exp(-im / 200 * dense(XXZChain(4; D=0.5t, nup=2))) * ψ
        end
        @test time_evolve(ramp, neel_state(ramp(0.0)), 2.0) ≈ ψ atol=1e-4
    end

    @testset "spectra of a ring" begin
        m = ring()
        E, ψ = groundstate(m)
        ω = collect(0.0:0.05:4.0)
        q = momenta(m)
        η = 0.1
        states = eigen(Hermitian(dense(m)))
        S = dynamical_structure_factor(m, ψ, q, ω; eta=η)
        exact = map(Iterators.product(q, ω)) do (qi, w)
            ϕ = SpinDynamics.Hamiltonian.Sz_q_vector(m, ψ, qi)
            sum(abs2(dot(v, ϕ)) * η / π / ((w - e + E)^2 + η^2)
                for (e, v) in zip(states.values, eachcol(states.vectors)))
        end
        @test S ≈ exact atol=1e-7

        # Without inversion symmetry, the transverse spectrum differs between q and -q.
        for component in (:pm, :mp)
            T = dynamical_structure_factor(m, ψ, q, ω; eta=η, component)
            @test norm(T[2, :] - T[end, :]) > 0.1
            k = q[findmin(k -> (s = SymmetricModel(m; momentum=k);
                                first(groundstate(s; vector=false))), q)[2]]
            sector = SymmetricModel(m; momentum=k)
            Es, ψs = groundstate(sector)
            @test Es ≈ E
            @test dynamical_structure_factor(sector, ψs, q, ω; eta=η, component) ≈ T atol=1e-6
        end
    end

    @testset "KPM and finite temperature" begin
        m = ring()
        E, ψ = groundstate(m)
        q = momenta(m)
        ω = collect(-1.0:0.005:5.0)
        for component in (:zz, :pm)
            weights = [sum(dynamical_structure_factor(m, ψ, q, ω; method, component); dims=2) .* 0.005
                       for method in (:lanczos, :kpm)]
            component === :zz || @test abs(weights[2][2] - weights[2][end]) > 0.05
            @test weights[1] ≈ weights[2] rtol=0.1
        end
        states = eigen(Hermitian(dense(m)))
        weight = exp.(-2.0 .* (states.values .- states.values[1]))
        energy(ϕ, model) = real(dot(ϕ, apply_H!(similar(ϕ), ϕ, model)))
        r = thermal_average(energy, m, 2.0; samples=400, rng=Xoshiro(3))
        @test r.value ≈ dot(weight, states.values) / sum(weight) atol=5 * r.error
    end

    @testset "symmetry sectors" begin
        for nup in (3, nothing)
            m = ring(; nup)
            sectors = [SymmetricModel(m; momentum=k) for k in momenta(m)]
            energies = sort(reduce(vcat, [eigvals(Hermitian(dense(s))) for s in sectors]))
            @test energies ≈ eigvals(Hermitian(dense(m)))
        end
        m = ring()
        sector = SymmetricModel(m; momentum=0)
        E, ψ = groundstate(sector)
        full = expand_state(sector, ψ, m)
        @test norm(apply_H!(zero(full), full, m) - E * full) < 1e-7
        @test_throws ArgumentError SymmetricModel(m; momentum=0, reflection=1)
        @test_throws ArgumentError SymmetricModel(m; spinflip=1)
        @test_throws ArgumentError apply_H!(zeros(length(ψ)), real(ψ), sector)

        # D changes its direction in the middle, so the mirror image is the same.
        mirror = build_model(5; hopping=nn_hopping(5, 0.5), nup=2,
                             dm=[(1, 2, 0.6), (2, 3, 0.4), (4, 3, 0.4), (5, 4, 0.6)])
        energies = [eigvals(Hermitian(dense(SymmetricModel(mirror; symmetries=[5:-1:1 => χ]))))
                    for χ in (1, -1)]
        @test sort(reduce(vcat, energies)) ≈ eigvals(Hermitian(dense(mirror)))
    end

    @testset "truncated Wigner" begin
        TW = SpinDynamics.TruncatedWigner
        up = [true, false, true, true, false, false]
        ψ = ComplexF64.(model.states .== sum(UInt64(1) << (i - 1) for i in findall(up)))
        Sz = magnetization_per_site(exp(-2.0im * H) * ψ, model)
        r = ctwa(model, up, [2.0]; clusters=[[3, 1, 6, 2, 5, 4]], samples=1500, rng=Xoshiro(1))
        @test all(abs.(r.spins[3, :, 1] .- Sz) .<= 5 .* r.error[3, :, 1] .+ 1e-6)

        # Clusters of one site follow the same trajectories as single spins.
        free = long_range()
        directions = TW._directions(free, up)
        spins = TW.SpinSystem(free, directions)
        clusters = TW.ClusterSystem(free, directions, [[i] for i in 1:L])
        final(sys) = (x = TW._sample(sys, Xoshiro(2), :discrete); out = zeros(3, L);
            TW._trajectory!((k, x) -> TW._spins!(out, x, sys), x, [3.0], 0.01, sys,
                            TW._cache(sys), ntuple(_ -> similar(x), 5)); out)
        @test final(spins) ≈ final(clusters) atol=1e-7

        # A strong DM bond is a strong coupling.
        m = build_model(4; hopping=[(1, 2, 0.5)], dm=[(4, 2, 3.0), (3, 1, -0.1)], basis=false)
        @test rg_clusters(m) == [[2, 4], [1, 3]]
    end

    @testset "matrix product states" begin
        ϕ0 = neel_state(MPS, model)
        E, ϕ = groundstate(model; method=:dmrg, nsweeps=15)
        @test E ≈ eigmin(Hermitian(H)) atol=1e-6
        ψt = exp(-im * H) * neel_state(model)
        ϕt = time_evolve(model, ϕ0, 1.0; dt=0.05)
        @test magnetization_per_site(ϕt, model) ≈ magnetization_per_site(ψt, model) atol=1e-3
        other = domain_wall_state(MPS, model; sites=siteinds(ϕ0))
        P = loschmidt_echo(model, ϕ0, [0.5, 1.0]; targets=(ϕ0, other))
        @test P ≈ loschmidt_echo(model, neel_state(model), [0.5, 1.0];
                                 targets=(neel_state(model), domain_wall_state(model))) atol=1e-3
        @test loschmidt_echo(model, ϕ, [1.0]) ≈ [1.0] atol=1e-3
    end
end
