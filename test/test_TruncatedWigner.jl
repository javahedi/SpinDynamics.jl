using Test
using LinearAlgebra
using Random
using SpinDynamics

@testset "Truncated Wigner methods" begin
    TW = SpinDynamics.TruncatedWigner

    # Exact ⟨Sᵃᵢ(t)⟩ and ⟨SᶻᵢSᶻⱼ⟩ from the full Hilbert space
    function exact_spins(model, directions, times)
        full = build_model(model.L; hopping=model.hopping_list, zz=model.zz_list,
                           onsite_field=model.onsite_field)
        # Bit i-1 is set for an up spin on site i, so site 1 is the fastest index.
        spinor(i) = reverse(TW._spinors(view(directions, :, i))[:, 1])
        ψ0 = foldl((ψ, i) -> kron(spinor(i), ψ), 2:model.L; init=spinor(1))
        S = zeros(3, model.L, length(times))
        C = zeros(model.L, model.L, length(times))
        for (k, t) in enumerate(times)
            ψ = time_evolve(full, ψ0, t)
            for i in 1:model.L, (a, op) in enumerate((:x, :y, :z))
                S[a, i, k] = real(dot(ψ, create_spin_operator(i, op)(ψ, full)))
            end
            for i in 1:model.L, j in 1:model.L
                C[i, j, k] = real(dot(create_spin_operator(i, :z)(ψ, full),
                                      create_spin_operator(j, :z)(ψ, full)))
            end
        end
        return S, C
    end
    within_error(r, exact) = all(abs.(r.spins .- exact) .<= 5 .* r.error .+ 1e-6)

    L = 5
    times = [0.0, 0.6, 2.0]
    tilted = randn(Xoshiro(1), 3, L)
    tilted ./= sqrt.(sum(abs2, tilted; dims=1))
    chain = build_model(
        L; hopping=nn_hopping(L, 0.5), zz=nn_hopping(L, 0.7),
        onsite_field=[0.3 * i for i in 1:L], basis=false)

    @testset "initial state, $method" for method in (dtwa, ctwa)
        S, C = exact_spins(chain, tilted, [0.0])
        r = method(chain, tilted, [0.0]; samples=4000, rng=Xoshiro(2), correlations=true)
        @test within_error(r, S)
        @test r.correlations ≈ C atol=0.03
    end

    @testset "DTWA is exact for Ising couplings" begin
        ising = build_model(
            L; zz=long_range_hopping(L, (i, j) -> 1.0 / abs(i - j)),
            onsite_field=fill(0.4, L), basis=false)
        # This needs spins that start along one of the axes.
        axes = Float64[1 0 -1 0 0; 0 1 0 -1 0; 0 0 0 0 1]
        S, _ = exact_spins(ising, axes, times)
        r = dtwa(ising, axes, times; samples=4000, rng=Xoshiro(3))
        @test within_error(r, S)
        @test maximum(r.error) < 0.02
    end

    @testset "cTWA is exact within one cluster" begin
        S, C = exact_spins(chain, tilted, times)
        r = ctwa(chain, tilted, times; cluster_size=L, samples=1000, rng=Xoshiro(4),
                 correlations=true)
        @test within_error(r, S)
        @test r.correlations ≈ C atol=0.1
    end

    @testset "cTWA approaches the exact result" begin
        ladder = XXZChain(6; basis=false)
        up = isodd.(1:6)
        S, _ = exact_spins(ladder, TW._directions(ladder, up), [2.0])
        deviation(r) = norm(r.spins[3, :, 1] - S[3, :, 1])
        run(c) = ctwa(ladder, up, [2.0]; cluster_size=c, samples=1000, rng=Xoshiro(5))
        @test deviation(run(6)) < deviation(run(1))
        @test deviation(run(6)) < 0.1
    end

    @testset "single-site clusters reproduce DTWA trajectories" begin
        spins = TW.SpinSystem(chain, tilted)
        clusters = TW.ClusterSystem(chain, tilted, [[i] for i in 1:L])
        s = TW._sample(spins, Xoshiro(6), :discrete)
        x = zeros(ComplexF64, 4L)
        for (i, c) in enumerate(clusters.clusters)
            TW._matrix(x, c) .= I(2) ./ 2 .+ sum(s[a, i] .* TW.σ[a] for a in 1:3)
        end
        # Both samplers draw the same variables from the same random numbers.
        @test TW._sample(clusters, Xoshiro(6), :discrete) ≈ x

        final(sys, x) = (out = zeros(3, L); TW._trajectory!(
            (k, x) -> TW._spins!(out, x, sys), copy(x), [3.0], 0.01, sys,
            TW._cache(sys), ntuple(_ -> similar(x), 5)); out)
        @test final(spins, s) ≈ final(clusters, x) atol=1e-7
    end

    @testset "clusters of any sites" begin
        # Consecutive clusters of a relabelled model are the same clusters.
        model = build_model(
            6; hopping=long_range_hopping(6, (i, j) -> 0.5 / abs(i - j)),
            zz=long_range_hopping(6, (i, j) -> 0.3 / abs(i - j)),
            onsite_field=0.1 .* (1:6), basis=false)
        p = [4, 1, 6, 3, 2, 5]
        relabelled = build_model(
            6; hopping=long_range_hopping(6, (i, j) -> 0.5 / abs(p[i] - p[j])),
            zz=long_range_hopping(6, (i, j) -> 0.3 / abs(p[i] - p[j])),
            onsite_field=0.1 .* p, basis=false)
        up = [true, true, false, true, false, false]
        run(m, up; kwargs...) = ctwa(m, up, times; samples=50, rng=Xoshiro(8), dt=0.02,
                                     correlations=true, pair_entropy=true, kwargs...)
        a = run(model, up; clusters=[p[1:3], p[4:6]])
        b = run(relabelled, up[p]; cluster_size=3)
        @test a.spins[:, p, :] ≈ b.spins
        @test a.correlations[p, p, :] ≈ b.correlations
        @test a.pair_entropy[p, p, :] ≈ b.pair_entropy
        @test run(model, up; clusters=[1:2, 3:4, 5:6]).spins ≈ run(model, up).spins

        for clusters in ([[1, 2], [3, 4]], [1:3, 3:6], [1:6, Int[]], [0:5])
            @test_throws ArgumentError run(model, up; clusters)
        end
        long = XXZChain(9; basis=false)
        @test_throws ArgumentError ctwa(long, isodd.(1:9), times; clusters=[1:9])
    end

    @testset "pair entropy" begin
        # Exact Rényi-2 entropy of all pairs, from the state vector
        full = XXZChain(4; Jz=0.6, nup=2)
        up = isodd.(1:4)
        exact = zeros(4, 4, length(times))
        for (k, t) in enumerate(times)
            ψ = time_evolve(full, neel_state(full), t)
            for i in 1:4, j in 1:4
                exact[i, j, k] = entanglement_entropy(ψ, full; sites=unique([i, j]), α=2)
            end
        end
        r = ctwa(full, up, times; clusters=[[3, 1, 4, 2]], samples=4000, rng=Xoshiro(9),
                 pair_entropy=true)
        @test r.pair_entropy ≈ exact atol=0.1
        @test r.pair_entropy ≈ permutedims(r.pair_entropy, (2, 1, 3))
        @test dtwa(full, up, times; samples=1).pair_entropy === nothing

        # Single spins and product states have no entropy.
        start = dtwa(full, up, [0.0]; samples=4000, rng=Xoshiro(10), pair_entropy=true)
        @test all(<(0.05) ∘ abs, start.pair_entropy)
    end

    @testset "RG clusters" begin
        x = [1, 9, 10, 17, 30, 32]
        J(i, j) = 1 / abs(x[i] - x[j])^3
        for (Jxy, Jz) in ((0.5, 0.0), (0.5, 2.0), (0.0, -1.0))
            model = build_model(6; hopping=long_range_hopping(6, (i, j) -> Jxy * J(i, j)),
                                zz=long_range_hopping(6, (i, j) -> Jz * J(i, j)),
                                basis=false)
            @test rg_clusters(model) == [[2, 3], [5, 6], [1, 4]]
        end
        # A spin without a partner is left alone, and split bonds add up.
        model = build_model(5; hopping=[(1, 2, 1.0), (3, 2, 0.6), (2, 3, 0.6), (4, 5, 0.0)],
                            basis=false)
        @test rg_clusters(model) == [[2, 3], [1], [4], [5]]

        # Strongly coupled pairs of distant sites: only the right clusters are accurate.
        pairs = [(1, 4, 0.5), (2, 5, 0.4), (3, 6, 0.3), (1, 2, 0.01), (5, 6, 0.01)]
        full = build_model(6; hopping=pairs, nup=3)
        up = [true, true, true, false, false, false]
        ψ = ComplexF64.(full.states .== 0b000111)
        Sz = magnetization_per_site(time_evolve(full, ψ, 8.0), full)
        run(; kwargs...) = ctwa(full, up, [8.0]; samples=10_000, rng=Xoshiro(11), kwargs...)
        deviation(r) = norm(r.spins[3, :, 1] - Sz)
        @test deviation(run(; clusters=rg_clusters(full))) < 0.05
        @test deviation(run()) > 0.3
    end

    @testset "conservation laws and default step" begin
        up = isodd.(1:L)
        model = XXZChain(L; Jz=0.7, basis=false)
        r = dtwa(model, up, 0.0:5.0:20.0; samples=20, rng=Xoshiro(7))
        @test all(isapprox(sum(r.spins[3, :, k]), 0.5; atol=1e-10) for k in 1:5)

        fine = dtwa(model, up, 0.0:5.0:20.0; samples=20, rng=Xoshiro(7), dt=0.002)
        @test r.spins ≈ fine.spins atol=1e-3
        @test dtwa(model, up, 0.0:5.0:20.0; samples=20, rng=Xoshiro(7)).spins ≈ r.spins
        @test all(isnan, dtwa(model, up, [1.0]; samples=1).error)
    end

    @testset "arguments" begin
        fixed = XXZChain(4; nup=2, basis=false)
        @test_throws ArgumentError dtwa(fixed, [true, true, true, false], times)
        @test_throws ArgumentError dtwa(fixed, ones(3, 4), times)
        @test_throws DimensionMismatch dtwa(fixed, [true, false], times)
        @test_throws ArgumentError dtwa(chain, tilted, times; sampling=:other)
        @test_throws ArgumentError dtwa(chain, tilted, times; samples=0)
        @test_throws ArgumentError ctwa(chain, tilted, times; cluster_size=0)
    end
end

@testset "S(q, ω) at infinite temperature" begin
    ω = collect(-3.0:0.25:3.0)
    L = 3
    model = build_model(
        L; hopping=nn_hopping(L, 0.5), zz=nn_hopping(L, 0.7),
        onsite_field=[0.5 + 0.3 * sin(i) for i in 1:L],
    )
    q = [0.0, 1.0, π]
    spectrum(; kwargs...) = dynamical_structure_factor(
        model, q, ω; β=0, eta=0.5, rng=MersenneTwister(1), kwargs...)

    # Averaging over a complete basis makes typicality exact.
    basis = [ComplexF64.(1:2^L .== k) for k in 1:2^L]
    @testset "one cluster is exact: $component, $sampling" for
            component in (:zz, :pm, :mp), sampling in (:discrete, :gaussian)
        exact = SpinDynamics.Typicality.typicality_sqw(
            model, 0.0, q, ω; eta=0.5, component, starts=basis)
        S = spectrum(; method=:ctwa, cluster_size=L, samples=6000, dt=0.1,
                      component, sampling)
        @test S ≈ exact atol=0.06 * norm(exact)
    end

    # Sum rules: ⟨(Sᶻ)²⟩ = 1/4 and ⟨S⁺S⁻⟩ = 1/2 at every q
    ω_all = collect(-10.0:0.1:10.0)
    for (component, total) in ((:zz, 1/4), (:pm, 1/2)), method in (:dtwa, :ctwa)
        S = dynamical_structure_factor(
            model, q, ω_all; β=0, method, component, samples=6000, dt=0.1, rng=MersenneTwister(2))
        @test vec(sum(S; dims=2)) .* 0.1 ≈ fill(total, 3) rtol=0.08
    end

    # Clusters of one site are single spins.
    single = spectrum(; method=:ctwa, cluster_size=1, samples=100)
    @test single ≈ spectrum(; method=:dtwa, samples=100)

    # One cluster in any order is the whole system.
    @test spectrum(; method=:ctwa, clusters=[[2, 3, 1]], samples=6000, dt=0.1) ≈
          spectrum(; method=:ctwa, cluster_size=L, samples=6000, dt=0.1) rtol=0.1

    @test_throws ArgumentError spectrum(; method=:dtwa, cluster_size=2)
    @test_throws ArgumentError spectrum(; method=:dtwa, clusters=[1:3])
    @test_throws ArgumentError spectrum(; method=:mps)
    @test_throws ArgumentError dynamical_structure_factor(model, q, ω; β=1, method=:dtwa)
    @test_throws ArgumentError dynamical_structure_factor(
        XXZChain(4; nup=2), q, ω; β=0, method=:dtwa)
end
