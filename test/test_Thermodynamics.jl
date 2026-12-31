using Test
using LinearAlgebra
using Random
using ITensorMPS
using SpinDynamics

@testset "Thermodynamics" begin
    quantities = (:energy, :free_energy, :entropy, :specific_heat, :susceptibility)
    βs = [0.0, 0.3, 1.0, 4.0, 20.0]

    # All quantities from the full matrix, without using magnetization sectors
    function reference(L; kwargs...)
        model = build_model(L; kwargs...)
        N = 2^L
        H = reduce(hcat, [apply_H!(zeros(ComplexF64, N), ComplexF64.(1:N .== j), model)
                          for j in 1:N])
        F = eigen(Hermitian(H))
        M = [count_ones(s) - L / 2 for s in 0:(N - 1)]
        M1 = [sum(M .* abs2.(F.vectors[:, n])) for n in 1:N]
        M2 = [sum(M .^ 2 .* abs2.(F.vectors[:, n])) for n in 1:N]
        rows = map(βs) do β
            w = exp.(-β .* (F.values .- F.values[1]))
            p = w ./ sum(w)
            E = dot(p, F.values)
            logZ = log(sum(w)) - β * F.values[1]
            [E, β == 0 ? -Inf : -logZ / β, logZ + β * E,
             β^2 * (dot(p, F.values .^ 2) - E^2), β * (dot(p, M2) - dot(p, M1)^2)] ./ L
        end
        return NamedTuple{quantities}(Tuple(getindex.(rows, i) for i in 1:5))
    end

    # True if all quantities agree. Free energies are -Inf at β = 0.
    agree(a, b; atol, keys=quantities) =
        all(k -> isapprox(a[k][2:end], b[k][2:end]; atol) &&
                 (k === :free_energy || isapprox(a[k][1], b[k][1]; atol)), keys)

    L = 7
    ring(J) = [nn_hopping(L, J); (L, 1, J)]
    symmetric = (; hopping=ring(0.5), zz=ring(0.8), dm=[(i, i + 1, 0.3) for i in 1:(L - 1)])
    field = (; hopping=ring(0.5), zz=ring(0.8), onsite_field=[0.4 * sin(i) + 0.2 for i in 1:L])
    transverse = (; zz=ring(0.8), transverse_field=fill(0.6, L))

    @testset "exact" begin
        for kwargs in (symmetric, field)
            result = thermodynamics(build_model(L; basis=false, kwargs...), βs; method=:exact)
            @test agree(result, reference(L; kwargs...); atol=1e-9)
            @test all(iszero, result.error.energy)
            @test result.free_energy[1] == -Inf
        end
        result = thermodynamics(build_model(L; transverse...), βs; method=:exact)
        @test agree(result, reference(L; transverse...); atol=1e-9, keys=quantities[1:4])
        @test all(isnan, result.susceptibility)
    end

    @testset "random states: $method" for method in (:ftlm, :kpm)
        model = build_model(10; basis=false, hopping=nn_hopping(10, 0.5),
                            zz=nn_hopping(10, 0.7), onsite_field=fill(0.1, 10))
        exact = thermodynamics(model, βs; method=:exact)
        result = thermodynamics(model, βs; method, samples=40, dense_max=0, rng=Xoshiro(1))
        for key in quantities, i in 2:length(βs)
            @test abs(result[key][i] - exact[key][i]) < 5 * result.error[key][i] + 1e-8
        end
        @test 0 < maximum(result.error.specific_heat) < 0.02
        # The ground states are treated without noise.
        @test result.energy[end] ≈ exact.energy[end] atol=1e-4

        @test all(isnan, thermodynamics(model, [1.0]; method, samples=1,
                                        dense_max=0).error.energy)
        # Small sectors are diagonalized, and then there is no error.
        @test agree(thermodynamics(model, βs; method, dense_max=1000), exact; atol=1e-10)
    end

    @testset "Lanczos and KPM agree" begin
        # With the same random states, both evaluate the same trace.
        model = XXZChain(12; nup=6, boundary=:periodic)
        run(method; kwargs...) = thermodynamics(
            model, βs; method, samples=2, rng=Xoshiro(2), kwargs...)
        ftlm = run(:ftlm)
        @test agree(run(:kpm), ftlm; atol=1e-8, keys=quantities[1:4])
        @test all(isnan, ftlm.susceptibility)
        # A kernel broadens the levels.
        @test !agree(run(:kpm; kernel=:jackson, kpm_m=100), ftlm; atol=1e-3,
                     keys=(:specific_heat,))
        @test_logs (:warn, r"kpm_m") run(:kpm; kpm_m=20)
    end

    @testset "low-temperature Lanczos method" begin
        model = XXZChain(8; Jz=0.6, hz=0.2)
        energy(ψ, model) = real(dot(ψ, apply_H!(similar(ψ), ψ, model)))
        # Unsorted, and with a negative temperature
        list = [3.0, 0.0, 0.5, 50.0, -1.0]
        for f in (energy, magnetization_per_site)
            result = thermal_average(f, model, list; samples=3, rng=Xoshiro(3))
            for (i, β) in enumerate(list)
                single = thermal_average(f, model, β; samples=3, rng=Xoshiro(3))
                @test result.value[i] ≈ single.value atol=1e-8
                @test result.error[i] ≈ single.error atol=1e-7
            end
        end
        # More steps than states
        small = XXZChain(4; nup=2)
        @test thermal_average(energy, small, [100.0]).value[1] ≈ groundstate(small)[1]
        @test_throws ArgumentError thermal_average(energy, model, [1.0]; lanc_m=0)
    end

    @testset "purification" begin
        list = [2.0, 0.0, 0.5]              # in any order
        # Bonds beyond nearest neighbours, a field and complex numbers
        chain = build_model(
            6; hopping=[nn_hopping(6, 0.5); (1, 3, 0.2); (4, 6, 0.3)], zz=nn_hopping(6, 0.7),
            onsite_field=fill(0.3, 6), dm=nn_hopping(6, 0.2),
        )
        exact = thermodynamics(chain, list; method=:exact)
        result = thermodynamics(chain, list; method=:purification, cutoff=1e-13)
        for key in quantities
            @test result[key][[1, 3]] ≈ exact[key][[1, 3]] atol=1e-4
        end
        @test result.entropy[2] ≈ log(2)

        ising = XXZChain(6; Jxy=0.0, hx=0.4)
        exact = thermodynamics(ising, list; method=:exact)
        result = thermodynamics(ising, list; method=:purification)
        @test result.specific_heat ≈ exact.specific_heat atol=1e-4
        @test all(isnan, result.susceptibility)

        # Observables of the purified state
        ψ = thermal_state(MPS, chain, 1.5; cutoff=1e-13)
        basis = [ComplexF64.(1:64 .== j) for j in 1:64]
        average(f) = SpinDynamics.Typicality._average(
            φ -> f(φ, chain), chain, 1.5, basis; kry_m=30, tol=1e-10).value
        @test magnetization_per_site(ψ, chain) ≈ average(magnetization_per_site) atol=1e-5
        SzSz = average((φ, m) -> real(dot(φ, create_spin_operator(2, :z)(
            create_spin_operator(3, :z)(φ, m), m))))
        @test real(correlation_matrix(ψ, "Sz", "Sz")[2, 3]) ≈ SzSz atol=1e-5

        @test_throws ArgumentError thermal_state(MPS, XXZChain(6; nup=3), 1.0)
        @test_throws ArgumentError thermal_state(MPS, chain, -1.0)
    end

    @testset "modified spin waves" begin
        T = [0.05, 0.5, 5.0, 1000.0]
        ring = XXZChain(200; boundary=:periodic, basis=false)
        result = thermodynamics(ring, 1 ./ T; method=:msw)

        # The same theory for an infinite chain: ε = J√(λ² - cos²k), with λ from
        # 2 = ⟨λ/√(λ² - cos²k) coth(ε/2T)⟩.
        c = cos.(π .* ((1:20000) .- 0.5) ./ 20000)
        mean(x) = sum(x) / length(x)
        for (i, t) in enumerate(T)
            low, high = 1.0 + 1e-14, 1e5
            for _ in 1:200
                λ = sqrt(low * high)
                ε = sqrt.(λ^2 .- c .^ 2)
                mean(λ ./ ε .* coth.(ε ./ 2t)) > 2 ? (low = λ) : (high = λ)
            end
            n = 1 ./ expm1.(sqrt.(low^2 .- c .^ 2) ./ t)
            @test result.entropy[i] ≈ mean((n .+ 1) .* log1p.(n) .- n .* log.(n)) rtol=1e-3
            @test result.susceptibility[i] ≈ mean(n .* (n .+ 1)) / 3t rtol=2e-3
        end
        # Curie law
        @test result.susceptibility[end] ≈ 1 / (4 * T[end]) rtol=1e-2
        # C = T dS/dT
        S(t) = thermodynamics(ring, [1 / t]; method=:msw).entropy[1]
        @test result.specific_heat[2] ≈ 0.5 * (S(0.505) - S(0.495)) / 0.01 rtol=1e-3
        @test all(isnan, result.energy)

        square = XXZModel(SquareLattice(6, 6; boundary=:periodic); basis=false)
        @test 0 < thermodynamics(square, [2.0]; method=:msw).specific_heat[1] < 1

        msw(model) = thermodynamics(model, [1.0]; method=:msw)
        @test_throws ArgumentError msw(XXZChain(8; basis=false))                # open ends
        @test_throws ArgumentError msw(XXZChain(7; boundary=:periodic))         # odd ring
        @test_throws ArgumentError msw(XXZChain(8; Jz=-1.0, boundary=:periodic))
        @test_throws ArgumentError msw(XXZChain(8; hz=0.1, boundary=:periodic))
        @test_throws ArgumentError thermodynamics(ring, [0.0]; method=:msw)
    end

    model = XXZChain(4)
    @test_throws ArgumentError thermodynamics(model, [1.0]; method=:unknown)
    @test_throws ArgumentError thermodynamics(model, [-1.0])
    @test_throws ArgumentError thermodynamics(model, [Inf])
    @test_throws ArgumentError thermodynamics(model, [1.0]; samples=0)
    @test_throws ArgumentError thermodynamics(model, [1.0]; method=:kpm, kernel=:other)
    @test_throws ArgumentError thermodynamics(XXZChain(4; nup=2, basis=false), [1.0])
end
