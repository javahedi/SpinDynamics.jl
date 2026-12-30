using Test
using LinearAlgebra
using SpinDynamics

@testset "Matrix-product-state methods need ITensorMPS" begin
    if Base.get_extension(SpinDynamics, :SpinDynamicsITensorMPSExt) === nothing
        @test_throws ArgumentError groundstate(XXZChain(4; nup=2); method=:dmrg)
    end
end

using ITensorMPS

@testset "Models without a many-body basis" begin
    model = XXZChain(100; nup=50, basis=false)

    @test isempty(model.states)
    @test model.nup == 50
    @test length(model.hopping_list) == 99
    @test_throws ArgumentError groundstate(model)
    @test_throws ArgumentError neel_state(model)
    @test_throws ArgumentError time_evolve(model, ComplexF64[], 1.0)
    @test_throws ArgumentError XXZChain(100; nup=101, basis=false)
end

@testset "DMRG against Lanczos" begin
    L = 10
    fields = [0.1 * sin(i) for i in 1:L]
    chain(; kwargs...) = build_model(
        L; hopping=nn_hopping(L, 0.5), zz=nn_hopping(L, 0.7), onsite_field=fields,
        kwargs...,
    )

    @testset "nup = $nup" for nup in (5, 3, nothing)
        exact = chain(; nup)
        E_exact, ψ_exact = groundstate(exact; lanc_m=200)
        # The MPS model does not need the basis.
        model = chain(; nup, basis=false)
        E, ψ = groundstate(model; method=:dmrg)

        @test ψ isa MPS
        @test E ≈ E_exact atol=1e-7
        @test magnetization_per_site(ψ, model) ≈
              magnetization_per_site(ψ_exact, exact) atol=1e-4

        Sq = structure_factor(model, ψ)
        Sq_exact = structure_factor(exact, ψ_exact)
        @test all(isapprox(Sq[q], Sq_exact[q]; atol=1e-4) for q in keys(Sq_exact))
    end

    model = chain(; nup=5)
    @test_logs (:warn, r"maximum bond dimension") groundstate(
        model; method=:dmrg, nsweeps=2, maxdim=4)
    @test_throws DimensionMismatch groundstate(
        model; method=:dmrg, init=neel_state(MPS, XXZChain(4)))
end

@testset "Structure factor of a ladder" begin
    ladder(; kwargs...) = XXZModel(Ladder(5); Jxy=(1, 2), Jz=(1, 2), nup=4, kwargs...)
    model = ladder(basis=false)
    _, ψ = groundstate(model; method=:dmrg)
    exact = ladder()
    _, ψ_exact = groundstate(exact)
    q = momenta(Ladder(5))
    @test structure_factor(model, ψ, q) ≈ structure_factor(exact, ψ_exact, q) atol=1e-4
    @test_throws ArgumentError structure_factor(model, ψ)
end

@testset "TDVP against Krylov" begin
    L = 8
    power_law(J) = long_range_hopping(L, (i, j) -> J / abs(i - j)^3)
    models = (
        "open" => XXZChain(L; Jz=0.7, hz=0.3, nup=4),
        "periodic" => XXZChain(L; nup=4, boundary=:periodic),
        "long-range" => build_model(L; nup=4, hopping=power_law(0.5), zz=power_law(1.0)),
    )

    @testset "$name" for (name, model) in models
        exact = time_evolve(model, neel_state(model), 1.0)
        ψ = time_evolve(model, neel_state(MPS, model), 1.0)
        @test magnetization_per_site(ψ, model) ≈
              magnetization_per_site(exact, model) atol=1e-3
    end

    model = last(first(models))
    @test_throws ArgumentError time_evolve(model, neel_state(model), 1.0; method=:tdvp)
    @test_throws ArgumentError time_evolve(
        model, neel_state(MPS, model), 1.0; method=:krylov)
end

@testset "MPS initial states" begin
    model = XXZChain(6; nup=3)
    @test magnetization_per_site(neel_state(MPS, model), model) ≈
          magnetization_per_site(neel_state(model), model)
    @test magnetization_per_site(domain_wall_state(MPS, model), model) ≈
          magnetization_per_site(domain_wall_state(model), model)
    @test magnetization_per_site(
        polarized_state_with_flips(MPS, model, [1, 2, 5]), model) ≈
          magnetization_per_site(polarized_state_with_flips(model, [1, 2, 5]), model)
    @test_throws ArgumentError polarized_state(MPS, model)
    @test magnetization_per_site(polarized_state(MPS, XXZChain(6); up=false),
                                 XXZChain(6)) ≈ fill(-0.5, 6)
end

@testset "Entanglement entropy of an MPS" begin
    @testset "nup = $nup" for nup in (4, nothing)
        model = XXZChain(8; Jz=0.7, nup)
        exact = time_evolve(model, neel_state(model), 1.0)
        ψ = time_evolve(model, neel_state(MPS, model), 1.0)
        for sites in (1:4, 1:1, 1:7, 6:8), α in (1, 2)
            @test entanglement_entropy(ψ, model; sites, α) ≈
                  entanglement_entropy(exact, model; sites, α) atol=1e-3
        end
        @test entanglement_entropy(ψ, model) ≈ entanglement_entropy(ψ, model; sites=5:8)
        @test entanglement_entropy(ψ, model; sites=1:8) == 0
        @test_throws ArgumentError entanglement_entropy(ψ, model; sites=2:3)
    end
end

@testset "Dynamical structure factor of an MPS" begin
    ω = collect(-2.0:0.25:5.0)

    # With every site as a source, this is the same quantity as from Lanczos.
    @testset "$name, $component" for (name, model, q, component) in (
        ("chain", XXZChain(6; Jz=0.7, nup=3), [0.0, 1.0, π], :zz),
        ("magnetized", XXZChain(6; hz=-0.8, nup=4), [0.0, 1.0, π], :pm),
        ("magnetized", XXZChain(6; hz=-0.8, nup=4), [0.0, 1.0, π], :mp),
        ("no fixed nup", XXZChain(5; hz=0.3), [1.0, π], :pm),
        ("ladder", XXZModel(Ladder(3); Jxy=(1, 2), Jz=(1, 2), nup=3), [(0, π), (π, π)], :zz),
    )
        _, ψ_exact = groundstate(model)
        _, ψ = groundstate(model; method=:dmrg)
        exact = dynamical_structure_factor(
            model, ψ_exact, q, ω; component, eta=0.6, broaden=:gauss)
        S = dynamical_structure_factor(
            model, ψ, q, ω; component, eta=0.6, tmax=8, sources=:all)
        @test S ≈ exact atol=1e-3
    end

    model = XXZChain(8; nup=4, basis=false)
    _, ψ = groundstate(model; method=:dmrg)
    C = spin_correlations(model, ψ; tmax=1, dt=0.1)
    @test C.sources == [4, 5]
    @test C.times ≈ 0:0.1:1
    # At t = 0, these are the static correlations.
    @test C.values[:, :, 1] ≈ correlation_matrix(ψ, "Sz", "Sz")[:, 4:5] atol=1e-8
    # The two sources are mirror images.
    @test C.values[:, 1, :] ≈ reverse(C.values[:, 2, :]; dims=1) atol=1e-4

    @test dynamical_structure_factor(model, C, [π], ω; eta=4) ≈
          dynamical_structure_factor(model, ψ, [π], ω; eta=4, dt=0.1)
    @test_logs (:warn, r"ringing") dynamical_structure_factor(model, C, [π], ω; eta=1)
    @test_logs (:warn, r"bond dimension") match_mode=:any spin_correlations(
        model, ψ; tmax=0.2, maxdim=4)
    @test redirect_stdout(devnull) do
        spin_correlations(model, ψ; tmax=0.2, dt=0.1, outputlevel=1).values ≈ C.values[:, :, 1:3]
    end
    @test_throws ArgumentError dynamical_structure_factor(model, C, [π], [40.0])
    @test_throws ArgumentError dynamical_structure_factor(model, ψ, [π], ω; method=:lanczos)
    @test_throws ArgumentError dynamical_structure_factor(model, ψ, [(π, π)], ω)
    @test_throws ArgumentError spin_correlations(model, ψ; tmax=1, component=:xx)
    @test_throws ArgumentError spin_correlations(model, ψ; tmax=1, sources=9)
    @test_throws ArgumentError spin_correlations(model, ψ; tmax=1, sources=:edge)
end
