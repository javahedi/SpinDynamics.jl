using Test
using LinearAlgebra
using Random
using SpinDynamics

@testset "Entanglement entropy" begin
    # Reduced density matrix from a direct sum over all pairs of basis states
    function brute_force(ψ, model, sites)
        mask = sum(UInt64(1) << (i - 1) for i in sites)
        n = 1 << model.L
        ρ = zeros(ComplexF64, n, n)
        for (i, s) in enumerate(model.states), (j, t) in enumerate(model.states)
            s & ~mask == t & ~mask || continue
            ρ[(s & mask) + 1, (t & mask) + 1] += ψ[i] * conj(ψ[j])
        end
        return filter(>(1e-14), eigvals(Hermitian(ρ)))
    end

    L = 7
    @testset "random state, nup = $nup" for nup in (nothing, 3, 6)
        model = XXZChain(L; nup)
        ψ = normalize!(randn(Xoshiro(1), ComplexF64, length(model.states)))
        for sites in (1:3, 4:7, [2, 5], [6, 1, 3, 4], 1:6)
            p = brute_force(ψ, model, sites)
            @test entanglement_entropy(ψ, model; sites) ≈ -sum(p .* log.(p)) atol=1e-10
            @test entanglement_entropy(ψ, model; sites, α=2) ≈ -log(sum(abs2, p)) atol=1e-10
            @test entanglement_entropy(ψ, model; sites, α=1/2) ≈
                  2log(sum(sqrt, p)) atol=1e-5
            @test entanglement_entropy(ψ, model; sites, α=Inf) ≈ -log(maximum(p)) atol=1e-10
        end
        @test entanglement_entropy(ψ, model) ≈ entanglement_entropy(ψ, model; sites=4:7)
        @test entanglement_entropy(3ψ, model) ≈ entanglement_entropy(ψ, model)
    end

    @testset "known states" begin
        # Two singlets, on sites 1-2 and 3-4
        model = build_model(4; nup=2, hopping=[(1, 2, 0.5), (3, 4, 0.5)],
                            zz=[(1, 2, 1.0), (3, 4, 1.0)])
        _, ψ = groundstate(model)
        @test entanglement_entropy(ψ, model; sites=1:2) ≈ 0 atol=1e-10
        @test entanglement_entropy(ψ, model; sites=1:1) ≈ log(2)
        @test entanglement_entropy(ψ, model; sites=[1, 3]) ≈ 2log(2)
        @test entanglement_entropy(ψ, model; sites=[1, 3], α=3) ≈ 2log(2)

        model = XXZChain(8; nup=4)
        @test entanglement_entropy(neel_state(model), model) == 0
        @test entanglement_entropy(neel_state(model), model; sites=1:8) == 0
        @test entanglement_entropy(neel_state(model), model; sites=Int[]) == 0
    end

    model = XXZChain(4; nup=2)
    ψ = neel_state(model)
    @test_throws ArgumentError entanglement_entropy(ψ, model; sites=[1, 1])
    @test_throws ArgumentError entanglement_entropy(ψ, model; sites=0:2)
    @test_throws ArgumentError entanglement_entropy(ψ, model; α=0)
    @test_throws ArgumentError entanglement_entropy(zero(ψ), model)
    @test_throws DimensionMismatch entanglement_entropy(ψ, XXZChain(4))
end
