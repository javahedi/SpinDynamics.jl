module Loschmidt

    using LinearAlgebra: dot
    using ..SpinModel
    using ..PublicAPI: time_evolve

    export loschmidt_echo, rate_function


    """
        loschmidt_echo(model, ψ0, times; targets=(ψ0,), kwargs...)

    Evolve `ψ0` with `model` and return the probability to find the system back in its
    initial state,

        P(t) = |⟨ψ0| exp(-iHt) |ψ0⟩|²

    at each of the `times`, which must be sorted and not negative. `ψ0` is usually the ground
    state of another model, so that this is a quantum quench.

    With `targets`, `P(t)` is the sum of `|⟨φ|ψ(t)⟩|²` over the states `φ` in `targets`. If the
    initial model has degenerate ground states, such as all spins up and all spins down, list
    all of them. They should be normalized and orthogonal to each other.

    `P(t)` decreases exponentially with the number of sites. Use [`rate_function`](@ref) to
    compare systems of different size and to see dynamical quantum phase transitions.

    The remaining keywords are those of [`time_evolve`](@ref). `model` can also be a
    [`DrivenModel`](@ref), which starts at `t = 0`, or a `SymmetricModel`. In the latter
    case, `ψ0` must be a state of the same sector. It can come from another model with the same
    `L`, `nup` and symmetries.

    With `using ITensorMPS`, `ψ0` and the `targets` can also be `MPS` with real tensors, and
    `model` a `Model`. The states then only have to be evolved up to half of the last time.
    With a Dzyaloshinskii–Moriya interaction the tensors can be complex, and the evolution
    takes about twice as long.

    # Example
    ```julia
    before = XXZChain(12; Jxy=0.0, Jz=-1.0, hx=1.0, boundary=:periodic)
    after = XXZChain(12; Jxy=0.0, Jz=-1.0, hx=0.25, boundary=:periodic)
    E0, ψ0 = groundstate(before)
    P = loschmidt_echo(after, ψ0, 0:0.1:20)
    λ = rate_function(P, 12)
    ```
    """
    function loschmidt_echo(
        model::Union{SpinModel.AbstractModel,SpinModel.DrivenModel},
        ψ0::AbstractVector{<:Number},
        times::AbstractVector{<:Real};
        targets=(ψ0,),
        kwargs...
    )
        check_times(times)
        for φ in targets
            length(φ) == length(ψ0) || throw(DimensionMismatch(
                "a target state has length $(length(φ)), expected $(length(ψ0))"
            ))
        end

        ψ, t = complex(float(ψ0)), 0.0
        return map(times) do tnext
            if tnext > t
                ψ = _advance(model, ψ, t, Float64(tnext); kwargs...)
                t = Float64(tnext)
            end
            sum(φ -> abs2(dot(φ, ψ)), targets)
        end
    end

    _advance(model::SpinModel.AbstractModel, ψ, t1, t2; kwargs...) =
        time_evolve(model, ψ, t2 - t1; kwargs...)
    _advance(H::SpinModel.DrivenModel, ψ, t1, t2; kwargs...) =
        time_evolve(H, ψ, (t1, t2); kwargs...)

    function check_times(times)
        issorted(times) && all(>=(0), times) ||
            throw(ArgumentError("times must be sorted and not negative"))
        return nothing
    end


    """
        rate_function(P, L)

    Return the rate function `λ = -log(P) / L` of the probabilities `P` from
    [`loschmidt_echo`](@ref), for a system of `L` sites.

    `λ(t)` has a well-defined limit for large `L`. In that limit it can have kinks at certain
    times. These are dynamical quantum phase transitions. A short chain shows them only roughly:
    depending on `L`, `λ` is rounded there or has a peak that is too high.
    """
    function rate_function(P::AbstractVector{<:Real}, L::Integer)
        L >= 1 || throw(ArgumentError("L must be at least 1"))
        return -log.(P) ./ L
    end

end # module
