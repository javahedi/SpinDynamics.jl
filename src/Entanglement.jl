module Entanglement

    # Bipartite entanglement of a pure state. Written as a matrix ψ[a, b], with a a
    # configuration of the subsystem and b one of the rest, the state has Schmidt values
    # equal to the singular values of that matrix.

    using LinearAlgebra
    using ..Basis: build_sector_basis
    using ..SpinModel

    export entanglement_entropy


    # Collect the bits of `state` at the given positions into the lowest bits.
    @inline function _extract_bits(state::UInt64, positions::Vector{Int})
        out = UInt64(0)
        for (k, i) in enumerate(positions)
            out |= ((state >> i) & UInt64(1)) << (k - 1)
        end
        return out
    end

    # Squared Schmidt values between `sites` and the rest, not normalized
    function schmidt_weights(ψ::AbstractVector{T}, model::SpinModel.Model,
                             sites) where T<:Number
        A = sort!([site - 1 for site in sites])
        B = setdiff(0:(model.L - 1), A)
        F = float(T)

        if model.mode === :full
            M = zeros(F, 1 << length(A), 1 << length(B))
            for (idx, state) in enumerate(model.states)
                M[_extract_bits(state, A) + 1, _extract_bits(state, B) + 1] = ψ[idx]
            end
            return abs2.(svdvals!(M))
        end

        # With fixed nup, the matrix has one block for each number k of up spins in A.
        ks = max(0, model.nup - length(B)):min(length(A), model.nup)
        rows = [_sector_index(length(A), k) for k in ks]
        cols = [_sector_index(length(B), model.nup - k) for k in ks]
        blocks = [zeros(F, length(r), length(c)) for (r, c) in zip(rows, cols)]
        for (idx, state) in enumerate(model.states)
            a, b = _extract_bits(state, A), _extract_bits(state, B)
            n = count_ones(a) - first(ks) + 1
            blocks[n][rows[n][a], cols[n][b]] = ψ[idx]
        end
        return reduce(vcat, [abs2.(svdvals!(M)) for M in blocks])
    end

    _sector_index(L::Int, nup::Int) =
        L == 0 ? Dict(UInt64(0) => 1) : last(build_sector_basis(L, nup))

    # Rényi entropy of index α from weights that need not be normalized
    function entropy_from_weights(weights, α::Real)
        total = sum(weights)
        total > 0 || throw(ArgumentError("the state is zero"))
        p = filter(>(0), weights ./ total)
        S = if α == 1
            -sum(x -> x * log(x), p)
        elseif isinf(α)
            -log(maximum(p))
        else
            log(sum(x -> x^α, p)) / (1 - α)
        end
        return max(S, 0.0)      # rounding can make the entropy of a product state negative
    end

    function check_arguments(model::SpinModel.Model, sites, α::Real)
        α > 0 || throw(ArgumentError("the Rényi index α must be positive"))
        all(site -> 1 <= site <= model.L, sites) && allunique(sites) ||
            throw(ArgumentError("sites must be distinct and between 1 and L=$(model.L)"))
        return nothing
    end


    """
        entanglement_entropy(ψ, model; sites=1:(model.L ÷ 2), α=1)

    Return the entanglement entropy between `sites` and the rest of the system, in units
    where a singlet across the cut contributes `log(2)`.

    `sites` can be any set of sites, not only a contiguous block. The default `α = 1` gives
    the von Neumann entropy `-Tr ρ log ρ`, with `ρ` the reduced density matrix of `sites`.
    Any other `α > 0` gives the Rényi entropy `log(Tr ρ^α) / (1 - α)`, and `α = Inf` minus
    the logarithm of the largest eigenvalue of `ρ`.

    With `using ITensorMPS`, `ψ` can also be an `MPS`. `sites` must then be a block at
    either end of the chain.

    ```julia
    S = entanglement_entropy(ψ, model)
    profile = [entanglement_entropy(ψ, model; sites=1:l) for l in 1:(model.L - 1)]
    ```
    """
    function entanglement_entropy(
        ψ::AbstractVector{<:Number}, model::SpinModel.Model;
        sites=1:(model.L ÷ 2), α::Real=1,
    )
        SpinModel.require_basis(model)
        length(ψ) == length(model.states) || throw(DimensionMismatch(
            "state vector has length $(length(ψ)), expected $(length(model.states))"
        ))
        check_arguments(model, sites, α)
        return entropy_from_weights(schmidt_weights(ψ, model, sites), α)
    end

end # module
