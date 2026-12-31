module Basis

    export build_full_basis, build_sector_basis


    @inline function _validate_basis_args(L::Int, nup::Union{Nothing,Int}=nothing)
        L >= 1 || throw(ArgumentError("L must be at least 1"))
        L <= 63 || throw(ArgumentError("L must be at most 63 when using UInt64 basis states"))

        if nup !== nothing
            0 <= nup <= L || throw(
                ArgumentError("nup must satisfy 0 ≤ nup ≤ L")
            )
        end

        return nothing
    end


    """
        BasisIndex <: AbstractDict{UInt64,Int}

    Map from a basis state to its position in the basis, for the full basis and for a
    fixed number of up spins.

    A dictionary would need more memory than the state vectors. In the order produced by
    [`build_sector_basis`](@ref), the position is a sum of two terms, one for each half of
    the bits (Lin's method), so two tables with about `2^(L/2)` entries are enough.
    """
    struct BasisIndex <: AbstractDict{UInt64,Int}
        states::Vector{UInt64}
        nup::Int                # -1 for the full basis
        bits::Int               # number of low bits looked up in `low`
        low::Vector{Int}
        high::Vector{Int}
    end

    BasisIndex() = BasisIndex(UInt64[], -1, 0, Int[], Int[])
    BasisIndex(states::Vector{UInt64}) = BasisIndex(states, -1, 0, Int[], Int[])

    # Position of a state that is known to be in the basis.
    @inline function _position(index::BasisIndex, state::UInt64)
        index.nup < 0 && return Int(state) + 1
        @inbounds return index.low[(state & ((UInt64(1) << index.bits) - 1)) + 1] +
                         index.high[(state >> index.bits) + 1]
    end

    @inline function Base.haskey(index::BasisIndex, state::UInt64)
        index.nup < 0 && return state < length(index.states)
        return count_ones(state) == index.nup &&
               (state >> index.bits) < length(index.high)
    end
    Base.haskey(index::BasisIndex, state) =
        state isa Integer && 0 <= state <= typemax(UInt64) && haskey(index, UInt64(state))

    @inline Base.get(index::BasisIndex, state::UInt64, default) =
        haskey(index, state) ? _position(index, state) : default
    Base.get(index::BasisIndex, state, default) =
        haskey(index, state) ? _position(index, UInt64(state)) : default
    @inline Base.getindex(index::BasisIndex, state::UInt64) =
        haskey(index, state) ? _position(index, state) : throw(KeyError(state))

    Base.length(index::BasisIndex) = length(index.states)
    Base.iterate(index::BasisIndex, i::Int=1) =
        i > length(index.states) ? nothing : (index.states[i] => i, i + 1)


    # Full basis: all 2^L states
    function build_full_basis(L::Int)
        _validate_basis_args(L)
        states = collect(UInt64(0):((UInt64(1) << L) - 1))
        return states, BasisIndex(states)
    end

    # The next larger number with the same number of bits set. `v` must not be zero.
    @inline function next_combination(v::UInt64)
        t = v | (v - 1)
        return (t + 1) | (((~t & -~t) - 1) >> (trailing_zeros(v) + 1))
    end

    # Sector basis: all states with exactly nup up-spins, in lexicographic order of the
    # positions of the up spins
    function build_sector_basis(L::Int, nup::Int)
        _validate_basis_args(L, nup)
        N = binomial(L, nup)
        states = Vector{UInt64}(undef, N)

        # Read from site 1 to site L, this is the order of decreasing binary numbers.
        v = (UInt64(1) << nup) - 1
        @inbounds for i in N:-1:1
            states[i] = bitreverse(v) >> (64 - L)
            i > 1 && (v = next_combination(v))
        end

        # States with equal low bits are contiguous. The low bits give the start of such a
        # block and the high bits the position inside, which is the same in every block.
        bits = L ÷ 2
        low = zeros(Int, 1 << bits)
        high = zeros(Int, 1 << (L - bits))
        previous = typemax(UInt64)
        @inbounds for i in 1:N
            a = states[i] & ((UInt64(1) << bits) - 1)
            a == previous || (low[a + 1] = i - 1; previous = a)
            high[(states[i] >> bits) + 1] = i - low[a + 1]
        end
        return states, BasisIndex(states, nup, bits, low, high)
    end

    # bit access
    @inline function bit_at(state::UInt64, i::Int)
        return (state >> i) & 0x1
    end


end # module
