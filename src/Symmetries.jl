module Symmetries

    # Symmetry sectors. A sector is spanned by one vector per orbit of the group G,
    #
    #     |ã⟩ = 1/√N_a Σ_g χ(g)* g|a⟩,
    #
    # where the representative `a` is the smallest binary number in its orbit and χ(g) is the
    # eigenvalue of g. Every state of the sector has ⟨gs|ψ⟩ = χ(g)* ⟨s|ψ⟩. With coefficients
    # c_a in the basis |ã⟩, this gives
    #
    #     ⟨a|ψ⟩ = c_a √(|stab(a)| / |G|),      ⟨s|ψ⟩ = χ(g) ⟨a|ψ⟩  if gs = a.
    #
    # The matrix elements of H and all observables follow from these two equations.

    using LinearAlgebra
    using Base.Threads
    using ..Basis: next_combination
    using ..SpinModel
    using ..SpinModel: AbstractModel
    using ..Lattices
    import ..SpinModel: dimension, scalartype, require_basis, fill_state!
    import ..Hamiltonian: apply_H!

    export SymmetricModel, translations, expand_state


    # Run f(range) for consecutive ranges of 1:n. Threads fetch a new range when they are
    # done, because the work per element differs.
    function _foreach_range(f, n::Int, len::Int)
        next = Atomic{Int}(1)
        @sync for _ in 1:nthreads()
            @spawn while true
                first = atomic_add!(next, len)
                first > n && break
                f(first:min(first + len - 1, n))
            end
        end
        return nothing
    end


    # ------------------------------------------------------------
    # Groups
    # ------------------------------------------------------------

    # `representative(G, s)` returns the smallest element gs of the orbit and χ(g).
    # `stabilizer(G, s)` returns the number of elements with gs = s, or 0 if s is not a
    # representative or if its orbit has no state in the sector.
    abstract type SymmetryGroup{S} end
    Base.eltype(::SymmetryGroup{S}) where S = S

    # Translations of a periodic chain, optionally with reflection and spin flip. The
    # elements are shifts, applied after the other two. Characters are 0 if a symmetry is
    # not used.
    struct ChainGroup{S} <: SymmetryGroup{S}
        L::Int
        mask::UInt64
        shift::Vector{S}
        reflection::S
        flip::S
        trivial::Bool
    end

    function ChainGroup(L::Int, shift, reflection, flip)
        χ = _real_if_possible([shift; reflection; flip])
        trivial = all(x -> x == 0 || x == 1, χ)
        return ChainGroup(L, _mask(L), χ[1:L], χ[L+1], χ[L+2], trivial)
    end

    _mask(L) = (UInt64(1) << L) - 1
    _real_if_possible(χ) =
        all(x -> abs(imag(x)) < 1e-10, χ) ? Float64.(round.(real.(χ); digits=12)) :
        ComplexF64.(χ)

    order(G::ChainGroup) = G.L * (iszero(G.reflection) ? 1 : 2) * (iszero(G.flip) ? 1 : 2)

    # Masking the shifts tells the compiler that they are below 64, so that it can vectorize.
    @inline _rotate(s, k, L, mask) = ((s << (k & 63)) | (s >> ((L - k) & 63))) & mask
    @inline _reflect(s, L) = bitreverse(s) >> (64 - L)

    # The smallest number in the orbit is a rotation that starts with the longest run
    # of zeros, or of ones if spin flip is a symmetry. Only these few
    # rotations have to be compared.
    @inline function representative(G::ChainGroup{S}, s::UInt64) where S
        L, mask = G.L, G.mask
        flips, reflects = !iszero(G.flip), !iszero(G.reflection)
        if s == 0 || s == mask
            flipped = flips && s == mask
            return flipped ? zero(s) : s, flipped ? G.flip : one(S)
        end

        # Bit i of `runs0` (`runs1`) is set if bits i, i-1, ..., i-n of s are zeros (ones).
        # Increase n until no longer run exists.
        runs0 = ~s & mask
        runs1 = flips ? s : zero(s)
        n = 0
        while true
            longer0 = runs0 & _rotate(runs0, 1, L, mask)
            longer1 = runs1 & _rotate(runs1, 1, L, mask)
            iszero(longer0 | longer1) && break
            runs0, runs1 = longer0, longer1
            n += 1
        end

        # Rotate each run to the front. In the reflected state, the run starts at its other end.
        t = _reflect(s, L)
        best, shift, flipped, reflected = typemax(UInt64), 0, false, false
        for flip in (false, true)
            runs = flip ? runs1 : runs0
            change = flip ? mask : zero(mask)
            while !iszero(runs)
                i = trailing_zeros(runs)
                runs &= runs - 1
                k = L - 1 - i
                r = _rotate(s ⊻ change, k, L, mask)
                if r < best
                    best, shift, flipped, reflected = r, k, flip, false
                end
                if reflects
                    k = i - n
                    k = ifelse(k < 0, k + L, k)
                    r = _rotate(t ⊻ change, k, L, mask)
                    if r < best
                        best, shift, flipped, reflected = r, k, flip, true
                    end
                end
            end
        end
        G.trivial && return best, one(S)
        χ = @inbounds G.shift[shift+1]
        flipped && (χ *= G.flip)
        reflected && (χ *= G.reflection)
        return best, χ
    end

    @inline _is_one(x) = abs(x - 1) < 1e-8

    @inline function stabilizer(G::ChainGroup, s::UInt64)
        L, mask = G.L, G.mask
        t = _reflect(s, L)
        n = 0
        compatible = true
        @inbounds for k in 0:(L - 1)
            r = _rotate(s, k, L, mask)
            r < s && return 0
            if r == s
                n += 1
                compatible &= _is_one(G.shift[k+1])
            end
            if !iszero(G.flip)
                f = r ⊻ mask
                f < s && return 0
                if f == s
                    n += 1
                    compatible &= _is_one(G.shift[k+1] * G.flip)
                end
            end
            if !iszero(G.reflection)
                r = _rotate(t, k, L, mask)
                r < s && return 0
                if r == s
                    n += 1
                    compatible &= _is_one(G.shift[k+1] * G.reflection)
                end
                if !iszero(G.flip)
                    f = r ⊻ mask
                    f < s && return 0
                    if f == s
                        n += 1
                        compatible &= _is_one(G.shift[k+1] * G.reflection * G.flip)
                    end
                end
            end
        end
        return compatible ? n : 0
    end

    # True if no number that starts with the `n` bits of `p` is a representative. The
    # smallest rotation starts with the longest run of zeros, so no later run is longer.
    # With spin flip, the same holds for runs of ones.
    function no_representative(G::ChainGroup, p::Int, n::Int)
        p == 0 && return false
        zeros_first = n - (8 * sizeof(p) - leading_zeros(p))
        run, previous = 0, 0
        for i in (n - zeros_first - 1):-1:0
            bit = (p >> i) & 1
            run = bit == previous ? run + 1 : 1
            previous = bit
            run > zeros_first && (bit == 0 || !iszero(G.flip)) && return true
        end
        return false
    end

    # Permutations by which the group acts on the sites, with their characters. Element i of
    # a permutation is the site to which site i moves.
    function permutations(G::ChainGroup)
        L = G.L
        list = [([mod1(i + k, L) for i in 1:L], G.shift[k+1]) for k in 0:(L - 1)]
        iszero(G.reflection) && return list
        return [list; [([mod1(L + 1 - i + k, L) for i in 1:L], G.shift[k+1] * G.reflection)
                       for k in 0:(L - 1)]]
    end


    # Any group of permutations, optionally with spin flip
    struct PermutationGroup{S} <: SymmetryGroup{S}
        L::Int
        mask::UInt64
        permutations::Vector{Vector{Int}}
        characters::Vector{S}
        flip::S
        tables::Array{UInt64,3}     # image of each byte of the state
    end

    function PermutationGroup(L::Int, list, flip)
        χ = _real_if_possible([last.(list); flip])
        perms = first.(list)
        tables = zeros(UInt64, 256, cld(L, 8), length(perms))
        for (n, p) in enumerate(perms), i in 1:L, byte in 0:255
            k, b = divrem(i - 1, 8)
            (byte >> b) & 1 == 1 && (tables[byte+1, k+1, n] |= UInt64(1) << (p[i] - 1))
        end
        return PermutationGroup(L, _mask(L), perms, χ[1:end-1], χ[end], tables)
    end

    order(G::PermutationGroup) = length(G.permutations) * (iszero(G.flip) ? 1 : 2)
    permutations(G::PermutationGroup) = collect(zip(G.permutations, G.characters))
    no_representative(::PermutationGroup, p, n) = false

    @inline function _permute(G::PermutationGroup, s::UInt64, n::Int)
        r = zero(UInt64)
        @inbounds for k in axes(G.tables, 2)
            r |= G.tables[((s >> (8 * (k - 1))) & 0xff) + 1, k, n]
        end
        return r
    end

    @inline function representative(G::PermutationGroup{S}, s::UInt64) where S
        best, element, flipped = typemax(UInt64), 1, false
        flips = !iszero(G.flip)
        for n in eachindex(G.permutations)
            r = _permute(G, s, n)
            if r < best
                best, element, flipped = r, n, false
            end
            if flips && (r ⊻ G.mask) < best
                best, element, flipped = r ⊻ G.mask, n, true
            end
        end
        χ = @inbounds G.characters[element]
        return best, flipped ? χ * G.flip : χ
    end

    @inline function stabilizer(G::PermutationGroup, s::UInt64)
        count = 0
        compatible = true
        for n in eachindex(G.permutations)
            r = _permute(G, s, n)
            r < s && return 0
            if r == s
                count += 1
                compatible &= _is_one(G.characters[n])
            end
            if !iszero(G.flip)
                r ⊻= G.mask
                r < s && return 0
                if r == s
                    count += 1
                    compatible &= _is_one(G.characters[n] * G.flip)
                end
            end
        end
        return compatible ? count : 0
    end

    # All products of the generators, with the product of their eigenvalues
    function _generate(L, generators)
        identity = collect(1:L)
        characters = Dict{Vector{Int},ComplexF64}(identity => 1.0)
        queue = [identity]
        while !isempty(queue)
            p = pop!(queue)
            for (g, χ) in generators
                product = g[p]
                value = characters[p] * χ
                if haskey(characters, product)
                    abs(characters[product] - value) < 1e-8 || throw(ArgumentError(
                        "no state has all of these symmetry eigenvalues; for example, a " *
                        "reflection needs momentum 0 or π, and L translations must give 1"
                    ))
                else
                    characters[product] = value
                    push!(queue, product)
                end
            end
        end
        return sort!(collect(characters); by=first)
    end


    # ------------------------------------------------------------
    # Representatives
    # ------------------------------------------------------------

    # Sorted list of representatives. Only the low 32 bits are stored. `offsets[h+1]` is the
    # index before the first state whose leading bits, those above `shift`, are h.
    struct OrbitBasis
        low::Vector{UInt32}
        kind::Vector{UInt8}         # index into `norms`
        norms::Vector{Float64}      # possible values of √|stab(a)|
        offsets::Vector{Int}
        shift::Int
    end

    function OrbitBasis(G::SymmetryGroup, nup::Union{Nothing,Int})
        L = G.L
        sizes = filter(n -> order(G) % n == 0, 1:order(G))
        length(sizes) < 256 || throw(ArgumentError("the symmetry group is too large"))
        kind_of = zeros(UInt8, order(G))
        kind_of[sizes] = eachindex(sizes)

        # States with the same leading bits p are one piece of work. Go through the pieces
        # twice, first to count the representatives, so that no memory is wasted.
        head = max(min(L ÷ 2, 16), L - 32)
        tail = L - head
        function visit(f, p)
            no_representative(G, p, head) && return
            _foreach_representative(f, G, UInt64(p) << tail, tail,
                                    isnothing(nup) ? nothing : nup - count_ones(p))
        end
        stops = zeros(Int, (1 << head) + 1)
        _foreach_range(1 << head, 1) do piece
            count = Ref(0)
            visit((s, n) -> count[] += 1, first(piece) - 1)
            stops[first(piece)+1] = count[]
        end
        cumsum!(stops, stops)
        N = stops[end]
        low = Vector{UInt32}(undef, N)
        kind = Vector{UInt8}(undef, N)
        _foreach_range(1 << head, 1) do piece
            i = Ref(stops[first(piece)])
            visit(first(piece) - 1) do s, n
                i[] += 1
                @inbounds low[i[]], kind[i[]] = s % UInt32, kind_of[n]
            end
        end

        bits = clamp(ceil(Int, log2(N + 1)) + 2, max(L - 32, 0), max(L - 32, min(L, 24)))
        shift = L - bits
        offsets = zeros(Int, (1 << bits) + 1)
        for p in 0:((1 << head) - 1), i in (stops[p+1] + 1):stops[p+2]
            offsets[(((UInt64(p) << tail) | (low[i] & _mask(tail))) >> shift) + 2] += 1
        end
        cumsum!(offsets, offsets)
        return OrbitBasis(low, kind, sqrt.(sizes), offsets, shift)
    end

    # Call f(state, size of the stabilizer) for the representatives that have the leading bits
    # `start` and `n` up spins in the other bits.
    function _foreach_representative(f, G, start, tail, n)
        function check(s)
            count = stabilizer(G, s)
            count > 0 && f(s, count)
        end
        if isnothing(n)
            foreach(v -> check(start | v), UInt64(0):_mask(tail))
        elseif n == 0
            check(start)
        elseif 0 < n <= tail
            v = _mask(n)
            while v <= _mask(tail)
                check(start | v)
                v = next_combination(v)
            end
        end
        return nothing
    end

    Base.length(B::OrbitBasis) = length(B.low)

    # Position of a representative, or 0 if it has no state in the sector
    @inline position(B::OrbitBasis, s::UInt64) = _search(B, s, _bucket(B, s)...)

    @inline function _bucket(B::OrbitBasis, s::UInt64)
        h = (s >> B.shift) % Int
        return @inbounds B.offsets[h+1] + 1, B.offsets[h+2]
    end

    @inline function _search(B::OrbitBasis, s::UInt64, first::Int, last::Int)
        l = s % UInt32
        n = last - first + 1
        n > 0 || return 0
        @inbounds begin
            while n > 1
                half = n >> 1
                first = ifelse(B.low[first+half] <= l, first + half, first)
                n -= half
            end
            return B.low[first] == l ? first : 0
        end
    end

    # Call f(i, state) for each index in the range.
    @inline function _foreach_state(f, B::OrbitBasis, range)
        h = searchsortedlast(B.offsets, first(range) - 1)
        low_mask = _mask(B.shift)
        @inbounds for i in range
            while B.offsets[h+1] < i
                h += 1
            end
            f(i, (UInt64(h - 1) << B.shift) | (B.low[i] & low_mask))
        end
    end


    # ------------------------------------------------------------
    # Model
    # ------------------------------------------------------------

    # Bonds with the same couplings and the same distance j - i > 0, as a mask of the sites
    # i. `D` is the DM interaction from i to j.
    struct BondSet
        J::Float64
        D::Float64
        distance::Int
        mask::UInt64
    end

    function _bond_sets(list, dm=[])
        # Two bonds between the same sites are added up, because a mask holds each bond once.
        strengths, directed = _couplings(list), _couplings(dm; directed=true)
        masks = Dict{Tuple{Float64,Float64,Int},UInt64}()
        for (i, j) in union(keys(strengths), keys(directed))
            J, D = get(strengths, (i, j), 0.0), get(directed, (i, j), 0.0)
            iszero(J) && iszero(D) && continue
            key = (J, D, j - i)
            masks[key] = get(masks, key, UInt64(0)) | (UInt64(1) << (i - 1))
        end
        return [BondSet(J, D, d, m) for ((J, D, d), m) in sort!(collect(masks))]
    end

    # Total strength of each bond (i, j) with i < j. A directed one changes its sign when
    # the sites are exchanged.
    function _couplings(list; directed=false)
        strengths = Dict{Tuple{Int,Int},Float64}()
        for (i, j, J) in list
            i == j && throw(ArgumentError("a bond needs two different sites"))
            strengths[minmax(i, j)] = get(strengths, minmax(i, j), 0.0) +
                                       (directed && i > j ? -J : J)
        end
        return strengths
    end

    """
        SymmetricModel(model; momentum=nothing, reflection=nothing, spinflip=nothing,
                       lattice=nothing, symmetries=[])

    Restrict a [`Model`](@ref build_model) to states with given eigenvalues of its
    symmetries. The basis is smaller by about the number of symmetry operations, `4L` for a
    periodic chain, so larger systems fit in memory. Build `model` with `basis=false`, because
    its own basis is not needed.

    - `momentum`: the eigenvalue of a translation by one site is `exp(-ik)`. For a periodic
      chain, `k` is one of [`momenta(model)`](@ref momenta). For a periodic lattice, pass the
      lattice as `lattice` and one of `momenta(lattice)`.
    - `reflection`: `1` or `-1`, for a chain. With a momentum, that must be `0` or `π`.
    - `spinflip`: `1` or `-1`, for a model without longitudinal field and with `nup` equal to
      `L/2` or `nothing`.
    - `symmetries`: other symmetries, as pairs `permutation => eigenvalue`. Element `i` of the
      permutation is the site to which site `i` moves. This also works for open boundaries.

    An `ArgumentError` is thrown if the model does not have one of the symmetries. A
    Dzyaloshinskii–Moriya interaction changes its sign under spin flip, and in a chain also
    under reflection, so only translations remain there.

    The result can be used with `groundstate`, `time_evolve`, `loschmidt_echo`,
    `structure_factor` and `dynamical_structure_factor`. State vectors hold one number per
    basis state of the sector; [`expand_state`](@ref) converts them. They are real if all
    eigenvalues are and the model has no Dzyaloshinskii–Moriya interaction. Models with the same `L`, `nup` and symmetries have the same basis.

    # Example
    ```julia
    model = XXZChain(28; nup=14, boundary=:periodic, basis=false)
    sector = SymmetricModel(model; momentum=0, reflection=1, spinflip=1)
    E0, ψ0 = groundstate(sector)
    ```
    """
    struct SymmetricModel{S,G<:SymmetryGroup{S}} <: AbstractModel
        model::Model
        group::G
        basis::OrbitBasis
        hopping::Vector{BondSet}
        zz::Vector{BondSet}
    end

    function SymmetricModel(model::Model; momentum=nothing, reflection=nothing,
                            spinflip=nothing, lattice=nothing, symmetries=[])
        L = model.L
        L <= 48 || throw(ArgumentError("symmetry sectors are limited to 48 sites"))
        for value in (reflection, spinflip)
            value in (nothing, 1, -1) ||
                throw(ArgumentError("reflection and spinflip must be 1 or -1"))
        end
        isnothing(spinflip) || _check_flip(model)
        flip = something(spinflip, 0)

        generators = Pair{Vector{Int},ComplexF64}[]
        if isnothing(lattice)
            isnothing(momentum) && isnothing(reflection) || SpinModel.is_chain(model) ||
                throw(ArgumentError("for a lattice, pass the keyword `lattice`"))
            momentum isa Union{Nothing,Real} ||
                throw(ArgumentError("the momentum of a chain must be a number"))
            isnothing(momentum) || push!(generators, [2:L; 1] => cis(-momentum))
            isnothing(reflection) || push!(generators, collect(L:-1:1) => reflection)
        else
            isnothing(reflection) || throw(ArgumentError(
                "`reflection` is for chains; use `symmetries` for a lattice"
            ))
            if !isnothing(momentum)
                length(momentum) == 2 ||
                    throw(ArgumentError("the momentum of a lattice must have two components"))
                for (p, a) in zip(translations(lattice), eachcol(lattice.vectors))
                    push!(generators, p => cis(-dot(momentum, a)))
                end
            end
        end
        for (p, χ) in symmetries
            sort(p) == 1:L || throw(ArgumentError("$p is not a permutation of the sites"))
            push!(generators, collect(Int, p) => χ)
        end
        for (p, _) in generators
            _is_symmetry(model, p) || throw(ArgumentError(
                "the model does not have the symmetry $p; translations need periodic boundaries"
            ))
        end

        if isnothing(lattice) && !isnothing(momentum) && isempty(symmetries)
            _generate(L, generators)        # check the eigenvalues
            shift = [cis(-momentum * k) for k in 0:(L - 1)]
            return SymmetricModel(model, ChainGroup(L, shift, something(reflection, 0), flip))
        end
        return SymmetricModel(model, PermutationGroup(L, _generate(L, generators), flip))
    end

    SymmetricModel(model::Model, G::SymmetryGroup) =
        SymmetricModel(model, G, OrbitBasis(G, model.nup),
                       _bond_sets(model.hopping_list, model.dm_list), _bond_sets(model.zz_list))

    function _check_flip(model)
        all(iszero, values(_couplings(model.dm_list; directed=true))) || throw(ArgumentError(
            "spinflip is not a symmetry of a Dzyaloshinskii–Moriya interaction"
        ))
        all(iszero, model.onsite_field) && (isnothing(model.nup) || 2 * model.nup == model.L) ||
            throw(ArgumentError(
                "spinflip needs a model without longitudinal field, and nup = L/2 or no nup"
            ))
    end

    function _is_symmetry(model, p)
        for list in (model.hopping_list, model.zz_list)
            J = _couplings(list)
            all(isapprox(get(J, minmax(p[i], p[j]), 0.0), Jij; atol=1e-12)
                for ((i, j), Jij) in J) || return false
        end
        D = _couplings(model.dm_list; directed=true)
        for ((i, j), Dij) in D
            Dp = get(D, minmax(p[i], p[j]), 0.0)
            isapprox(p[i] < p[j] ? Dp : -Dp, Dij; atol=1e-12) || return false
        end
        return model.onsite_field[p] ≈ model.onsite_field &&
               model.transverse_field[p] ≈ model.transverse_field
    end

    """
        translations(lattice)

    Return the translations of a periodic [`Lattice`](@ref) by its two lattice vectors, as
    permutations of the sites.
    """
    function translations(lattice::Lattice)
        L1, L2 = lattice.size
        n = size(lattice.positions, 2) ÷ (L1 * L2)
        site(x, y, s) = s + n * (mod(y, L2) + L2 * mod(x, L1))
        cells = [(x, y, s) for x in 0:(L1 - 1) for y in 0:(L2 - 1) for s in 1:n]
        return [site(x + 1, y, s) for (x, y, s) in cells],
               [site(x, y + 1, s) for (x, y, s) in cells]
    end

    dimension(sym::SymmetricModel) = length(sym.basis)
    scalartype(sym::SymmetricModel{S}) where S = promote_type(S, scalartype(sym.model))
    require_basis(sym::SymmetricModel) = iszero(dimension(sym)) ?
        throw(ArgumentError("there is no state with these symmetry eigenvalues")) : nothing

    SpinModel.momenta(sym::SymmetricModel) = momenta(sym.model)

    Base.show(io::IO, sym::SymmetricModel) = print(
        io, "SymmetricModel with ", sym.model.L, " sites, ", order(sym.group),
        " symmetry operations and ", dimension(sym), " basis states")


    # ------------------------------------------------------------
    # Hamiltonian
    # ------------------------------------------------------------

    function apply_H!(out::AbstractVector{T}, ψ::AbstractVector{T}, sym::SymmetricModel;
                      β::Real=0) where T<:Number
        N = dimension(sym)
        length(out) == length(ψ) == N || throw(DimensionMismatch(
            "the vectors have lengths $(length(out)) and $(length(ψ)), expected $N"
        ))
        T <: Real && scalartype(sym) <: Complex && throw(ArgumentError(
            "this symmetry sector needs complex vectors"
        ))
        field = [(h, reduce(|, UInt64(1) << (i - 1) for i in findall(==(h), sym.model.onsite_field)))
                 for h in unique(sym.model.onsite_field) if !iszero(h)]
        transverse = [(i - 1, h / 2) for (i, h) in enumerate(sym.model.transverse_field) if !iszero(h)]
        _foreach_range(N, 2048) do range
            flips = sum(b -> count_ones(b.mask), sym.hopping; init=0) + length(transverse)
            buffer = FlipBuffer{scalartype(sym)}(64, 64 * flips)
            for block in Iterators.partition(range, 64)
                _apply_block!(out, ψ, sym.group, sym.basis, sym.hopping, sym.zz, field,
                              transverse, Float64(β), block, buffer)
            end
        end
        return out
    end

    # The off-diagonal matrix elements of a block of basis states
    struct FlipBuffer{S}
        state::Vector{UInt64}       # representative of the flipped state
        weight::Vector{S}           # coupling times character
        first::Vector{Int}          # where to search for the representative
        last::Vector{Int}
        stop::Vector{Int}           # last element of each basis state in the block
    end
    FlipBuffer{S}(block::Int, n::Int) where S = FlipBuffer{S}(
        zeros(UInt64, n), zeros(S, n), zeros(Int, n), zeros(Int, n), zeros(Int, block))

    # Large sectors spend much of the time waiting for memory. Each step is therefore done for
    # the whole block before the next one, so that the processor can overlap the accesses.
    function _apply_block!(out::AbstractVector{T}, ψ, G, B, hopping, zz, field, transverse,
                           β, block, buffer) where T
        (; state, weight, stop) = buffer
        _foreach_state(B, block) do i, s
            @inbounds begin
                diagonal = 0.0
                for b in zz
                    antiparallel = count_ones((s ⊻ (s >> b.distance)) & b.mask)
                    diagonal += b.J / 4 * (count_ones(b.mask) - 2 * antiparallel)
                end
                for (h, sites) in field
                    diagonal += h / 2 * (2 * count_ones(s & sites) - count_ones(sites))
                end
                value = diagonal * ψ[i]
                out[i] = iszero(β) ? value : value + β * out[i]
            end
            c = i - first(block) + 1
            done = c == 1 ? 0 : @inbounds stop[c-1]
            @inbounds stop[c] = _flips!(state, weight, done, G, hopping, transverse, s)
        end

        @inbounds begin
            n = stop[length(block)]
            for e in 1:n
                buffer.first[e], buffer.last[e] = _bucket(B, state[e])
            end
            for e in 1:n
                buffer.first[e] = _search(B, state[e], buffer.first[e], buffer.last[e])
            end
            e = 1
            for (c, i) in enumerate(block)
                sum = zero(promote_type(T, eltype(weight)))
                while e <= stop[c]
                    k = buffer.first[e]
                    k == 0 || (sum += weight[e] * B.norms[B.kind[k]] * ψ[k])
                    e += 1
                end
                out[i] += sum / B.norms[B.kind[i]]
            end
        end
        return nothing
    end

    # Matrix element of a bond that starts at bit `site`, as in Hamiltonian.apply_H!
    @inline _amplitude(::Type{<:Real}, b::BondSet, s, site) = b.J
    @inline _amplitude(::Type{<:Complex}, b::BondSet, s, site) =
        complex(b.J, ifelse((s >> site) & 1 == 1, b.D / 2, -b.D / 2))

    function _flips!(state, weight, n, G, hopping, transverse, s)
        @inbounds for b in hopping
            bonds = (s ⊻ (s >> b.distance)) & b.mask
            pair = UInt64(1) | (UInt64(1) << b.distance)
            while !iszero(bonds)
                site = trailing_zeros(bonds)
                r, χ = representative(G, s ⊻ (pair << site))
                bonds &= bonds - 1
                n += 1
                state[n], weight[n] = r, _amplitude(eltype(weight), b, s, site) * χ
            end
        end
        @inbounds for (site, h) in transverse
            r, χ = representative(G, s ⊻ (UInt64(1) << site))
            n += 1
            state[n], weight[n] = r, h * χ
        end
        return n
    end


    # ------------------------------------------------------------
    # States and observables
    # ------------------------------------------------------------

    # ⟨s|ψ⟩ for any state s
    @inline function amplitude(sym::SymmetricModel, ψ, s::UInt64)
        r, χ = representative(sym.group, s)
        k = position(sym.basis, r)
        k == 0 && return zero(χ * ψ[1])
        return χ * ψ[k] * sym.basis.norms[sym.basis.kind[k]] / sqrt(order(sym.group))
    end

    function _check_length(sym, ψ)
        length(ψ) == dimension(sym) || throw(DimensionMismatch(
            "state vector has length $(length(ψ)), expected $(dimension(sym))"
        ))
    end

    """
        expand_state(sector, ψ, model)

    Convert a state vector of a [`SymmetricModel`](@ref) to the basis of `model`, which must be
    built with the same `L` and `nup` and with its basis. All functions for ordinary models can
    then be used, but the vector is much longer.
    """
    function expand_state(sym::SymmetricModel, ψ::AbstractVector, model::Model)
        _check_length(sym, ψ)
        SpinModel.require_basis(model)
        model.L == sym.model.L && model.nup == sym.model.nup ||
            throw(ArgumentError("the models must have the same L and nup"))
        out = Vector{promote_type(eltype(ψ), eltype(sym.group))}(undef, length(model.states))
        @threads for i in eachindex(out)
            out[i] = amplitude(sym, ψ, model.states[i])
        end
        return out
    end

    function fill_state!(ψ, sym::SymmetricModel, f)
        B, n = sym.basis, sqrt(order(sym.group))
        _foreach_range(length(ψ), 2048) do range
            _foreach_state(B, range) do k, s
                @inbounds ψ[k] = f(s) * n / B.norms[B.kind[k]]
            end
        end
        return ψ
    end

    # ⟨Sᶻᵢ⟩ and ⟨SᶻᵢSᶻⱼ⟩
    function sz_correlations(sym::SymmetricModel, ψ::AbstractVector)
        _check_length(sym, ψ)
        L = sym.model.L
        m, C = zeros(L), zeros(L, L)
        guard = ReentrantLock()
        _foreach_range(dimension(sym), 1 << 16) do range
            m1, C1 = zeros(L), zeros(L, L)
            _foreach_state(sym.basis, range) do k, s
                @inbounds begin
                    p = abs2(ψ[k])
                    for j in 1:L
                        zj = p * (((s >> (j - 1)) & 1) - 0.5)
                        m1[j] += zj
                        for i in 1:j
                            C1[i, j] += ifelse((s >> (i - 1)) & 1 == 1, 0.5, -0.5) * zj
                        end
                    end
                end
            end
            @lock guard (m .+= m1; C .+= C1)
        end
        C = Symmetric(C)

        # Average over the orbits
        perms = first.(permutations(sym.group))
        mean_m = sum(p -> m[p], perms) ./ length(perms)
        iszero(sym.group.flip) || fill!(mean_m, 0)
        return mean_m, sum(p -> C[p, p], perms) ./ length(perms)
    end

    # S±_q or Sᶻ_q acting on ψ lands in another sector. Return that sector and the vector, or
    # `nothing` if the operator annihilates every state.
    function excite(sym::SymmetricModel, ψ::AbstractVector, q, component::Symbol)
        component in (:zz, :pm, :mp) || throw(ArgumentError(
            "unsupported component: $component; expected :zz, :pm or :mp"
        ))
        model = sym.model
        L = model.L
        target_model = model
        if component !== :zz && !isnothing(model.nup)
            nup = model.nup + (component === :mp ? 1 : -1)
            0 <= nup <= L || return nothing
            target_model = build_model(L; nup, basis=false, hopping=model.hopping_list,
                                       zz=model.zz_list, onsite_field=model.onsite_field,
                                       positions=model.positions, dm=model.dm_list)
        end
        phases = SpinModel.phase_factors(model, q) ./ sqrt(L)
        flip = component === :zz ? -sym.group.flip : zero(sym.group.flip)
        target = SymmetricModel(target_model, _excited_group(sym.group, phases, flip))

        ϕ = Vector{ComplexF64}(undef, dimension(target))
        G, B = target.group, target.basis
        _foreach_range(length(ϕ), 2048) do range
            _foreach_state(B, range) do k, s
                @inbounds ϕ[k] = sqrt(order(G)) / B.norms[B.kind[k]] *
                                 _excited_amplitude(sym, ψ, s, phases, component)
            end
        end
        return target, ϕ
    end

    @inline function _excited_amplitude(sym, ψ, s, phases, component)
        value = zero(ComplexF64)
        if component === :zz
            for r in eachindex(phases)
                value += ifelse((s >> (r - 1)) & 1 == 1, 0.5, -0.5) * phases[r]
            end
            return value * amplitude(sym, ψ, s)
        end
        for r in eachindex(phases)
            # Site r has just been flipped, so the source state has the other spin.
            ((s >> (r - 1)) & 1 == 1) == (component === :mp) || continue
            value += phases[r] * amplitude(sym, ψ, s ⊻ (UInt64(1) << (r - 1)))
        end
        return value
    end

    # O_q = Σᵢ exp(iq⋅rᵢ) Oᵢ is an eigenoperator of the permutation p if
    # exp(iq⋅(rᵢ - r_p(i))) is the same for all i. Keep these permutations.
    function _operator_character(phases, p)
        c = phases[1] / phases[p[1]]
        return all(i -> abs(phases[i] / phases[p[i]] - c) < 1e-8, eachindex(p)) ? c : nothing
    end

    function _excited_group(G::ChainGroup, phases, flip)
        L = G.L
        c = _operator_character(phases, [2:L; 1])
        isnothing(c) && throw(ArgumentError(
            "q must be one of momenta(model), because the state has a fixed momentum"
        ))
        reflection = iszero(G.reflection) ? nothing : _operator_character(phases, L:-1:1)
        return ChainGroup(L, G.shift .* c .^ (0:(L - 1)),
                          G.reflection * something(reflection, 0), flip)
    end

    function _excited_group(G::PermutationGroup, phases, flip)
        list = [(p, χ * c) for (p, χ) in permutations(G)
                for c in (_operator_character(phases, p),) if !isnothing(c)]
        return PermutationGroup(G.L, list, flip)
    end

end # module
