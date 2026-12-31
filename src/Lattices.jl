module Lattices

    using LinearAlgebra
    using ..SpinModel

    export Lattice, Ladder, SquareLattice, TriangularLattice, HoneycombLattice, XXZModel

    """
        Lattice

    Sites, nearest-neighbour bonds and lattice vectors of a finite cluster. Construct one
    with [`Ladder`](@ref), [`SquareLattice`](@ref), [`TriangularLattice`](@ref) or
    [`HoneycombLattice`](@ref), and turn it into a model with [`XXZModel`](@ref).

    # Fields
    - `size`: number of unit cells along each lattice vector.
    - `vectors`: the lattice vectors, one per column.
    - `positions`: the position of each site, one per column.
    - `bonds`: `bonds[k]` holds the pairs of sites `(i, j)` joined by a bond of direction `k`.

    Sites are numbered along the last lattice vector first. The two sites of each rung of a
    ladder are therefore neighbours in the numbering, as matrix product states prefer.
    """
    struct Lattice
        size::Tuple{Int,Int}
        vectors::Matrix{Float64}
        positions::Matrix{Float64}
        bonds::Vector{Vector{Tuple{Int,Int}}}
    end

    # `basis` holds the sites of one unit cell. A bond (s1, s2, shift) joins site s1 of
    # each cell to site s2 of the cell displaced by `shift`.
    function _build(dims, vectors, basis, bond_types, boundary)
        all(>=(1), dims) || throw(ArgumentError("the lattice needs at least one cell in each direction"))
        periodic = _periodic(boundary)
        L1, L2 = dims
        n = size(basis, 2)
        site(x, y, s) = s + n * (y + L2 * x)

        positions = zeros(2, n * L1 * L2)
        for x in 0:(L1 - 1), y in 0:(L2 - 1), s in 1:n
            positions[:, site(x, y, s)] = vectors * [x, y] + basis[:, s]
        end

        bonds = map(bond_types) do (s1, s2, (dx, dy))
            list = Tuple{Int,Int}[]
            for x in 0:(L1 - 1), y in 0:(L2 - 1)
                x2, y2 = x + dx, y + dy
                (periodic[1] || 0 <= x2 < L1) && (periodic[2] || 0 <= y2 < L2) || continue
                i, j = site(x, y, s1), site(mod(x2, L1), mod(y2, L2), s2)
                # Two cells around a periodic direction are joined once, not twice.
                i == j || (i, j) in list || (j, i) in list || push!(list, (i, j))
            end
            list
        end
        return Lattice(dims, vectors, positions, bonds)
    end

    _periodic(boundary::Symbol) = _periodic((boundary, boundary))
    function _periodic(boundary::Tuple{Symbol,Symbol})
        all(in((:open, :periodic)), boundary) ||
            throw(ArgumentError("boundary must be :open or :periodic"))
        return boundary .=== :periodic
    end

    """
        Ladder(L; legs=2, boundary=:open)

    Ladder of `L` rungs along x with `legs` sites each. `boundary` applies along the legs;
    the rungs are always open. Bond directions: 1 along the legs, 2 along the rungs.
    """
    Ladder(L::Int; legs::Int=2, boundary::Symbol=:open) =
        SquareLattice(L, legs; boundary=(boundary, :open))

    """
        SquareLattice(Lx, Ly; boundary=:open)

    Square lattice with lattice constant 1. Bond directions: 1 along x, 2 along y.

    `boundary` is `:open`, `:periodic`, or one of them per direction, such as
    `(:periodic, :open)` for a cylinder. As in [`XXZChain`](@ref), a periodic direction
    with only two sites has a single bond between them.
    """
    SquareLattice(Lx::Int, Ly::Int; boundary=:open) = _build(
        (Lx, Ly), [1.0 0.0; 0.0 1.0], zeros(2, 1),
        [(1, 1, (1, 0)), (1, 1, (0, 1))], boundary)

    """
        TriangularLattice(L1, L2; boundary=:open)

    Triangular lattice with lattice constant 1 and lattice vectors `(1, 0)` and
    `(1/2, √3/2)`. The three bond directions are these two vectors and `(-1/2, √3/2)`.
    See [`SquareLattice`](@ref) for `boundary`.
    """
    TriangularLattice(L1::Int, L2::Int; boundary=:open) = _build(
        (L1, L2), [1.0 0.5; 0.0 √3/2], zeros(2, 1),
        [(1, 1, (1, 0)), (1, 1, (0, 1)), (1, 1, (-1, 1))], boundary)

    """
        HoneycombLattice(L1, L2; boundary=:open)

    Honeycomb lattice of `2 * L1 * L2` sites with bonds of length 1 and lattice vectors
    `(√3, 0)` and `(√3/2, 3/2)`. The three bond directions are `(0, 1)`, `(-√3/2, -1/2)`
    and `(√3/2, -1/2)`. See [`SquareLattice`](@ref) for `boundary`.
    """
    HoneycombLattice(L1::Int, L2::Int; boundary=:open) = _build(
        (L1, L2), [√3 √3/2; 0.0 1.5], [0.0 0.0; 0.0 1.0],
        [(1, 2, (0, 0)), (1, 2, (0, -1)), (1, 2, (1, -1))], boundary)


    """
        momenta(lattice)

    Return the momenta `n₁/L₁ b₁ + n₂/L₂ b₂` that fit on the cluster, as a vector of
    `[qx, qy]`. `b₁` and `b₂` are the reciprocal lattice vectors and `L₁ × L₂` is the
    number of cells. `n₂` runs fastest.
    """
    function SpinModel.momenta(lattice::Lattice)
        reciprocal = 2π * inv(lattice.vectors)'
        L1, L2 = lattice.size
        return [reciprocal * [n1 / L1, n2 / L2] for n1 in 0:(L1 - 1) for n2 in 0:(L2 - 1)]
    end


    """
        XXZModel(lattice; Jxy=1.0, Jz=1.0, hz=0.0, hx=0.0, D=0.0, nup=nothing, basis=true)

    Construct a nearest-neighbour spin-1/2 XXZ model on a [`Lattice`](@ref).

    `Jxy`, `Jz` and `D` are numbers, or tuples with one value per bond direction. The
    Dzyaloshinskii–Moriya interaction `D ẑ⋅(Sᵢ × Sⱼ)` of a bond points from `i` to `j`, as
    listed in `lattice.bonds`, which is along the bond direction. The other
    arguments are the same as for [`XXZChain`](@ref), but cannot depend on time; use a
    [`DrivenModel`](@ref) for that.

    # Example
    ```julia
    # Heisenberg ladder with J = 1 on the legs and J = 2 on the rungs
    model = XXZModel(Ladder(8; boundary=:periodic); Jxy=(1, 2), Jz=(1, 2), nup=8)
    ```
    """
    function XXZModel(
        lattice::Lattice;
        Jxy::Union{Real,Tuple}=1.0,
        Jz::Union{Real,Tuple}=1.0,
        hz::Real=0.0,
        hx::Real=0.0,
        D::Union{Real,Tuple}=0.0,
        nup::Union{Nothing,Int}=nothing,
        basis::Bool=true,
    )
        L = size(lattice.positions, 2)
        return build_model(
            L;
            nup, basis,
            hopping=_couplings(lattice, Jxy, 0.5),
            zz=_couplings(lattice, Jz, 1.0),
            dm=_couplings(lattice, D, 1.0),
            onsite_field=fill(Float64(hz), L),
            transverse_field=fill(Float64(hx), L),
            positions=lattice.positions,
        )
    end

    function _couplings(lattice, J, factor)
        n = length(lattice.bonds)
        Js = J isa Real ? ntuple(_ -> J, n) : J
        length(Js) == n || throw(ArgumentError(
            "got $(length(Js)) couplings for a lattice with $n bond directions"
        ))
        return [(i, j, factor * Float64(Jk)) for (Jk, list) in zip(Js, lattice.bonds) for (i, j) in list]
    end

end # module
