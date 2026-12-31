module SpinModel

    export Model, DrivenModel, build_model, nn_hopping, long_range_hopping, XXZChain, momenta
    using ..Basis
    using ..Basis: BasisIndex

    # Models that have a many-body basis: `Model`, and `SymmetricModel` in Symmetries.jl
    abstract type AbstractModel end

    # Number of basis states, and the number type of H in that basis
    function dimension end
    function scalartype end

    mutable struct Model <: AbstractModel
        L::Int                      # number of spins
        nup::Union{Nothing,Int}     # nothing = full, Int = sector
        mode::Symbol                 # :full or :sector
        states::Vector{UInt64}
        idxmap::BasisIndex
        hopping_list::Vector{Tuple{Int,Int,Float64}}   # S⁺S⁻ or XY
        onsite_field::Vector{Float64}                  # local fields
        zz_list::Vector{Tuple{Int,Int,Float64}}       # SzSz couplings
        positions::Matrix{Float64}                     # one column per site
        transverse_field::Vector{Float64}              # local fields along x
        dm_list::Vector{Tuple{Int,Int,Float64}}       # SxSy - SySx, from i to j
    end

    dimension(model::Model) = length(model.states)
    scalartype(model::Model) = isempty(model.dm_list) ? Float64 : ComplexF64

    # Fill a vector with the coefficients of a state whose amplitudes ⟨s|ψ⟩ are f(s).
    function fill_state!(ψ, model::Model, f)
        Threads.@threads for i in eachindex(ψ, model.states)
            ψ[i] = f(model.states[i])
        end
        return ψ
    end

    # Without positions, the sites form a chain at 0, 1, ..., L-1.
    Model(L, nup, mode, states, idxmap, hopping_list, onsite_field, zz_list,
          positions=_chain_positions(L)) =
        Model(L, nup, mode, states, idxmap, hopping_list, onsite_field, zz_list,
              positions, zeros(L))
    Model(L, nup, mode, states, idxmap, hopping_list, onsite_field, zz_list, positions,
          transverse_field) =
        Model(L, nup, mode, states, idxmap, hopping_list, onsite_field, zz_list,
              positions, transverse_field, Tuple{Int,Int,Float64}[])

    _chain_positions(L) = reshape(collect(0.0:(L - 1)), 1, L)

    """
        build_model(L; nup=nothing, hopping=[], onsite_field=zeros(L), zz=[], basis=true,
                positions=0:L-1, transverse_field=zeros(L), dm=[])

    Create a spin model with given parameters. If `nup` is provided,
    the basis is restricted to that Sᶻ sector. The Hamiltonian is

        H = Σ J (S⁺ᵢS⁻ⱼ + S⁻ᵢS⁺ⱼ) + Σ Jz SᶻᵢSᶻⱼ + Σ D (SˣᵢSʸⱼ - SʸᵢSˣⱼ) + Σᵢ hᵢ Sᶻᵢ + Σᵢ hˣᵢ Sˣᵢ

    with the bonds `(i, j, J)` in `hopping`, the bonds `(i, j, Jz)` in `zz`, the fields `h`
    in `onsite_field` and `hˣ` in `transverse_field`. A transverse field does not conserve
    the magnetization, so it cannot be combined with `nup`.

    The bonds `(i, j, D)` in `dm` are Dzyaloshinskii–Moriya interactions `D ẑ⋅(Sᵢ × Sⱼ)`.
    They have a direction: `(j, i, D)` is the same as `(i, j, -D)`. They conserve the
    magnetization, but the state vectors become complex.

    With `basis=false` the many-body basis is not constructed, so `L` can be large.
    Such a model only works with the matrix-product-state methods that become
    available with `using ITensorMPS`.

    `positions` holds the position of each site, which structure factors use. Give a vector
    of numbers, or a vector of tuples or a matrix with one column per site in two or more
    dimensions. By default, the sites form a chain with spacing 1.
    """
    function build_model(L::Int; 
                        nup::Union{Nothing,Int}=nothing, 
                        hopping=[], onsite_field=zeros(L), zz=[],
                        basis::Bool=true, positions=_chain_positions(L),
                        transverse_field=zeros(L), dm=[])
        r = _position_matrix(positions, L)
        length(transverse_field) == L || throw(ArgumentError(
            "got $(length(transverse_field)) transverse fields for $L sites"
        ))
        isnothing(nup) || all(iszero, transverse_field) || throw(ArgumentError(
            "a transverse field does not conserve the magnetization; build the model " *
            "without `nup`"
        ))
        all(b -> b[1] != b[2], dm) ||
            throw(ArgumentError("a DM bond needs two different sites"))
        if !basis
            L >= 1 || throw(ArgumentError("L must be at least 1"))
            isnothing(nup) || 0 <= nup <= L ||
                throw(ArgumentError("nup must satisfy 0 ≤ nup ≤ L"))
            states, idxmap = UInt64[], BasisIndex()
            mode = isnothing(nup) ? :full : :sector
        elseif isnothing(nup)
            states, idxmap = build_full_basis(L)
            mode = :full
        else
            states, idxmap = build_sector_basis(L, nup)
            mode = :sector
        end

        return Model(L, nup, mode, states, idxmap,
                    [(i,j,J) for (i,j,J) in hopping],
                    Vector{Float64}(onsite_field),
                    [(i,j,Jz) for (i,j,Jz) in zz], r,
                    Vector{Float64}(transverse_field),
                    [(i,j,D) for (i,j,D) in dm if !iszero(D)])
    end

    _position_matrix(r::AbstractVector{<:Real}, L) = _position_matrix(reshape(r, 1, :), L)
    function _position_matrix(r::AbstractVector, L)
        allequal(length.(r)) ||
            throw(ArgumentError("all positions must have the same number of components"))
        return _position_matrix(reduce(hcat, [collect(ri) for ri in r]), L)
    end
    function _position_matrix(r::AbstractMatrix{<:Real}, L)
        size(r, 2) == L || throw(ArgumentError("got $(size(r, 2)) positions for $L sites"))
        return Matrix{Float64}(r)
    end

    # True if the sites are at 0, 1, ..., L-1, so that site numbers are distances.
    is_chain(model) = model.positions == _chain_positions(model.L)

    # Check the momenta and return them as numbers for one-dimensional positions, and as
    # vectors otherwise.
    function momentum_list(model::Model, q::AbstractVector)
        d = size(model.positions, 1)
        d == 1 && all(qi -> qi isa Real, q) && return Float64.(q)
        all(qi -> !(qi isa Real) && length(qi) == d, q) || throw(ArgumentError(
            "each momentum must have $d component$(d == 1 ? "" : "s"), like the positions " *
            "of the sites; for a single momentum, pass a vector with one element"
        ))
        return d == 1 ? [Float64(only(qi)) for qi in q] : [collect(Float64, qi) for qi in q]
    end

    # exp(iq⋅r) for every site
    phase_factors(model::Model, q::Real) = cis.(q .* vec(model.positions))
    phase_factors(model::Model, q::AbstractVector) = cis.(model.positions' * q)

    # Exact methods need the many-body basis.
    function require_basis(model)
        isempty(model.states) && throw(ArgumentError(
            "this model was built with basis=false and has no many-body basis; " *
            "rebuild it with basis=true or use a matrix-product-state method"
        ))
        return nothing
    end

    # The same Hamiltonian in the sector with `Δ` more up spins, or `nothing` if there is
    # no such sector. The full basis already holds every sector.
    function shifted_sector(model::Model, Δ::Int)
        model.nup === nothing && return model
        nup = model.nup + Δ
        0 <= nup <= model.L || return nothing
        return build_model(model.L; nup, hopping=model.hopping_list,
                           onsite_field=model.onsite_field, zz=model.zz_list,
                           positions=model.positions, dm=model.dm_list)
    end

    """
        DrivenModel(H0, f1 => V1, f2 => V2, ...)

    Time-dependent Hamiltonian `H(t) = H0 + f1(t) V1 + f2(t) V2 + ...`.

    `H0`, `V1`, `V2`, ... are models with the same `L` and `nup`, and each `f(t)` returns a
    real number. The positions of the sites are those of `H0`. Evolve a state with `time_evolve`.

    Calling a `DrivenModel` returns the `Model` at one instant: `groundstate(H(0.0))` is the
    ground state of `H` at `t = 0`.

    For a chain with uniform couplings, [`XXZChain`](@ref) accepts functions of time directly.

    # Example
    ```julia
    chain = XXZChain(12; nup=6)
    staggered = build_model(12; nup=6, onsite_field=[(-1.0)^i for i in 1:12])
    H = DrivenModel(chain, (t -> 0.5cos(4t)) => staggered)
    ```
    """
    struct DrivenModel
        L::Int
        nup::Union{Nothing,Int}
        mode::Symbol
        states::Vector{UInt64}
        idxmap::BasisIndex
        drives::Vector{Any}
        # Column 1 of each matrix holds H0, column k + 1 holds the k-th drive.
        hopping_bonds::Vector{Tuple{Int,Int}}
        hopping::Matrix{Float64}
        zz_bonds::Vector{Tuple{Int,Int}}
        zz::Matrix{Float64}
        onsite_field::Matrix{Float64}
        positions::Matrix{Float64}
        transverse_field::Matrix{Float64}
        dm_bonds::Vector{Tuple{Int,Int}}
        dm::Matrix{Float64}
    end

    function DrivenModel(H0::Model, drives::Pair...)
        models = Model[H0]
        for (_, V) in drives
            V isa Model || throw(ArgumentError(
                "each drive must be a pair f => V of a function and a Model"
            ))
            V.L == H0.L && V.nup == H0.nup && length(V.states) == length(H0.states) ||
                throw(ArgumentError("all terms must have the same L, nup and basis"))
            push!(models, V)
        end

        hopping_bonds, hopping = _merge_bonds([m.hopping_list for m in models])
        zz_bonds, zz = _merge_bonds([m.zz_list for m in models])
        # Write every DM bond from the lower to the higher site.
        dm_bonds, dm = _merge_bonds([[(i, j, i < j ? D : -D) for (i, j, D) in m.dm_list]
                                     for m in models])
        return DrivenModel(
            H0.L, H0.nup, H0.mode, H0.states, H0.idxmap, Any[f for (f, _) in drives],
            hopping_bonds, hopping, zz_bonds, zz,
            reduce(hcat, [m.onsite_field for m in models]), H0.positions,
            reduce(hcat, [m.transverse_field for m in models]), dm_bonds, dm,
        )
    end

    # One row of strengths per distinct bond, one column per list
    function _merge_bonds(lists)
        rows = Dict{Tuple{Int,Int},Int}()
        bonds = Tuple{Int,Int}[]
        for list in lists, (i, j, J) in list
            iszero(J) && continue
            get!(rows, minmax(i, j)) do
                push!(bonds, minmax(i, j))
                length(bonds)
            end
        end
        strengths = zeros(length(bonds), length(lists))
        for (k, list) in enumerate(lists), (i, j, J) in list
            iszero(J) || (strengths[rows[minmax(i, j)], k] += J)
        end
        return bonds, strengths
    end

    # Weights of H0 and of each drive at time t
    function drive_weights(H::DrivenModel, t::Real)
        weights = ones(length(H.drives) + 1)
        for (k, f) in enumerate(H.drives)
            weights[k+1] = f(t)
            isfinite(weights[k+1]) ||
                throw(ArgumentError("drive $k is not finite at t = $t"))
        end
        return weights
    end

    # The Model Σₖ weights[k] Hₖ, sharing the basis of H
    function weighted_model(H::DrivenModel, weights::Vector{Float64})
        bonds(list, J) = [(i, j, Jij) for ((i, j), Jij) in zip(list, J)]
        return Model(H.L, H.nup, H.mode, H.states, H.idxmap,
                     bonds(H.hopping_bonds, H.hopping * weights),
                     H.onsite_field * weights,
                     bonds(H.zz_bonds, H.zz * weights), H.positions,
                     H.transverse_field * weights, bonds(H.dm_bonds, H.dm * weights))
    end

    (H::DrivenModel)(t::Real) = weighted_model(H, drive_weights(H, t))

    function nn_hopping(L::Int, J::Float64)
        [(i, i+1, J) for i in 1:(L-1)]
    end

    function long_range_hopping(L::Int, J::Function)
        [(i, j, J(i,j)) for i in 1:L for j in i+1:L]
    end



    """
        XXZChain(L; Jxy=1.0, Jz=1.0, hz=0.0, hx=0.0, D=0.0, nup=nothing, boundary=:open,
                 basis=true)

    Construct a nearest-neighbor spin-1/2 XXZ chain.

    `Jxy`, `Jz`, `hz`, `hx` and `D` can also be functions of time, for example
    `Jz = t -> 1 + 0.5cos(3t)`. The result is then a [`DrivenModel`](@ref) instead of a
    `Model`.

    # Arguments
    - `L`: Number of lattice sites.
    - `Jxy`: XY exchange coupling.
    - `Jz`: Ising coupling.
    - `hz`: Uniform longitudinal field.
    - `hx`: Uniform transverse field. It does not conserve the magnetization, so it cannot
      be combined with `nup`.
    - `D`: Dzyaloshinskii–Moriya interaction `D Σᵢ ẑ⋅(Sᵢ × Sᵢ₊₁)`. For other bonds, use
      [`build_model`](@ref).
    - `nup`: Number of up spins. If `nothing`, use the full Hilbert space.
    - `boundary`: `:open` or `:periodic`.
    - `basis`: Whether to construct the many-body basis. Use `false` for long chains
      treated with matrix product states (see [`build_model`](@ref)).

    # Example
    ```julia
    # Ferromagnetic Ising chain at its critical point, hx = |Jz| / 2
    model = XXZChain(12; Jxy=0.0, Jz=-1.0, hx=0.5, boundary=:periodic)
    ```
    """
    function XXZChain(
        L::Int;
        Jxy::Union{Real,Function}=1.0,
        Jz::Union{Real,Function}=1.0,
        hz::Union{Real,Function}=0.0,
        hx::Union{Real,Function}=0.0,
        D::Union{Real,Function}=0.0,
        nup::Union{Nothing,Int}=nothing,
        boundary::Symbol=:open,
        basis::Bool=true,
    )
        if !all(J -> J isa Real, (Jxy, Jz, hz, hx, D))
            chain(Jxy, Jz, hz, hx, D) =
                XXZChain(L; Jxy, Jz, hz, hx, D, nup, boundary, basis)
            static(J) = J isa Real ? J : 0.0
            drives = Pair[]
            Jxy isa Real || push!(drives, Jxy => chain(1.0, 0.0, 0.0, 0.0, 0.0))
            Jz isa Real || push!(drives, Jz => chain(0.0, 1.0, 0.0, 0.0, 0.0))
            hz isa Real || push!(drives, hz => chain(0.0, 0.0, 1.0, 0.0, 0.0))
            hx isa Real || push!(drives, hx => chain(0.0, 0.0, 0.0, 1.0, 0.0))
            D isa Real || push!(drives, D => chain(0.0, 0.0, 0.0, 0.0, 1.0))
            H0 = chain(static(Jxy), static(Jz), static(hz), static(hx), static(D))
            return DrivenModel(H0, drives...)
        end

        hopping = [(i, i + 1, Float64(Jxy) / 2 )  for i in 1:(L - 1)]
        zz = [(i, i + 1, Float64(Jz)) for i in 1:(L - 1)]
        dm = [(i, i + 1, Float64(D)) for i in 1:(L - 1)]

        if boundary === :periodic
            if L > 2
                push!(hopping, (L, 1, Float64(Jxy) / 2) )
                push!(zz, (L, 1, Float64(Jz)))
                push!(dm, (L, 1, Float64(D)))
            end
        elseif boundary !== :open
            throw(ArgumentError("boundary must be :open or :periodic"))
        end

        return build_model(
            L;
            nup=nup,
            hopping=hopping,
            onsite_field=fill(Float64(hz), L),
            transverse_field=fill(Float64(hx), L),
            zz=zz,
            dm=dm,
            basis=basis,
        )
    end

    """
        momenta(model)

    Return the lattice momenta `q = 2πn/L` of a chain for `n = 0, …, L-1`.
    """
    function momenta(model::Model)
        is_chain(model) || throw(ArgumentError(
            "momenta(model) is only defined for a chain; use momenta(lattice) for a Lattice"
        ))
        return 2π .* (0:(model.L - 1)) ./ model.L
    end



end # module
