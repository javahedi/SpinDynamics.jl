module TruncatedWigner

    # Semiclassical spin dynamics. Quantum fluctuations of the initial product state
    # are sampled at random; every sample then follows classical (mean-field) equations
    # of motion, and observables are averaged over the samples.
    #
    # DTWA: J. Schachenmayer, A. Pikovski, A. M. Rey, Phys. Rev. X 5, 011022 (2015)
    # cTWA: J. Wurtz, A. Polkovnikov, D. Sels, arXiv:1804.10217
    # Discrete sampling of larger local spaces: B. Zhu, A. M. Rey, J. Schachenmayer,
    # arXiv:1905.08782
    # Clusters from the strong-disorder renormalization group: A. Braemer, J. Vahedi,
    # M. Gärttner, Phys. Rev. B 110, 054204 (2024)

    using LinearAlgebra
    using Random
    using ..SpinModel

    export dtwa, ctwa, rg_clusters

    # --------------------------------------------------
    # Initial states
    # --------------------------------------------------

    # Unit vectors along which the spins point, as a 3 × L matrix
    function _directions(model, up::AbstractVector{Bool})
        length(up) == model.L || throw(DimensionMismatch(
            "initial state has $(length(up)) sites, expected $(model.L)"
        ))
        model.nup === nothing || count(up) == model.nup || throw(ArgumentError(
            "initial state has $(count(up)) up spins, but the model has nup=$(model.nup)"
        ))
        n = zeros(3, model.L)
        n[3, :] .= ifelse.(up, 1.0, -1.0)
        return n
    end

    function _directions(model, n::AbstractMatrix{<:Real})
        size(n) == (3, model.L) || throw(DimensionMismatch(
            "initial directions have size $(size(n)), expected $((3, model.L))"
        ))
        model.nup === nothing || throw(ArgumentError(
            "directions can only be used with a model that has no fixed nup"
        ))
        all(>(0), sum(abs2, n; dims=1)) ||
            throw(ArgumentError("every initial direction must be nonzero"))
        return Float64.(n) ./ sqrt.(sum(abs2, n; dims=1))
    end

    # Spinors parallel and antiparallel to a unit vector, as columns
    function _spinors(n)
        θ, ϕ = acos(clamp(n[3], -1, 1)), atan(n[2], n[1])
        c, s, p = cos(θ / 2), sin(θ / 2), cis(ϕ)
        return ComplexF64[c -s*conj(p); s*p c]
    end

    const σ = (ComplexF64[0 1; 1 0], ComplexF64[0 -im; im 0], ComplexF64[1 0; 0 -1])

    _noise(rng, sampling) =
        sampling === :discrete ? rand(rng, (-1.0, 1.0)) : randn(rng)

    # --------------------------------------------------
    # Single spins (DTWA)
    # --------------------------------------------------
    struct SpinSystem
        model::SpinModel.Model
        directions::Matrix{Float64}
        frames::Array{Float64,3}    # two axes orthogonal to each direction
    end

    function SpinSystem(model, directions)
        frames = zeros(3, 2, model.L)
        for i in 1:model.L
            U = _spinors(view(directions, :, i))
            for a in 1:3
                # ⟨0|σ_a|1⟩ = e1_a - i e2_a for the frame that belongs to U
                x = U[:, 1]' * σ[a] * U[:, 2]
                frames[a, 1, i] = real(x)
                frames[a, 2, i] = -imag(x)
            end
        end
        return SpinSystem(model, directions, frames)
    end

    function _sample(sys::SpinSystem, rng, sampling)
        s = sys.directions ./ 2
        for i in 1:sys.model.L, k in 1:2
            x = _noise(rng, sampling)
            for a in 1:3
                s[a, i] += x * sys.frames[a, k, i] / 2
            end
        end
        return s
    end

    # Field B_i = ∂H/∂S_i from the bonds in `hopping`, `zz` and `dm`
    function _add_bond_fields!(B, s, hopping, zz, dm)
        @inbounds for (i, j, J) in hopping
            # J (S⁺S⁻ + S⁻S⁺) = 2J (SˣSˣ + SʸSʸ)
            B[1, i] += 2J * s[1, j]
            B[2, i] += 2J * s[2, j]
            B[1, j] += 2J * s[1, i]
            B[2, j] += 2J * s[2, i]
        end
        @inbounds for (i, j, Jz) in zz
            B[3, i] += Jz * s[3, j]
            B[3, j] += Jz * s[3, i]
        end
        @inbounds for (i, j, D) in dm
            # D (SˣᵢSʸⱼ - SʸᵢSˣⱼ)
            B[1, i] += D * s[2, j]
            B[2, i] -= D * s[1, j]
            B[1, j] -= D * s[2, i]
            B[2, j] += D * s[1, i]
        end
        return B
    end

    _cache(sys::SpinSystem) = zeros(3, sys.model.L)

    # Precession: ds/dt = B × s
    function _derivative!(ds, s, sys::SpinSystem, B)
        fill!(B, 0)
        _add_bond_fields!(B, s, sys.model.hopping_list, sys.model.zz_list, sys.model.dm_list)
        @inbounds for i in axes(s, 2)
            Bx = B[1, i] + sys.model.transverse_field[i]
            By = B[2, i]
            Bz = B[3, i] + sys.model.onsite_field[i]
            x, y, z = s[1, i], s[2, i], s[3, i]
            ds[1, i] = By * z - Bz * y
            ds[2, i] = Bz * x - Bx * z
            ds[3, i] = Bx * y - By * x
        end
        return ds
    end

    _spins!(out, s, sys::SpinSystem) = copyto!(out, s)

    function _add_correlations!(C, s, spins, sys::SpinSystem)
        @inbounds for j in axes(C, 2), i in axes(C, 1)
            C[i, j] += i == j ? 0.25 : spins[3, i] * spins[3, j]
        end
    end

    # --------------------------------------------------
    # Clusters (cTWA)
    # --------------------------------------------------

    # The classical variables of a cluster with D states are the values of all operators
    # |k⟩⟨l|, stored as a Hermitian D × D matrix ρ that evolves like a density matrix in
    # the field of the other clusters. The clusters of one sample share a flat vector.
    struct Cluster
        sites::Vector{Int}
        range::UnitRange{Int}               # position in the flat vector
        U::Matrix{ComplexF64}               # first column is the initial state
        H::Matrix{ComplexF64}
        S::Matrix{Matrix{ComplexF64}}       # S[a, k]: spin component a of the k-th site
    end

    const MAX_CLUSTER = 8

    struct ClusterSystem
        model::SpinModel.Model
        clusters::Vector{Cluster}
        hopping::Vector{Tuple{Int,Int,Float64}}     # bonds between clusters
        zz::Vector{Tuple{Int,Int,Float64}}
        dm::Vector{Tuple{Int,Int,Float64}}
    end

    # Consecutive sites in groups of `cluster_size`, or the given clusters
    function _cluster_sites(model, cluster_size::Int, ::Nothing)
        1 <= cluster_size <= MAX_CLUSTER ||
            throw(ArgumentError("cluster_size must be between 1 and $MAX_CLUSTER"))
        return [collect(sites) for sites in Iterators.partition(1:model.L, cluster_size)]
    end

    function _cluster_sites(model, ::Int, clusters)
        sites = [collect(Int, c) for c in clusters]
        all(c -> 1 <= length(c) <= MAX_CLUSTER, sites) || throw(ArgumentError(
            "every cluster must have between 1 and $MAX_CLUSTER sites"
        ))
        sort!(reduce(vcat, sites; init=Int[])) == 1:model.L || throw(ArgumentError(
            "`clusters` must contain every site from 1 to $(model.L) exactly once"
        ))
        return sites
    end

    function ClusterSystem(model, directions, cluster_sites::Vector{Vector{Int}})
        # Cluster of each site, and its place in that cluster
        of, at = zeros(Int, model.L), zeros(Int, model.L)
        for (n, sites) in enumerate(cluster_sites), (k, i) in enumerate(sites)
            of[i], at[i] = n, k
        end

        clusters = Cluster[]
        offset = 0
        for sites in cluster_sites
            n = length(sites)
            D = 2^n
            embed(op, k) = kron(Matrix{ComplexF64}(I, 2^(k-1), 2^(k-1)), op,
                                Matrix{ComplexF64}(I, 2^(n-k), 2^(n-k)))
            S = [embed(σ[a] ./ 2, k) for a in 1:3, k in 1:n]
            U = foldl(kron, [_spinors(view(directions, :, i)) for i in sites])

            H = zeros(ComplexF64, D, D)
            for (k, i) in enumerate(sites)
                H .+= model.onsite_field[i] .* S[3, k]
                H .+= model.transverse_field[i] .* S[1, k]
            end
            push!(clusters, Cluster(sites, offset+1:offset+D^2, U, H, S))
            offset += D^2
        end

        for (i, j, J) in model.hopping_list
            of[i] == of[j] || continue
            (; H, S) = clusters[of[i]]
            H .+= 2J .* (S[1, at[i]] * S[1, at[j]] .+ S[2, at[i]] * S[2, at[j]])
        end
        for (i, j, Jz) in model.zz_list
            of[i] == of[j] || continue
            (; H, S) = clusters[of[i]]
            H .+= Jz .* (S[3, at[i]] * S[3, at[j]])
        end
        for (i, j, D) in model.dm_list
            of[i] == of[j] || continue
            (; H, S) = clusters[of[i]]
            H .+= D .* (S[1, at[i]] * S[2, at[j]] .- S[2, at[i]] * S[1, at[j]])
        end
        between(bonds) = filter(b -> of[b[1]] != of[b[2]], bonds)
        return ClusterSystem(model, clusters, between(model.hopping_list),
                             between(model.zz_list), between(model.dm_list))
    end

    """
        rg_clusters(model)

    Group the spins of a disordered model into strongly coupled pairs, for the `clusters`
    argument of [`ctwa`](@ref).

    The two spins with the strongest coupling form the first pair, the strongest coupling
    among the remaining spins gives the next one, and so on. A spin that has no coupled
    partner left is a cluster of its own. The strength of a coupling is the width of the
    energy spectrum of the two spins.

    This is the pairing of the strong-disorder renormalization group, without the
    corrections to the couplings of the remaining spins, as in
    [Phys. Rev. B 110, 054204 (2024)](https://doi.org/10.1103/PhysRevB.110.054204).

    # Example
    ```julia
    positions = [1, 9, 10, 17, 30, 32]
    hopping = long_range_hopping(6, (i, j) -> 0.5 / abs(positions[i] - positions[j])^3)
    model = build_model(6; hopping, basis=false)
    rg_clusters(model)      # [[2, 3], [5, 6], [1, 4]]
    ```
    """
    function rg_clusters(model::SpinModel.Model)
        bonds = Dict{Tuple{Int,Int},Tuple{ComplexF64,Float64}}()
        for (i, j, J) in model.hopping_list
            xy, zz = get(bonds, minmax(i, j), (0.0im, 0.0))
            bonds[minmax(i, j)] = (xy + J, zz)
        end
        for (i, j, D) in model.dm_list
            xy, zz = get(bonds, minmax(i, j), (0.0im, 0.0))
            bonds[minmax(i, j)] = (xy + im * (i < j ? D : -D) / 2, zz)
        end
        for (i, j, Jz) in model.zz_list
            xy, zz = get(bonds, minmax(i, j), (0.0im, 0.0))
            bonds[minmax(i, j)] = (xy, zz + Jz)
        end
        # The energies of two spins are ±|J + iD/2| - Jz/4 and, twice, Jz/4.
        width((xy, zz)) = abs(xy) + max(abs(xy), abs(zz) / 2)
        strengths = [(-width(J), bond) for (bond, J) in bonds if width(J) > 0]

        free = trues(model.L)
        clusters = Vector{Int}[]
        for (_, (i, j)) in sort!(strengths)
            free[i] && free[j] || continue
            free[i] = free[j] = false
            push!(clusters, [i, j])
        end
        return append!(clusters, [[i] for i in findall(free)])
    end

    _matrix(x, c::Cluster) = reshape(view(x, c.range), size(c.H))

    # In the state |0⟩ only the operators |0⟩⟨k| + h.c. and i|0⟩⟨k| + h.c. fluctuate,
    # each with variance one.
    function _sample(sys::ClusterSystem, rng, sampling)
        x = Vector{ComplexF64}(undef, last(sys.clusters[end].range))
        for c in sys.clusters
            D = size(c.H, 1)
            ρ = zeros(ComplexF64, D, D)
            ρ[1, 1] = 1
            for k in 2:D
                ξ = (_noise(rng, sampling) + im * _noise(rng, sampling)) / 2
                ρ[k, 1] = ξ
                ρ[1, k] = conj(ξ)
            end
            _matrix(x, c) .= c.U * ρ * c.U'
        end
        return x
    end

    function _cache(sys::ClusterSystem)
        L = sys.model.L
        return (; s=zeros(3, L), B=zeros(3, L),
                H=[similar(c.H) for c in sys.clusters],
                M=[similar(c.H) for c in sys.clusters])
    end

    # Tr(ρ A) for Hermitian matrices
    function _expect(ρ, A)
        total = 0.0
        @inbounds @simd for k in eachindex(ρ, A)
            total += real(ρ[k]) * real(A[k]) + imag(ρ[k]) * imag(A[k])
        end
        return total
    end

    function _spins!(out, x, sys::ClusterSystem)
        for c in sys.clusters
            ρ = _matrix(x, c)
            for (k, i) in enumerate(c.sites), a in 1:3
                out[a, i] = _expect(ρ, c.S[a, k])
            end
        end
        return out
    end

    # M = ρ H for a matrix H with many zeros. For these small matrices this is much
    # faster than BLAS, whose calls also block each other between threads.
    function _mul_sparse!(M, ρ, H)
        fill!(M, 0)
        @inbounds for j in axes(H, 2), l in axes(H, 1)
            h = H[l, j]
            iszero(h) && continue
            @simd for k in axes(ρ, 1)
                M[k, j] += ρ[k, l] * h
            end
        end
        return M
    end

    # dρ/dt = -i [H_cluster + Σ B_i ⋅ S_i, ρ]
    function _derivative!(dx, x, sys::ClusterSystem, cache)
        _spins!(cache.s, x, sys)
        fill!(cache.B, 0)
        _add_bond_fields!(cache.B, cache.s, sys.hopping, sys.zz, sys.dm)
        for (n, c) in enumerate(sys.clusters)
            H, M = cache.H[n], cache.M[n]
            copyto!(H, c.H)
            for (k, i) in enumerate(c.sites), a in 1:3
                b = cache.B[a, i]
                iszero(b) || (H .+= b .* c.S[a, k])
            end
            # H and ρ are Hermitian, so Hρ = (ρH)'
            _mul_sparse!(M, _matrix(x, c), H)
            _matrix(dx, c) .= -im .* (M' .- M)
        end
        return dx
    end

    function _add_correlations!(C, x, spins, sys::ClusterSystem)
        for a in sys.clusters, b in sys.clusters
            if a !== b
                for j in b.sites, i in a.sites
                    C[i, j] += spins[3, i] * spins[3, j]
                end
                continue
            end
            ρ = _matrix(x, a)
            for (l, j) in enumerate(a.sites), (k, i) in enumerate(a.sites)
                C[i, j] += i == j ? 0.25 : _expect(ρ, a.S[3, k] * a.S[3, l])
            end
        end
    end

    # All ⟨Sᵃᵢ Sᵇⱼ⟩ of two different spins, with indices [a, i, b, j]
    function _add_pair_correlations!(P, x, spins, ::Union{SpinSystem,Nothing})
        @inbounds for j in axes(P, 4), b in 1:3, i in axes(P, 2), a in 1:3
            i == j || (P[a, i, b, j] += spins[a, i] * spins[b, j])
        end
    end

    function _add_pair_correlations!(P, x, spins, sys::ClusterSystem)
        _add_pair_correlations!(P, nothing, spins, nothing)
        # Inside a cluster, replace the product by the correlation
        for c in sys.clusters, (l, j) in enumerate(c.sites), (k, i) in enumerate(c.sites)
            k < l || continue
            ρ = _matrix(x, c)
            for b in 1:3, a in 1:3
                C = _expect(ρ, c.S[a, k] * c.S[b, l]) - spins[a, i] * spins[b, j]
                P[a, i, b, j] += C
                P[b, j, a, i] += C
            end
        end
    end

    # Rényi-2 entropy -log Tr ρ² of every pair of spins, and of single spins on the diagonal
    function _pair_entropies(P, spins)
        return map(CartesianIndices((axes(P, 2), axes(P, 4), axes(P, 5)))) do index
            i, j, t = Tuple(index)
            one(k) = 4 * sum(abs2, view(spins, :, k, t))
            i == j && return -log((1 + one(i)) / 2)
            return -log((1 + one(i) + one(j) + 16 * sum(abs2, view(P, :, i, :, j, t))) / 4)
        end
    end

    # --------------------------------------------------
    # Integration and averaging
    # --------------------------------------------------

    # Upper bound on the field that the bonds exert on each spin
    function _bond_rates(L, hopping, zz, dm)
        rate = zeros(L)
        for (i, j, J) in hopping
            rate[i] += 2 * abs(J)
            rate[j] += 2 * abs(J)
        end
        for (i, j, Jz) in zz
            rate[i] += abs(Jz)
            rate[j] += abs(Jz)
        end
        for (i, j, D) in dm
            rate[i] += abs(D)
            rate[j] += abs(D)
        end
        return rate
    end

    # Largest frequency in the motion of a spin, or of a cluster of spins
    function _max_frequency(sys::SpinSystem)
        m = sys.model
        return maximum(hypot.(m.onsite_field, m.transverse_field) .+
                       _bond_rates(m.L, m.hopping_list, m.zz_list, m.dm_list))
    end

    function _max_frequency(sys::ClusterSystem)
        rate = _bond_rates(sys.model.L, sys.hopping, sys.zz, sys.dm)
        return maximum(sys.clusters) do c
            E = eigvals(Hermitian(c.H))
            E[end] - E[1] + sum(rate[c.sites])
        end
    end

    function _rk4_step!(x, h, sys, cache, k1, k2, k3, k4, y)
        _derivative!(k1, x, sys, cache)
        @. y = x + h / 2 * k1
        _derivative!(k2, y, sys, cache)
        @. y = x + h / 2 * k2
        _derivative!(k3, y, sys, cache)
        @. y = x + h * k3
        _derivative!(k4, y, sys, cache)
        @. x += h / 6 * (k1 + 2k2 + 2k3 + k4)
        return x
    end

    # Call f(k, x) with the state at times[k], starting from x at time zero.
    function _trajectory!(f, x, times, dt, sys, cache, work)
        t_old = 0.0
        for (k, t) in enumerate(times)
            steps = ceil(Int, abs(t - t_old) / dt)
            for _ in 1:steps
                _rk4_step!(x, (t - t_old) / steps, sys, cache, work...)
            end
            f(k, x)
            t_old = t
        end
    end

    const CHUNK = 32

    function _run(sys, times; samples, sampling, rng, dt, correlations, pair_entropy)
        samples >= 1 || throw(ArgumentError("samples must be at least 1"))
        if dt === nothing
            dt = 0.1 / max(_max_frequency(sys), 1e-12)
        end
        dt > 0 || throw(ArgumentError("dt must be positive"))
        sampling in (:discrete, :gaussian) ||
            throw(ArgumentError("sampling must be :discrete or :gaussian"))
        L, T = sys.model.L, length(times)
        ts = Float64.(times)

        total = zeros(3, L, T)
        squares = zeros(3, L, T)
        C = correlations ? zeros(L, L, T) : nothing
        P = pair_entropy ? zeros(3, L, 3, L, T) : nothing
        guard = ReentrantLock()

        # One seed per chunk, so that results do not depend on the number of threads
        seeds = rand(rng, UInt64, cld(samples, CHUNK))
        Threads.@threads for chunk in eachindex(seeds)
            chunk_rng = Xoshiro(seeds[chunk])
            sum1, sum2 = zero(total), zero(squares)
            sumC = correlations ? zeros(L, L, T) : nothing
            sumP = pair_entropy ? zero(P) : nothing
            spins = zeros(3, L)
            cache = _cache(sys)
            work = nothing
            for _ in 1:min(CHUNK, samples - (chunk - 1) * CHUNK)
                x = _sample(sys, chunk_rng, sampling)
                if work === nothing
                    work = ntuple(_ -> similar(x), 5)
                end
                _trajectory!(x, ts, dt, sys, cache, work) do k, x
                    _spins!(spins, x, sys)
                    @views sum1[:, :, k] .+= spins
                    @views sum2[:, :, k] .+= abs2.(spins)
                    correlations && _add_correlations!(view(sumC, :, :, k), x, spins, sys)
                    pair_entropy && _add_pair_correlations!(
                        view(sumP, :, :, :, :, k), x, spins, sys)
                end
            end
            lock(guard) do
                total .+= sum1
                squares .+= sum2
                correlations && (C .+= sumC)
                pair_entropy && (P .+= sumP)
            end
        end

        total ./= samples
        error = @. sqrt(max(squares / samples - total^2, 0) / max(samples - 1, 1))
        samples == 1 && fill!(error, NaN)
        correlations && (C ./= samples)
        entropy = pair_entropy ? _pair_entropies(P ./ samples, total) : nothing
        return (; times=ts, spins=total, error, correlations=C, pair_entropy=entropy)
    end


    """
        dtwa(model, initial, times; samples=1000, sampling=:discrete,
             correlations=false, pair_entropy=false, rng=Random.default_rng(), dt=nothing)

    Semiclassical time evolution of a product state with the discrete truncated Wigner
    approximation.

    The cost grows with the number of bonds and not with the Hilbert space, so models
    with thousands of spins, any geometry and long-range couplings are possible; build
    them with `basis=false`. The method is an approximation: it is accurate at short
    times and for spins with many neighbours, and can fail at long times.

    # Arguments
    - `initial`: the initial product state, either a vector of `Bool` (`true` for up), or
      a 3 × L matrix whose columns are the directions of the spins.
    - `times`: times at which to record the result; the evolution starts at time zero.
    - `samples`: number of random initial conditions.
    - `sampling`: `:discrete`, or `:gaussian` for the ordinary truncated Wigner
      approximation.
    - `correlations`: whether to compute `⟨Sᶻᵢ Sᶻⱼ⟩`.
    - `pair_entropy`: whether to compute the Rényi-2 entropy of every pair of spins. It is
      a nonlinear function of the averages, so few samples make it slightly too small.
    - `dt`: largest integration step; chosen from the couplings by default.

    # Returns
    A named tuple with
    - `times`,
    - `spins`: `⟨Sᵃᵢ(t)⟩` as an array with indices `[a, i, t]`, where `a = 1, 2, 3` is
      x, y, z,
    - `error`: statistical standard error of `spins`. It does not include the error of
      the approximation itself.
    - `correlations`: `⟨Sᶻᵢ(t) Sᶻⱼ(t)⟩` with indices `[i, j, t]`, or `nothing`.
    - `pair_entropy`: `-log Tr ρᵢⱼ²` with indices `[i, j, t]`, or `nothing`. The diagonal
      holds the entropy of single spins.

    # Example
    ```julia
    model = XXZChain(1000; Jz=0.5, basis=false)
    result = dtwa(model, isodd.(1:1000), 0.0:0.1:5.0)
    result.spins[3, 1, :]       # ⟨Sᶻ⟩ on the first site
    ```
    """
    function dtwa(
        model::SpinModel.Model, initial, times::AbstractVector{<:Real};
        samples::Int=1000, sampling::Symbol=:discrete, correlations::Bool=false,
        pair_entropy::Bool=false, rng::AbstractRNG=Random.default_rng(),
        dt::Union{Nothing,Real}=nothing,
    )
        sys = SpinSystem(model, _directions(model, initial))
        return _run(sys, times; samples, sampling, rng, dt, correlations, pair_entropy)
    end


    """
        ctwa(model, initial, times; cluster_size=2, clusters=nothing, samples=1000,
             sampling=:discrete, correlations=false, pair_entropy=false,
             rng=Random.default_rng(), dt=nothing)

    Semiclassical time evolution of a product state with the cluster truncated Wigner
    approximation.

    Neighbouring sites `1:cluster_size`, `cluster_size+1:2cluster_size`, … form clusters.
    The dynamics inside a cluster is exact, and only the coupling between clusters is
    treated as in [`dtwa`](@ref). The result becomes exact when one cluster covers the
    whole system, but small clusters are not always better than `dtwa`, and the cost grows at least as
    `4^cluster_size`.

    `clusters` replaces this choice by a list of clusters, each a list of up to 8 sites. In
    a disordered system, clusters should contain the strongest couplings:
    `clusters=rg_clusters(model)` pairs the spins that way, see [`rg_clusters`](@ref).

    See [`dtwa`](@ref) for the other arguments and the returned values. With
    `cluster_size=1` both methods are the same. `sampling=:gaussian` gives the original
    cTWA; the default `:discrete` corresponds to the generalized DTWA.
    """
    function ctwa(
        model::SpinModel.Model, initial, times::AbstractVector{<:Real};
        cluster_size::Int=2, clusters=nothing, samples::Int=1000,
        sampling::Symbol=:discrete, correlations::Bool=false, pair_entropy::Bool=false,
        rng::AbstractRNG=Random.default_rng(), dt::Union{Nothing,Real}=nothing,
    )
        sys = ClusterSystem(model, _directions(model, initial),
                            _cluster_sites(model, cluster_size, clusters))
        return _run(sys, times; samples, sampling, rng, dt, correlations, pair_entropy)
    end


    # --------------------------------------------------
    # S(q, ω) at infinite temperature
    # --------------------------------------------------

    # Sample the state in which all configurations are equally likely. Every operator of a
    # spin or cluster then has the variance that it has in quantum mechanics.
    function _sample_infinite_temperature(sys::SpinSystem, rng, sampling)
        return [_noise(rng, sampling) / 2 for _ in 1:3, _ in 1:sys.model.L]
    end

    function _sample_infinite_temperature(sys::ClusterSystem, rng, sampling)
        x = Vector{ComplexF64}(undef, last(sys.clusters[end].range))
        for c in sys.clusters
            D = size(c.H, 1)
            ρ = zeros(ComplexF64, D, D)
            if sampling === :discrete
                # A random basis state |m⟩ and the fluctuations around it, as in _sample
                m = rand(rng, 1:D)
                for k in 1:D
                    ξ = (_noise(rng, sampling) + im * _noise(rng, sampling)) / 2
                    ρ[k, m] = ξ
                    ρ[m, k] = conj(ξ)
                end
                ρ[m, m] = 1
            else
                for l in 1:D
                    ρ[l, l] = randn(rng) / sqrt(D)
                    for k in (l + 1):D
                        ρ[k, l] = randn(rng, ComplexF64) / sqrt(D)
                        ρ[l, k] = conj(ρ[k, l])
                    end
                end
            end
            _matrix(x, c) .= ρ
        end
        return x
    end

    # Values of O_q = L^(-1/2) Σ_r exp(iq⋅r) O_r for the operator O of each component
    function _spin_waves!(Oq, spins, phases, component)
        fill!(Oq, 0)
        @inbounds for iq in axes(phases, 2)
            total = 0.0im
            for r in axes(phases, 1)
                O = component === :zz ? complex(spins[3, r]) :
                    component === :pm ? complex(spins[1, r], -spins[2, r]) :
                                        complex(spins[1, r], spins[2, r])
                total += phases[r, iq] * O
            end
            Oq[iq] = total
        end
        return Oq
    end

    function wigner_sqw(
        model::SpinModel.Model, q_list::AbstractVector, ω_range::Vector{Float64};
        cluster_size::Int=1, clusters=nothing, component::Symbol=:zz, eta::Real=0.1,
        samples::Int=1000, sampling::Symbol=:discrete, rng::AbstractRNG=Random.default_rng(),
        dt::Union{Nothing,Real}=nothing,
    )
        model.nup === nothing || throw(ArgumentError(
            "DTWA and cTWA average over all magnetizations; build the model without `nup`"
        ))
        component in (:zz, :pm, :mp) || throw(ArgumentError(
            "unsupported component: $component; expected :zz, :pm or :mp"
        ))
        eta > 0 || throw(ArgumentError("eta must be positive"))
        samples >= 1 || throw(ArgumentError("samples must be at least 1"))
        sampling in (:discrete, :gaussian) ||
            throw(ArgumentError("sampling must be :discrete or :gaussian"))
        cluster_sites = _cluster_sites(model, cluster_size, clusters)
        q_list = SpinModel.momentum_list(model, q_list)

        directions = _directions(model, trues(model.L))
        sys = all(==(1) ∘ length, cluster_sites) ? SpinSystem(model, directions) :
              ClusterSystem(model, directions, cluster_sites)
        Ω = _max_frequency(sys)
        step = dt === nothing ? 0.1 / max(Ω, 1e-12) : dt
        step > 0 || throw(ArgumentError("dt must be positive"))

        # S(q, ω) = ∫ dt/2π exp(iωt - (ηt)²/2) ⟨O_q†(t) O_q⟩, as in Typicality.typicality_sqw
        τ = 2π / (Ω + maximum(abs, ω_range; init=0.0) + 7 * eta)
        times = τ .* (0:ceil(Int, 5 / (eta * τ)))
        phases = reduce(hcat, [SpinModel.phase_factors(model, q) for q in q_list]) ./
                 sqrt(model.L)

        C = zeros(ComplexF64, length(q_list), length(times))
        guard = ReentrantLock()
        # One seed per chunk, so that results do not depend on the number of threads
        seeds = rand(rng, UInt64, cld(samples, CHUNK))
        Threads.@threads for chunk in eachindex(seeds)
            chunk_rng = Xoshiro(seeds[chunk])
            sumC = zero(C)
            spins = zeros(3, model.L)
            O0, Ot = (zeros(ComplexF64, length(q_list)) for _ in 1:2)
            cache = _cache(sys)
            for _ in 1:min(CHUNK, samples - (chunk - 1) * CHUNK)
                x = _sample_infinite_temperature(sys, chunk_rng, sampling)
                work = ntuple(_ -> similar(x), 5)
                _spin_waves!(O0, _spins!(spins, x, sys), phases, component)
                _trajectory!(x, times, step, sys, cache, work) do k, x
                    _spin_waves!(Ot, _spins!(spins, x, sys), phases, component)
                    @views @. sumC[:, k] += conj(Ot) * O0
                end
            end
            lock(() -> C .+= sumC, guard)
        end
        C ./= samples

        # C(-t) = conj(C(t)), so positive times suffice.
        transform = [(k == 1 ? 1 : 2) * τ / 2π * exp(-(eta * t)^2 / 2) * cis(ω * t)
                     for (k, t) in enumerate(times), ω in ω_range]
        return real.(C * transform)
    end

end # module
