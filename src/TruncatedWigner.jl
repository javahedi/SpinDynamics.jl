module TruncatedWigner

    # Semiclassical spin dynamics. Quantum fluctuations of the initial product state
    # are sampled at random; every sample then follows classical (mean-field) equations
    # of motion, and observables are averaged over the samples.
    #
    # DTWA: J. Schachenmayer, A. Pikovski, A. M. Rey, Phys. Rev. X 5, 011022 (2015)
    # cTWA: J. Wurtz, A. Polkovnikov, D. Sels, arXiv:1804.10217
    # Discrete sampling of larger local spaces: B. Zhu, A. M. Rey, J. Schachenmayer,
    # arXiv:1905.08782

    using LinearAlgebra
    using Random
    using ..SpinModel

    export dtwa, ctwa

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

    # Field B_i = ∂H/∂S_i from the bonds in `hopping` and `zz`
    function _add_bond_fields!(B, s, hopping, zz)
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
        return B
    end

    _cache(sys::SpinSystem) = zeros(3, sys.model.L)

    # Precession: ds/dt = B × s
    function _derivative!(ds, s, sys::SpinSystem, B)
        fill!(B, 0)
        _add_bond_fields!(B, s, sys.model.hopping_list, sys.model.zz_list)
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
        sites::UnitRange{Int}
        range::UnitRange{Int}               # position in the flat vector
        U::Matrix{ComplexF64}               # first column is the initial state
        H::Matrix{ComplexF64}
        S::Matrix{Matrix{ComplexF64}}       # S[a, k]: spin component a of the k-th site
    end

    struct ClusterSystem
        model::SpinModel.Model
        clusters::Vector{Cluster}
        hopping::Vector{Tuple{Int,Int,Float64}}     # bonds between clusters
        zz::Vector{Tuple{Int,Int,Float64}}
    end

    function ClusterSystem(model, directions, cluster_size::Int)
        L = model.L
        of(i) = cld(i, cluster_size)
        clusters = Cluster[]
        offset = 0
        for first in 1:cluster_size:L
            sites = first:min(first + cluster_size - 1, L)
            n = length(sites)
            D = 2^n
            embed(op, k) = kron(Matrix{ComplexF64}(I, 2^(k-1), 2^(k-1)), op,
                                Matrix{ComplexF64}(I, 2^(n-k), 2^(n-k)))
            S = [embed(σ[a] ./ 2, k) for a in 1:3, k in 1:n]
            U = foldl(kron, [_spinors(view(directions, :, i)) for i in sites])

            H = zeros(ComplexF64, D, D)
            at(i) = i - first + 1
            for i in sites
                H .+= model.onsite_field[i] .* S[3, at(i)]
                H .+= model.transverse_field[i] .* S[1, at(i)]
            end
            for (i, j, J) in model.hopping_list
                i in sites && j in sites || continue
                H .+= 2J .* (S[1, at(i)] * S[1, at(j)] .+ S[2, at(i)] * S[2, at(j)])
            end
            for (i, j, Jz) in model.zz_list
                i in sites && j in sites || continue
                H .+= Jz .* (S[3, at(i)] * S[3, at(j)])
            end
            push!(clusters, Cluster(sites, offset+1:offset+D^2, U, H, S))
            offset += D^2
        end
        between(bonds) = filter(b -> of(b[1]) != of(b[2]), bonds)
        return ClusterSystem(model, clusters, between(model.hopping_list),
                             between(model.zz_list))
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
        _add_bond_fields!(cache.B, cache.s, sys.hopping, sys.zz)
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

    # --------------------------------------------------
    # Integration and averaging
    # --------------------------------------------------

    # Upper bound on the field that `hopping` and `zz` bonds exert on each spin
    function _bond_rates(L, hopping, zz)
        rate = zeros(L)
        for (i, j, J) in hopping
            rate[i] += 2 * abs(J)
            rate[j] += 2 * abs(J)
        end
        for (i, j, Jz) in zz
            rate[i] += abs(Jz)
            rate[j] += abs(Jz)
        end
        return rate
    end

    # Largest frequency in the motion of a spin, or of a cluster of spins
    function _max_frequency(sys::SpinSystem)
        m = sys.model
        return maximum(hypot.(m.onsite_field, m.transverse_field) .+
                       _bond_rates(m.L, m.hopping_list, m.zz_list))
    end

    function _max_frequency(sys::ClusterSystem)
        rate = _bond_rates(sys.model.L, sys.hopping, sys.zz)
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

    function _run(sys, times; samples, sampling, rng, dt, correlations)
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
        guard = ReentrantLock()

        # One seed per chunk, so that results do not depend on the number of threads
        seeds = rand(rng, UInt64, cld(samples, CHUNK))
        Threads.@threads for chunk in eachindex(seeds)
            chunk_rng = Xoshiro(seeds[chunk])
            sum1, sum2 = zero(total), zero(squares)
            sumC = correlations ? zeros(L, L, T) : nothing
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
                end
            end
            lock(guard) do
                total .+= sum1
                squares .+= sum2
                correlations && (C .+= sumC)
            end
        end

        total ./= samples
        error = @. sqrt(max(squares / samples - total^2, 0) / max(samples - 1, 1))
        samples == 1 && fill!(error, NaN)
        correlations && (C ./= samples)
        return (; times=ts, spins=total, error, correlations=C)
    end


    """
        dtwa(model, initial, times; samples=1000, sampling=:discrete,
             correlations=false, rng=Random.default_rng(), dt=nothing)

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
    - `dt`: largest integration step; chosen from the couplings by default.

    # Returns
    A named tuple with
    - `times`,
    - `spins`: `⟨Sᵃᵢ(t)⟩` as an array with indices `[a, i, t]`, where `a = 1, 2, 3` is
      x, y, z,
    - `error`: statistical standard error of `spins`. It does not include the error of
      the approximation itself.
    - `correlations`: `⟨Sᶻᵢ(t) Sᶻⱼ(t)⟩` with indices `[i, j, t]`, or `nothing`.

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
        rng::AbstractRNG=Random.default_rng(),
        dt::Union{Nothing,Real}=nothing,
    )
        sys = SpinSystem(model, _directions(model, initial))
        return _run(sys, times; samples, sampling, rng, dt, correlations)
    end


    """
        ctwa(model, initial, times; cluster_size=2, samples=1000, sampling=:discrete,
             correlations=false, rng=Random.default_rng(), dt=nothing)

    Semiclassical time evolution of a product state with the cluster truncated Wigner
    approximation.

    Neighbouring sites `1:cluster_size`, `cluster_size+1:2cluster_size`, … form clusters.
    The dynamics inside a cluster is exact, and only the coupling between clusters is
    treated as in [`dtwa`](@ref). The result becomes exact when one cluster covers the
    whole system, but small clusters are not always better than `dtwa`, and the cost grows at least as
    `4^cluster_size`.

    See [`dtwa`](@ref) for the other arguments and the returned values. With
    `cluster_size=1` both methods are the same. `sampling=:gaussian` gives the original
    cTWA; the default `:discrete` corresponds to the generalized DTWA.
    """
    function ctwa(
        model::SpinModel.Model, initial, times::AbstractVector{<:Real};
        cluster_size::Int=2, samples::Int=1000, sampling::Symbol=:discrete,
        correlations::Bool=false, rng::AbstractRNG=Random.default_rng(),
        dt::Union{Nothing,Real}=nothing,
    )
        1 <= cluster_size <= 8 ||
            throw(ArgumentError("cluster_size must be between 1 and 8"))
        sys = ClusterSystem(model, _directions(model, initial), cluster_size)
        return _run(sys, times; samples, sampling, rng, dt, correlations)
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
        cluster_size::Int=1, component::Symbol=:zz, eta::Real=0.1, samples::Int=1000,
        sampling::Symbol=:discrete, rng::AbstractRNG=Random.default_rng(),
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
        1 <= cluster_size <= 8 ||
            throw(ArgumentError("cluster_size must be between 1 and 8"))
        q_list = SpinModel.momentum_list(model, q_list)

        directions = _directions(model, trues(model.L))
        sys = cluster_size == 1 ? SpinSystem(model, directions) :
                                  ClusterSystem(model, directions, cluster_size)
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
