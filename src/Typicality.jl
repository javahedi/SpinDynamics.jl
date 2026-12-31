module Typicality

    # Thermal equilibrium from quantum typicality. For a random vector |r⟩ and
    # |ψ_β⟩ = exp(-βH/2)|r⟩,
    #
    #     ⟨A⟩_β ≈ Σ_r ⟨ψ_β|A|ψ_β⟩ / Σ_r ⟨ψ_β|ψ_β⟩,
    #
    # which becomes exact when r runs over a complete basis.

    using LinearAlgebra
    using Random
    using ..SpinModel
    using ..Hamiltonian
    using ..Hamiltonian: excitation_operator
    using ..Lanczos
    using ..TimeEvolution: krylov_time_evolve
    using ..TimeEvolution.Krylov: _krylov_evolve!

    export thermal_state, thermal_average, thermal_correlation


    # Return exp(-βH/2)|r⟩ at unit norm, and the logarithm of its squared norm.
    function _cool(model, β::Float64, r; kry_m::Int, tol::Float64)
        ψ = Vector{ComplexF64}(r)
        n = length(ψ)
        V = [Vector{ComplexF64}(undef, n) for _ in 1:min(kry_m, n)]
        w = similar(ψ)
        lognorm = _krylov_evolve!(
            ψ, β / 2, apply_H!, model, V, w;
            m=kry_m, tol=tol, max_steps=100_000, imaginary=true,
        )
        return ψ, 2 * lognorm
    end

    function _check(model, β::Float64)
        SpinModel.require_basis(model)
        isfinite(β) || throw(ArgumentError("β must be finite"))
        return nothing
    end

    function _random_vectors(model, samples::Int, rng::AbstractRNG)
        samples >= 1 || throw(ArgumentError("samples must be at least 1"))
        return (randn(rng, ComplexF64, length(model.states)) for _ in 1:samples)
    end

    # Weighted mean of f(ψ_β) over the starting vectors, with a jackknife error.
    function _average(f, model, β::Float64, starts; kry_m::Int, tol::Float64)
        _check(model, β)
        values = Any[]
        logweights = Float64[]
        for r in starts
            ψ, logweight = _cool(model, β, r; kry_m, tol)
            push!(values, f(ψ))
            push!(logweights, logweight)
        end
        return _combine(values, logweights)
    end

    function _combine(values, logweights)
        p = exp.(logweights .- maximum(logweights))
        p ./= sum(p)
        value = sum(p .* values)

        n = length(p)
        n == 1 && return (; value, error=map(_ -> NaN, value))
        # Leaving out sample k changes the mean by p[k] / (1 - p[k]) * (value - x_k).
        variance = sum(1:n) do k
            shift = p[k] / max(1 - p[k], eps()) .* (value .- values[k])
            abs2.(shift)
        end
        return (; value, error=sqrt.((n - 1) / n .* variance))
    end


    """
        thermal_state(model, β; rng=Random.default_rng(), kry_m=30, tol=1e-10)

    Return a normalized random state that is typical of thermal equilibrium at inverse
    temperature `β`: `exp(-βH/2)` applied to a random vector.

    Expectation values in this state approximate thermal averages. The error decreases
    with the number of thermally accessible states, so it is small for large systems at
    high temperature. Use [`thermal_average`](@ref) to average over several states.
    """
    function thermal_state(
        model::SpinModel.Model, β::Real;
        rng::AbstractRNG=Random.default_rng(), kry_m::Int=30, tol::Float64=1e-10,
    )
        _check(model, Float64(β))
        r = first(_random_vectors(model, 1, rng))
        return first(_cool(model, Float64(β), r; kry_m, tol))
    end


    """
        thermal_average(f, model, β; samples=10, rng=Random.default_rng(),
                        kry_m=30, tol=1e-10)

    Return the thermal average of an observable at inverse temperature `β` as a named
    tuple `(; value, error)`.

    `f(ψ, model)` must return the expectation value of the observable in the normalized
    state `ψ`, as a number or an array. For example, `magnetization_per_site` can be
    used directly:

    ```julia
    m = thermal_average(magnetization_per_site, model, 2.0; samples=20)
    m.value, m.error
    ```

    `f` must be linear in the density matrix. This holds for expectation values, but not
    for connected correlations or the entanglement entropy.

    `error` is the statistical standard error, estimated from the spread between the
    `samples` random states; it is `NaN` for a single sample. If the model has a fixed
    `nup`, the average runs over that sector only.
    """
    function thermal_average(
        f, model::SpinModel.Model, β::Real;
        samples::Int=10, rng::AbstractRNG=Random.default_rng(),
        kry_m::Int=30, tol::Float64=1e-10,
    )
        starts = _random_vectors(model, samples, rng)
        return _average(ψ -> f(ψ, model), model, Float64(β), starts; kry_m, tol)
    end


    # Orthonormal Lanczos vectors that start with r/|r|, and the tridiagonal matrix. All
    # vectors are kept orthogonal explicitly.
    function _krylov_basis(model, r, m)
        V = [r ./ norm(r)]
        a, b = Float64[], Float64[]
        while true
            w = apply_H!(similar(V[1]), V[end], model)
            push!(a, real(dot(V[end], w)))
            length(V) == m && break
            for _ in 1:2, v in V
                axpy!(-dot(v, w), v, w)
            end
            scale = norm(w)
            scale <= 1e-10 * max(1, maximum(abs, a)) && break
            push!(b, scale)
            push!(V, rdiv!(w, scale))
        end
        return V, SymTridiagonal(a, b)
    end

    """
        thermal_average(f, model, βs::AbstractVector; samples=10,
                        rng=Random.default_rng(), lanc_m=100)

    Return the thermal average at every inverse temperature in `βs`. `value` and `error` are
    vectors with one element per temperature.

    This is the low-temperature Lanczos method: the same `lanc_m` Lanczos vectors give
    `exp(-βH/2)|r⟩` for all temperatures, so a long list costs little more than one
    temperature, apart from the calls of `f`. All `lanc_m` vectors are in memory. Compare
    two values of `lanc_m` to check the convergence, which is slowest at low temperature.
    """
    function thermal_average(
        f, model::SpinModel.Model, βs::AbstractVector{<:Real};
        samples::Int=10, rng::AbstractRNG=Random.default_rng(), lanc_m::Int=100,
    )
        lanc_m >= 1 || throw(ArgumentError("lanc_m must be at least 1"))
        foreach(β -> _check(model, Float64(β)), βs)
        values = [Any[] for _ in βs]
        logweights = [Float64[] for _ in βs]
        for r in _random_vectors(model, samples, rng)
            V, T = _krylov_basis(model, r, min(lanc_m, length(r)))
            F = eigen(T)
            for (i, β) in enumerate(βs)
                E0 = β >= 0 ? F.values[1] : F.values[end]
                c = F.vectors * (exp.(-β / 2 .* (F.values .- E0)) .* F.vectors[1, :])
                weight = norm(c)
                ψ = zero(r)
                for (ck, v) in zip(c, V)
                    axpy!(ck / weight, v, ψ)
                end
                push!(values[i], f(ψ, model))
                push!(logweights[i], 2 * log(weight * norm(r)) - β * E0)
            end
        end
        averages = map(_combine, values, logweights)
        return (; value=[a.value for a in averages], error=[a.error for a in averages])
    end


    # Evolve a vector without changing its norm.
    function _evolve(model, ϕ, dt; kry_m, tol)
        scale = norm(ϕ)
        (iszero(scale) || iszero(dt)) && return ϕ
        return scale .* krylov_time_evolve(ϕ, dt, apply_H!, model; kry_m, tol)
    end

    # ⟨ψ|A(t)B|ψ⟩ at each time
    function _correlation(model, ψ, A, B, times; kry_m, tol)
        ϕ = ComplexF64.(B(ψ, model))
        χ = ψ
        result = Vector{ComplexF64}(undef, length(times))
        t_old = 0.0
        for (i, t) in enumerate(times)
            χ = _evolve(model, χ, t - t_old; kry_m, tol)
            ϕ = _evolve(model, ϕ, t - t_old; kry_m, tol)
            result[i] = dot(χ, A(ϕ, model))
            t_old = t
        end
        return result
    end


    """
        thermal_correlation(model, β, A, B, times; samples=1,
                            rng=Random.default_rng(), kry_m=30, tol=1e-10)

    Return the thermal correlation function `⟨A(t) B⟩` at inverse temperature `β` for
    each `t` in `times`, as a named tuple `(; value, error)`.

    `A` and `B` are functions `(ψ, model) -> Aψ`, such as those returned by
    [`create_spin_operator`](@ref). See [`thermal_average`](@ref) for the keywords.

    ```julia
    Sz = create_spin_operator(5, :z)
    C = thermal_correlation(model, 0.5, Sz, Sz, 0.0:0.1:10.0; samples=10)
    ```
    """
    function thermal_correlation(
        model::SpinModel.Model, β::Real, A, B, times::AbstractVector{<:Real};
        samples::Int=1, rng::AbstractRNG=Random.default_rng(),
        kry_m::Int=30, tol::Float64=1e-10,
    )
        starts = _random_vectors(model, samples, rng)
        ts = Float64.(times)
        return _average(model, Float64(β), starts; kry_m, tol) do ψ
            _correlation(model, ψ, A, B, ts; kry_m, tol)
        end
    end


    function typicality_sqw(
        model::SpinModel.Model, β::Float64,
        q_list::AbstractVector, ω_range::Vector{Float64};
        eta::Real=0.1, samples::Int=1, rng::AbstractRNG=Random.default_rng(),
        kry_m::Int=30, tol::Float64=1e-10,
        starts=_random_vectors(model, samples, rng), component::Symbol=:zz,
    )
        eta > 0 || throw(ArgumentError("eta must be positive"))
        _check(model, β)
        q_list = SpinModel.momentum_list(model, q_list)
        excite, target = excitation_operator(model, component)
        target === nothing && return zeros(length(q_list), length(ω_range))

        # S(q, ω) = ∫ dt/2π exp(iωt - (ηt)²/2) ⟨S_q†(t) S_q⟩, as a sum over time steps.
        # The sum repeats the spectrum with period 2π/dt, which must be long enough to
        # keep the copies away from the requested frequencies.
        bounds = [estimate_energy_bounds(apply_H!, m) for m in unique(objectid, (model, target))]
        Emin, Emax = minimum(first, bounds), maximum(last, bounds)
        span = 1.05 * (Emax - Emin) + maximum(abs, ω_range; init=0.0) + 7 * eta
        dt = 2π / span
        times = dt .* (0:ceil(Int, 7 / (eta * dt)))
        window = [(k == 1 ? 1 : 2) * dt / 2π * exp(-(eta * t)^2 / 2)
                  for (k, t) in enumerate(times)]
        # C(-t) = conj(C(t)), so positive times suffice.
        transform = [w * cis(ω * t) for ω in ω_range, (w, t) in zip(window, times)]

        average = _average(model, β, starts; kry_m, tol) do ψ
            S = zeros(Float64, length(q_list), length(ω_range))
            ϕ = [excite(ψ, q) for q in q_list]
            χ = ψ
            for k in eachindex(times)
                if k > 1
                    χ = _evolve(model, χ, dt; kry_m, tol)
                    ϕ = [_evolve(target, ϕq, dt; kry_m, tol) for ϕq in ϕ]
                end
                for (iq, q) in enumerate(q_list)
                    # S_q χ = Σ_r exp(iqr) S_r χ, so ⟨S_q χ|ϕ⟩ = ⟨χ|S_q† ϕ⟩
                    C = dot(excite(χ, q), ϕ[iq])
                    @. S[iq, :] += real(transform[:, k] * C)
                end
            end
            S
        end
        return average.value
    end

end # module
