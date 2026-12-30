module Floquet

    # Tools for periodically driven models, H(t + T) = H(t)

    using LinearAlgebra
    using ..SpinModel
    using ..TimeEvolution.Driven: DrivenWorkspace, driven_evolve!, check_state

    export stroboscopic, floquet_operator, floquet_spectrum

    function _check_period(H::SpinModel.DrivenModel, T::Real, t0::Real)
        T > 0 && isfinite(T) || throw(ArgumentError("the period T must be positive"))
        # Irregular points, which don't fall on the jumps of a square-wave drive
        for x in (0.0713, 0.2347, 0.4129, 0.6431, 0.8893)
            f1 = SpinModel.drive_weights(H, t0 + x * T)
            f2 = SpinModel.drive_weights(H, t0 + (x + 1) * T)
            isapprox(f1, f2; rtol=1e-6) || throw(ArgumentError(
                "the drive does not repeat after T = $T"
            ))
        end
        return nothing
    end

    """
        stroboscopic(f, H::DrivenModel, ψ0, T, n; t0=0.0, tol=1e-8, kwargs...)

    Evolve `ψ0` over `n` periods `T` of a periodic drive and return the `n + 1` values of
    `f(ψ, model)` at the times `t0, t0 + T, ..., t0 + n*T`.

    `model` is the instantaneous `H(t0)`, so observables such as
    `magnetization_per_site` can be passed as they are. `tol` is the error of the state at
    the final time. The keywords `dtmax`, `kry_m` and `max_steps` are those of
    `time_evolve`; `max_steps` applies to each period.
    """
    function stroboscopic(f, H::SpinModel.DrivenModel, ψ0::AbstractVector, T::Real, n::Int;
                          t0::Real=0.0, tol::Real=1e-8, dtmax::Real=Inf, kry_m::Int=30,
                          max_steps::Int=100_000)
        n >= 0 || throw(ArgumentError("the number of periods must not be negative"))
        check_state(H, ψ0)
        iszero(norm(ψ0)) && throw(ArgumentError("the initial state is zero"))
        _check_period(H, T, t0)

        ψ = Vector{ComplexF64}(ψ0)
        ψ ./= norm(ψ)
        model = H(t0)
        values = [f(ψ, model)]
        ws = DrivenWorkspace(length(ψ), kry_m)
        opts = (; tol=Float64(tol) / max(n, 1), dtmax=Float64(dtmax), kry_m, max_steps)
        start, stop = Float64(t0), Float64(t0 + T)
        n > 0 && (dt = driven_evolve!(ψ, H, start, stop, ws; opts...))
        for period in 1:n
            period > 1 && (dt = driven_evolve!(ψ, H, start, stop, ws; dt, opts...))
            push!(values, f(ψ, model))
        end
        return values
    end

    """
        floquet_operator(H::DrivenModel, T; t0=0.0, tol=1e-8, kwargs...)

    Return the dense matrix of the evolution over one period, from `t0` to `t0 + T`.

    Every basis state is evolved separately, in parallel over the available threads, so
    this is for small systems. The matrix has `length(H.states)^2` entries. The keywords
    are those of `time_evolve`, and `tol` applies to each column.
    """
    function floquet_operator(H::SpinModel.DrivenModel, T::Real; t0::Real=0.0,
                              tol::Real=1e-8, dtmax::Real=Inf, kry_m::Int=30,
                              max_steps::Int=100_000)
        SpinModel.require_basis(H)
        _check_period(H, T, t0)
        N = length(H.states)
        U = zeros(ComplexF64, N, N)
        opts = (; tol=Float64(tol), dtmax=Float64(dtmax), kry_m, max_steps)
        chunks = Iterators.partition(1:N, cld(N, Threads.nthreads()))
        @sync for columns in chunks
            Threads.@spawn begin
                ws = DrivenWorkspace(N, kry_m)
                ψ = zeros(ComplexF64, N)
                for j in columns
                    fill!(ψ, 0)
                    ψ[j] = 1
                    driven_evolve!(ψ, H, Float64(t0), Float64(t0 + T), ws; opts...)
                    U[:, j] = ψ
                end
            end
        end
        return U
    end

    """
        floquet_spectrum(H::DrivenModel, T; t0=0.0, kwargs...)

    Return `(; quasienergies, states)` for a drive with period `T`.

    The quasienergies `ε` are sorted and lie in `(-π/T, π/T]`. Column `k` of `states` is the
    Floquet state at time `t0`, which one period multiplies by `exp(-im * ε[k] * T)`.

    This diagonalizes the [`floquet_operator`](@ref), whose keywords it accepts, and is
    for small systems.
    """
    function floquet_spectrum(H::SpinModel.DrivenModel, T::Real; kwargs...)
        # The Schur vectors of a unitary matrix are orthonormal eigenvectors, also for
        # degenerate quasienergies.
        F = schur(floquet_operator(H, T; kwargs...))
        quasienergies = [-angle(λ) / T for λ in F.values]
        quasienergies[quasienergies .== -π / T] .= π / T
        order = sortperm(quasienergies)
        return (; quasienergies=quasienergies[order], states=F.vectors[:, order])
    end

end # module
