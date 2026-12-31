module Krylov


    """
    Krylov time-evolution submodule for SpinDynamics.
    Provides Krylov/Lanczos time evolution for both:
    - sector-restricted real vectors (Float64)
    - full Hilbert complex vectors (ComplexF64)
    """

    using LinearAlgebra
    # import sibling modules from parent (SpinDynamics)
    using ...SpinModel
    using ...Basis
    using ...Hamiltonian
    using ...InitialStates
    using ...Observables

    export krylov_time_evolve!, krylov_time_evolve
    export run_krylov, KrylovWorkspace

    # ---------------------------------------------------------
    # Krylov time evolution 
    # ---------------------------------------------------------
    struct KrylovWorkspace
        V::Vector{Vector{ComplexF64}}   # Krylov basis vectors
        α::Vector{ComplexF64}
        β::Vector{ComplexF64}
        w::Vector{ComplexF64}
        e1::Vector{ComplexF64}
    end

    function KrylovWorkspace(n::Int, m::Int)
        V = [zeros(ComplexF64, n) for _ in 1:m]
        α = zeros(ComplexF64, m)
        β = zeros(ComplexF64, m-1)
        w = zeros(ComplexF64, n)
        e1 = zeros(ComplexF64, m)
        return KrylovWorkspace(V, α, β, w, e1)
    end


    # Replace `ψ` by exp(-iHt) ψ, or by exp(-Ht) ψ if `imaginary`, splitting `t`
    # into as many substeps as the Krylov dimension `m` needs to keep the estimated
    # error below `tol`. `V` holds at least `m` work vectors and `w` is one more.
    #
    # In imaginary time ψ is kept at unit norm. The logarithm of the norm it would
    # have had is returned, because the norm itself can overflow.
    function _krylov_evolve!(
        ψ::Vector{ComplexF64}, t::Float64, applyH!, model::SpinModel.AbstractModel,
        V::Vector{Vector{ComplexF64}}, w::Vector{ComplexF64};
        m::Int, tol::Float64, max_steps::Int, imaginary::Bool=false,
    )
        m >= 1 || throw(ArgumentError("kry_m must be at least 1"))
        tol > 0 || throw(ArgumentError("tol must be positive"))
        isfinite(t) || throw(ArgumentError("evolution time must be finite"))

        m = min(m, length(ψ))
        α = zeros(Float64, m)
        β = zeros(Float64, m)
        remaining = abs(t)
        lognorm = imaginary ? log(norm(ψ)) : 0.0
        imaginary && (ψ ./= norm(ψ))
        steps = 0

        while remaining > 0
            steps += 1
            steps <= max_steps || throw(ArgumentError(
                "Krylov evolution needs more than $max_steps substeps; " *
                "increase kry_m, tol, or max_steps"
            ))

            norm0 = norm(ψ)
            @. V[1] = ψ / norm0

            m_eff = m
            exact = false       # Krylov space closed under H
            scale = 0.0
            bound = 1.0         # of leakage(remaining), if the space ends here
            for j in 1:m
                applyH!(w, V[j], model)
                α[j] = real(dot(V[j], w))
                @. w -= α[j] * V[j]
                if j > 1
                    @. w -= β[j-1] * V[j-1]
                end
                β[j] = norm(w)
                scale = max(scale, abs(α[j]), β[j])

                if β[j] <= 1e-13 * scale
                    m_eff = j
                    exact = true
                    break
                end
                # Short steps don't need all m vectors.
                bound *= β[j] * (j == 1 ? 1.0 : remaining / (j - 1))
                if !imaginary && bound <= tol / abs(t)
                    m_eff = j
                    break
                end
                if j < m
                    @. V[j+1] = w / β[j]
                end
            end

            D, Q = eigen(SymTridiagonal(α[1:m_eff], β[1:m_eff-1]))
            weights = Q[1, :]
            # Imaginary time: measure energies from the end that dominates, so that
            # no exponential exceeds one.
            Eref = t > 0 ? D[1] : D[end]
            function coefficients(τ)
                imaginary || return Q * (cis.(-sign(t) * τ .* D) .* weights)
                return Q * (exp.(-sign(t) * τ .* (D .- Eref)) .* weights)
            end
            function leakage(τ)
                y = coefficients(τ)
                return β[m_eff] * abs(y[end]) / (imaginary ? norm(y) : 1.0)
            end

            τ = remaining
            if !exact
                # No m-dimensional Krylov space resolves phases beyond about m,
                # so larger steps are never worth testing.
                radius = (D[end] - D[1]) / 2
                if radius > 0
                    τ = min(τ, m_eff / radius)
                end
                # Leakage out of the Krylov space, as an error per unit time.
                while leakage(τ) > tol / abs(t)
                    τ /= 2
                    τ > abs(t) / (2.0 * max_steps) || throw(ArgumentError(
                        "Krylov evolution needs more than $max_steps substeps; " *
                        "increase kry_m, tol, or max_steps"
                    ))
                end
            end

            y = coefficients(τ)
            fill!(ψ, 0)
            for k in 1:m_eff
                @. ψ += norm0 * y[k] * V[k]
            end
            if imaginary
                norm1 = norm(ψ)
                lognorm += log(norm1) - sign(t) * τ * Eref
                ψ ./= norm1
            end

            remaining = τ == remaining ? 0.0 : remaining - τ
        end

        return lognorm
    end


    """
        krylov_time_evolve!(ψ_out, ψ_in, dt, applyH!, model, ws;
                            kry_m=30, tol=1e-10, max_steps=100_000)

    Advance the state vector `ψ_in` by time `dt` using Krylov–Lanczos time evolution,
    writing the normalized result into `ψ_out`.

    `dt` can be arbitrarily long: it is split into substeps internally so that the
    estimated total error stays below `tol`.

    - `ψ_out`, `ψ_in` are `Vector{ComplexF64}` of length N
    - `applyH!(out, vec, model)` applies H·vec into out
    - `model`: SpinModel.Model
    - `ws`: KrylovWorkspace (preallocated)
    - `kry_m`: Krylov subspace dimension used in each substep
    - `max_steps`: throw an `ArgumentError` if more substeps would be needed
    """
    function krylov_time_evolve!(ψ_out::Vector{ComplexF64},
                                ψ_in::Vector{ComplexF64},
                                dt::Float64,
                                applyH!, model::SpinModel.AbstractModel,
                                ws::KrylovWorkspace;
                                kry_m::Int=30, tol::Float64=1e-10,
                                max_steps::Int=100_000)

        @assert length(ψ_out) == length(ψ_in)
        @assert length(ws.V) ≥ kry_m

        copyto!(ψ_out, ψ_in)
        if iszero(norm(ψ_in))
            return ψ_out
        end

        _krylov_evolve!(ψ_out, dt, applyH!, model, ws.V, ws.w;
                        m=kry_m, tol=tol, max_steps=max_steps)
        ψ_out ./= norm(ψ_out)
        return nothing
    end


    """
        krylov_time_evolve(ψ0, t, applyH!, model;
                           kry_m=30, tol=1e-10, max_steps=100_000)

    Return the normalized state `exp(-iHt) ψ0` using Krylov–Lanczos time evolution.

    `t` can be arbitrarily long: it is split into substeps internally so that the
    estimated total error stays below `tol`. A larger `kry_m` uses more memory but
    allows longer substeps. An `ArgumentError` is thrown if more than `max_steps`
    substeps would be needed.
    """
    function krylov_time_evolve(ψ0::AbstractVector{<:Number}, dt::Float64,
                                applyH!, model::SpinModel.AbstractModel;
                                kry_m::Int=30, tol::Float64=1e-10,
                                max_steps::Int=100_000)
        ψt = Vector{ComplexF64}(ψ0)
        iszero(norm(ψt)) && return ψt

        n = length(ψt)
        V = [Vector{ComplexF64}(undef, n) for _ in 1:min(kry_m, n)]
        w = Vector{ComplexF64}(undef, n)
        _krylov_evolve!(ψt, dt, applyH!, model, V, w;
                        m=kry_m, tol=tol, max_steps=max_steps)
        ψt ./= norm(ψt)
        return ψt
    end


    # ---------------------------------------------------------
    # High-level wrapper: Krylov (sector)
    # ---------------------------------------------------------
    """
    run_krylov(model::SpinModel.AbstractModel; m=30)

    Builds sector basis, domain-wall initial state, runs Krylov evolution and returns observables.
    """
    function run_krylov(model::SpinModel.Model, dt::Float64; kry_m::Int=30)

      
        ψ0 = domain_wall_state(model)

        # Time evolution
        ψt = krylov_time_evolve(ComplexF64.(ψ0), dt, apply_H!, model, kry_m=kry_m)


        # Observables
        mags = magnetization_per_site(ψt, model)
        Sq   = structure_factor_Sq(ψt, model)
        return mags, Sq
    end

    
end # module
