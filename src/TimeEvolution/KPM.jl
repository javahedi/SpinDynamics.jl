module KPM

    # Site-resolved dynamical correlations with the kernel polynomial method (KPM):
    #
    #   S_AB(ω) = ⟨ψ|A† δ(ω - (H - E₀)) B|ψ⟩          kpm_dynamical_correlation
    #   C_ij(ω) = S_AB(ω) for A on site i, B on site j   kpm_correlation_matrix
    #   S(q,ω)  = 1/N Σ_ij exp(-iq(r_i - r_j)) C_ij(ω)   Sqω
    #
    # `dynamical_structure_factor(...; method=:kpm)` gives S(q,ω) directly and is faster.

    using LinearAlgebra
    using ...SpinModel
    using ...Hamiltonian
    using ...Lanczos

    export kpm_dynamical_correlation,
       run_kpm_dynamical,
       kpm_correlation_matrix,
       Sqω


    """
        get_rescaling_params(apply_H!, model::SpinModel.Model; lanc_m=80)

    Estimate the parameters `a`, `b` that map the spectrum of H into [-1, 1] through
    `(H - b) / a`, with a small margin. The extremal eigenvalues are estimated with Lanczos.
    """
    function get_rescaling_params(apply_H!, model::SpinModel.Model; lanc_m::Int=80)
        E_min, E_max = estimate_energy_bounds(apply_H!, model; lanc_m=lanc_m)
        a = (E_max - E_min) / (2 * 0.99)
        b = (E_max + E_min) / 2
        # A spectrum of zero width still needs a finite scale.
        return iszero(a) ? 1.0 : a, b
    end


    # Energy ⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩, from which ω is measured
    function _energy(ψ, applyH!, model)
        Hψ = similar(ψ)
        applyH!(Hψ, ψ, model)
        return real(dot(ψ, Hψ)) / real(dot(ψ, ψ))
    end

    # Spectral function on ω_range from the bare moments
    function _reconstruct(moments, ω_range, a, b, E0)
        damped = moments .* get_jackson_kernel(length(moments))
        return [evaluate_chebyshev_series(damped, (ω + E0 - b) / a, a) for ω in ω_range]
    end


    """
        kpm_dynamical_correlation(ψ, operator_A, operator_B, ω_range, applyH!, model;
                                  n=300, a=nothing, b=nothing)

    Compute the dynamical correlation function
    `S(ω) = ⟨ψ|A† δ(ω - (H - E₀)) B|ψ⟩` with the kernel polynomial method.

    Arguments:
    - `ψ`: normalized eigenstate, usually the ground state; `E₀` is its energy
    - `operator_A`, `operator_B`: functions `(ψ, model) -> Aψ`, such as those returned by
      `create_spin_operator`
    - `ω_range`: excitation energies at which to evaluate `S`
    - `applyH!`: function `applyH!(out, ψ, model)`
    - `n`: number of Chebyshev moments; the energy resolution is about `π a / n`
    - `a`, `b`: rescaling parameters, estimated if not given

    `S(ω)` is real and non-negative if `A` and `B` are the same operator. For different
    operators it can be negative, and it can be complex: the result is a complex vector if
    `ψ` or the operators are complex.
    """
    function kpm_dynamical_correlation(ψ::AbstractVector{<:Number}, operator_A, operator_B,
                                    ω_range::AbstractVector{<:Real},
                                    applyH!, model::SpinModel.Model;
                                    n::Int=300,
                                    a::Union{Nothing,Real}=nothing,
                                    b::Union{Nothing,Real}=nothing)
        if a === nothing || b === nothing
            a, b = get_rescaling_params(applyH!, model)
        end
        E0 = _energy(ψ, applyH!, model)
        χ = operator_A(ψ, model)
        ϕ = operator_B(ψ, model)
        moments = compute_cross_chebyshev_moments([χ], ϕ, n, a, b, applyH!, model)
        return _reconstruct(moments[1, :], ω_range, a, b, E0)
    end


    """
        compute_cross_chebyshev_moments(χs, ϕ, n, a, b, applyH!, model)

    Compute the moments `μ[i, k+1] = ⟨χs[i]|T_k(Ḣ)|ϕ⟩` for `k = 0, …, n-1`, where
    `Ḣ = (H - b) / a`. All vectors `χs` share one Chebyshev recursion.
    """
    function compute_cross_chebyshev_moments(χs, ϕ::AbstractVector, n::Int, a::Real,
                                        b::Real, applyH!, model::SpinModel.Model)
        n >= 2 || throw(ArgumentError("at least two Chebyshev moments are needed"))
        a, b = Float64(a), Float64(b)
        T = promote_type(eltype(ϕ), eltype(first(χs)))
        moments = zeros(T, length(χs), n)
        measure!(k, v) = for (i, χ) in enumerate(χs)
            moments[i, k] = dot(χ, v)
        end

        ϕ_prev = copy(ϕ)
        ϕ_curr = similar(ϕ)
        ϕ_next = similar(ϕ)
        apply_rescaled_H!(ϕ_curr, ϕ_prev, applyH!, model, a, b)
        measure!(1, ϕ_prev)
        measure!(2, ϕ_curr)

        for k in 3:n
            # T_{k}(x) = 2x T_{k-1}(x) - T_{k-2}(x)
            apply_rescaled_H!(ϕ_next, ϕ_curr, applyH!, model, a, b)
            @. ϕ_next = 2 * ϕ_next - ϕ_prev
            measure!(k, ϕ_next)
            ϕ_prev, ϕ_curr, ϕ_next = ϕ_curr, ϕ_next, ϕ_prev
        end

        return moments
    end


    """
        get_jackson_kernel(n)

    Returns the Jackson kernel coefficients gₙ for a given expansion order n.
    """
    function get_jackson_kernel(n::Int)
        g = zeros(Float64, n)
        for k in 0:n-1
            Δ = π / (n+1)
            g[k+1] = ((n - k + 1) * cos(Δ * k) + sin(Δ * k) / tan(Δ)) / (n + 1)
        end
        return g
    end

    """
        evaluate_chebyshev_series(μ_n, x, a)

    Evaluate the KPM series `(μ₀ + 2 Σ_k μ_k T_k(x)) / (π a sqrt(1 - x²))`, a density in
    physical energy units, at the rescaled energy `x`. It is zero for `|x| ≥ 1`.
    """
    function evaluate_chebyshev_series(μ_n::AbstractVector{<:Number}, x::Real, a::Real)
        abs(x) >= 1 && return zero(eltype(μ_n)) / 1.0

        total = μ_n[1] / 1.0
        T_prev, T_curr = 1.0, Float64(x)
        for k in 2:length(μ_n)
            total += 2 * μ_n[k] * T_curr
            T_prev, T_curr = T_curr, 2 * x * T_curr - T_prev
        end
        return total / (π * a * sqrt(1 - x^2))
    end


    """
        kpm_correlation_matrix(ψ, ω_range, applyH!, model;
                               n=300, opA_type_a=:z, opB_type_b=:z)

    Compute `C[i, j, k] = ⟨ψ|A_i† δ(ω_k - (H - E₀)) B_j|ψ⟩` for all pairs of sites, where `A`
    and `B` are spin operators of the given types (see [`create_spin_operator`](@ref)).
    See [`kpm_dynamical_correlation`](@ref) for the other arguments.
    """
    function kpm_correlation_matrix(ψ::AbstractVector{<:Number},
                                    ω_range::AbstractVector{<:Real},
                                    applyH!, model::SpinModel.Model; n::Int=300,
                                    opA_type_a::Symbol=:z, opB_type_b::Symbol=:z)
        L = model.L
        a, b = get_rescaling_params(applyH!, model)
        E0 = _energy(ψ, applyH!, model)
        χs = [create_spin_operator(i, opA_type_a)(ψ, model) for i in 1:L]
        ϕs = [create_spin_operator(j, opB_type_b)(ψ, model) for j in 1:L]

        C = zeros(promote_type(eltype(χs[1]), eltype(ϕs[1])), L, L, length(ω_range))
        for j in 1:L
            moments = compute_cross_chebyshev_moments(χs, ϕs[j], n, a, b, applyH!, model)
            for i in 1:L
                C[i, j, :] .= _reconstruct(moments[i, :], ω_range, a, b, E0)
            end
        end
        return C
    end


    """
        Sqω(C, q, positions)

    Fourier transform the correlation matrix from [`kpm_correlation_matrix`](@ref) to
    `S(q, ω) = 1/N Σ_ij exp(-iq⋅(r_i - r_j)) C_ij(ω)`. In more than one
    dimension, `q` is a vector and `positions` is a matrix with one column per site, such as
    `model.positions`.
    """
    Sqω(C::AbstractArray{<:Number,3}, q::Real, positions::AbstractVector{<:Real}) =
        Sqω(C, [q], reshape(positions, 1, :))

    function Sqω(C::AbstractArray{<:Number,3}, q, positions::AbstractMatrix{<:Real})
        N = size(positions, 2)
        x = positions' * collect(q)
        S = zeros(Float64, size(C, 3))
        for j in 1:N, i in 1:N
            phase = cis(x[j] - x[i])
            @views S .+= real.(phase .* C[i, j, :]) ./ N
        end
        return S
    end


    """
        run_kpm_dynamical(model, ω_range; ψ=nothing, n=300, opA_type_a=:z, opB_type_b=:z)

    Compute the site-resolved correlation matrix of the ground state, or of the eigenstate
    `ψ` if it is given. See [`kpm_correlation_matrix`](@ref).
    """
    function run_kpm_dynamical(model::SpinModel.Model, ω_range::AbstractVector{<:Real};
                                    ψ::Union{Nothing,AbstractVector{<:Number}}=nothing,
                                    opA_type_a::Symbol=:z,
                                    opB_type_b::Symbol=:z,
                                    n::Int=300)
        SpinModel.require_basis(model)
        state = ψ === nothing ? last(lanczos_groundstate(apply_H!, model)) : ψ
        return kpm_correlation_matrix(state, ω_range, apply_H!, model; n=n,
                                    opA_type_a=opA_type_a, opB_type_b=opB_type_b)
    end


end # module KPM
