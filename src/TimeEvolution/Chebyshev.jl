module Chebyshev

    using LinearAlgebra
    using SpecialFunctions: besselj
    using FFTW

    # Import from parent module's submodules
    using ...SpinModel
    using ...Basis
    using ...Hamiltonian
    using ...InitialStates
    using ...Observables
    using ...Lanczos

    export chebyshev_time_evolve, estimate_energy_bounds, 
            run_chebyshev, ChebyshevWorkspace

    # Pre-allocate workspace for Chebyshev evolution to avoid repeated allocations
    mutable struct ChebyshevWorkspace{T<:Number}
        ϕ_prev::Vector{T}
        ϕ_curr::Vector{T}
        ϕ_next::Vector{T}
        ψ_t::Vector{T}
        w::Vector{T}  # workspace for Hamiltonian application
        
        function ChebyshevWorkspace{T}(N::Int) where T<:Number
            ϕ_prev = Vector{T}(undef, N)
            ϕ_curr = Vector{T}(undef, N)
            ϕ_next = Vector{T}(undef, N)
            ψ_t = Vector{T}(undef, N)
            w = Vector{T}(undef, N)
            new(ϕ_prev, ϕ_curr, ϕ_next, ψ_t, w)
        end
    end

    ChebyshevWorkspace(ψ::AbstractVector{T}) where T<:Number = ChebyshevWorkspace{complex(T)}(length(ψ))

    # Smallest number of equal substeps for which the first `n` Chebyshev terms
    # reproduce exp(-ixR) on [-1, 1] with a total truncation error below `tol`.
    function _chebyshev_substeps(R::Float64, n::Int, tol::Float64, max_steps::Int)
        steps = max(1.0, ceil(R / n))
        while steps <= max_steps
            r = R / steps
            # r ≤ n, so the neglected coefficients fall off quickly beyond k = n.
            tail = 2 * sum(k -> abs(besselj(k, r)), n:(n + 30))
            tail <= tol / steps && return Int(steps)
            steps = max(steps + 1, ceil(1.1 * steps))
        end
        throw(ArgumentError(
            "Chebyshev evolution needs more than $max_steps substeps; " *
            "increase cheb_n, tol, or max_steps"
        ))
    end


    """
        chebyshev_time_evolve(ψ0, dt, applyH!, model; cheb_n=100, Ebounds=(-1.0,1.0),
                            workspace=nothing, tol=1e-10, max_steps=100_000)

    Chebyshev time evolution by `dt`, using `cheb_n` Chebyshev terms per substep.

    `dt` can be arbitrarily long: it is split into equal substeps internally so that
    the truncation error of the expansion stays below `tol`.

    Arguments:
    - ψ0 : initial state (real or complex vector)
    - dt : evolution time (Float64)
    - applyH! : function to compute Hψ, with signature `applyH!(out, ψ, model)`
    - model : SpinModel.Model instance

    Keyword args:
    - cheb_n : number of Chebyshev terms per substep (default 100)
    - Ebounds : tuple (E_min, E_max) for rescaling H; must contain the spectrum
    - workspace : optional preallocated complex ChebyshevWorkspace to avoid allocations
    - tol : total truncation error allowed
    - max_steps : throw an `ArgumentError` if more substeps would be needed

    Returns:
    - ψ_t (complex vector) containing the time-evolved state.
    """
    function chebyshev_time_evolve(ψ0::AbstractVector{T}, dt::Float64,
                                applyH!, model::SpinModel.AbstractModel; cheb_n::Int=100,
                                Ebounds::Tuple{Float64,Float64}=(-1.0,1.0),
                                workspace=nothing, tol::Float64=1e-10,
                                max_steps::Int=100_000) where T<:Number
        @assert cheb_n >= 1 "cheb_n must be >= 1"
        tol > 0 || throw(ArgumentError("tol must be positive"))
        isfinite(dt) || throw(ArgumentError("evolution time must be finite"))
        N = length(ψ0)
        E_min, E_max = Ebounds

        # Rescaling constants
        a = (E_max - E_min) / (2 * 0.9999)  # slight widening to avoid edge issues
        b = (E_max + E_min) / 2

        # A spectrum of zero width only contributes a phase.
        iszero(a) && return exp(-im * b * dt) .* ψ0

        steps = _chebyshev_substeps(a * abs(dt), cheb_n, tol, max_steps)
        τ = dt / steps

        # Precompute Chebyshev coefficients (complex), shared by all substeps
        phase_factor = exp(-im * b * τ)
        c = [(k == 0 ? 1 : 2) * (-im)^k * besselj(k, a * τ) * phase_factor
             for k in 0:cheb_n-1]

        # Prepare workspace
        ws = workspace === nothing ? ChebyshevWorkspace(ψ0) : workspace
        @assert length(ws.ϕ_prev) == N "Workspace size mismatch"
        eltype(ws.ψ_t) <: Complex ||
            throw(ArgumentError("workspace must have a complex element type"))

        copyto!(ws.ψ_t, ψ0)

        for _ in 1:steps
            # T₀(Ḣ)ψ = ψ
            copyto!(ws.ϕ_prev, ws.ψ_t)
            @. ws.ψ_t = c[1] * ws.ϕ_prev
            cheb_n == 1 && continue

            # T₁(Ḣ)ψ = Ḣψ
            apply_rescaled_H!(ws.ϕ_curr, ws.ϕ_prev, applyH!, model, a, b)
            @. ws.ψ_t += c[2] * ws.ϕ_curr

            # Recurrence for k = 2 .. n-1
            for k in 2:cheb_n-1
                # ϕ_next := 2 * Ḣ * ϕ_curr - ϕ_prev
                apply_rescaled_H!(ws.ϕ_next, ws.ϕ_curr, applyH!, model, a, b)

                @inbounds for i in eachindex(ws.ϕ_next)
                    ws.ϕ_next[i] = 2 * ws.ϕ_next[i] - ws.ϕ_prev[i]
                    ws.ψ_t[i] += c[k+1] * ws.ϕ_next[i]
                end

                # Rotate buffers
                ws.ϕ_prev, ws.ϕ_curr, ws.ϕ_next = ws.ϕ_curr, ws.ϕ_next, ws.ϕ_prev
            end
        end

        return copy(ws.ψ_t)
    end


    """
        run_chebyshev(L, nup, hopping, h, zz, dt; n=50, lanc_m=80)

    High-level wrapper for Chebyshev time evolution in a magnetization sector.
    """
    function run_chebyshev(model::SpinModel.Model, dt::Float64; 
                                cheb_n::Int=50, lanc_m::Int=80)
        

        ψ0 = domain_wall_state(model)
        # Convert to complex and normalize
        ψ0 = ComplexF64.(ψ0)
        ψ0 ./= norm(ψ0)

        Emin, Emax = estimate_energy_bounds(apply_H!, model; lanc_m=lanc_m)

        # Time evolution
        ψt = chebyshev_time_evolve(ψ0, dt, apply_H!, model, Ebounds=(Emin, Emax), 
                                    cheb_n=cheb_n)
        
        # Observables
        mags = magnetization_per_site(ψt, model)
        Sq = structure_factor_Sq(ψt, model)

        return mags, Sq, (Emin, Emax)
    end

       

end # module Chebyshev