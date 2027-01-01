module Lanczos


    using LinearAlgebra
    using Random
    using ..SpinModel
    using ..Hamiltonian


    export lanczos_extremal, lanczos_groundstate, 
            lanczos_tridiag, estimate_energy_bounds
     """
        lanczos_extremal(applyH!,  model; m=80, tol=1e-12)

    Compute extremal eigenvalues using Lanczos algorithm.

    Arguments:
    - applyH! : Hamiltonian application function
    - model :   SpinModel.Model instance
    - m : number of Lanczos iterations

    - tol : tolerance for breakdown detection

    Returns:
    - (Emin, Emax) : minimum and maximum eigenvalues
    """
    function lanczos_extremal(
            applyH!,
            model::SpinModel.AbstractModel;
            lanc_m::Int=100,
            tol::Float64=1e-12,
            rng::AbstractRNG=Random.default_rng(),
        ) 

        N =  SpinModel.dimension(model)  # Hilber dim
        m = min(lanc_m, N)

        # Initialize random starting vector
        ψ0 = randn(rng, ComplexF64, N)  # complex random vector
        ψ0 ./= norm(ψ0)

        α = zeros(Float64, m)
        β = zeros(Float64, m-1)

        v_prev = copy(ψ0)
        w = similar(ψ0)
        v_curr = similar(ψ0)

        for j in 1:m
            # Apply Hamiltonian
            applyH!(w, v_prev, model)
         

            # α[j] = <v_prev|H|v_prev>
            α[j] = real(dot(v_prev, w))

            # Orthogonalize
            if j == 1
                @. w -= α[j] * v_prev
            else
                @. w -= α[j] * v_prev + β[j-1] * v_curr
            end

            if j < m
                β[j] = norm(w)
                if β[j] < tol
                    α = α[1:j]
                    β = β[1:j-1]
                    break
                end
                v_curr, v_prev = v_prev, w / β[j]
            end
        end

        actual_m = length(α)
        if actual_m < m
            β = β[1:actual_m-1]
        end

        TR = SymTridiagonal(α, β)
        #evals = eigen(TR).values
        evals = eigvals(TR)
        return minimum(evals), maximum(evals)
    end


    # w ← Hv - β w, which saves the third vector of the Lanczos recursion if `applyH!`
    # can accumulate.
    _recursion!(w, applyH!::typeof(apply_H!), v, model, β) = applyH!(w, v, model; β=-β)
    function _recursion!(w, applyH!, v, model, β)
        old = copy(w)
        applyH!(w, v, model)
        axpy!(-β, old, w)
        return w
    end

    # Some LAPACK versions, such as the one in Julia 1.10.14, return the wrong eigenvalue of a
    # 2 × 2 matrix if only the lowest one is requested, or both in the wrong order.
    function _lowest_eigenpair(α, β)
        T = SymTridiagonal(α, β)
        values, vectors = length(α) == 2 ? eigen(T) : eigen(T, 1:1)
        E, k = findmin(values)
        return E, vectors[:, k]
    end

    # Real part of ⟨v|w⟩. Sums of many single-precision numbers need double precision.
    _dot(v::AbstractVector{T}, w::AbstractVector{T}) where T<:Union{Float64,ComplexF64} =
        real(dot(v, w))
    function _dot(v::AbstractVector, w::AbstractVector)
        chunks = collect(Iterators.partition(eachindex(v, w), 1 << 20))
        sums = zeros(length(chunks))
        Threads.@threads for c in eachindex(chunks)
            sum = 0.0
            @inbounds @simd for i in chunks[c]
                sum += Float64(real(v[i])) * real(w[i]) + Float64(imag(v[i])) * imag(w[i])
            end
            sums[c] = sum
        end
        return sum(sums)
    end

    function _start!(v, model, start, seed)
        if isnothing(start)
            randn!(Xoshiro(seed), v)
        else
            SpinModel.fill_state!(v, model, start)
        end
        v ./= sqrt(_dot(v, v))
        return v
    end

    """
        lanczos_groundstate(applyH!, model; lanc_m=100, tol=1e-12, vector=true,
                            precision=Float64, start=nothing, rng=Random.default_rng(),
                            warn=true)

    Return the ground-state energy and the ground state.

    `precision=Float32` halves the memory of the vectors. The energy then has a relative error
    of about `1e-7`.

    `start` can be a function that returns an approximate amplitude `⟨s|ψ⟩` for a basis state
    `s::UInt64`. A good guess saves many steps. By default, the starting vector is random.

    The iteration stops after `lanc_m` steps, or earlier once the estimated residual
    `|Hψ - Eψ|` is below `tol * max(1, |E|)`. If the residual is still large after `lanc_m`
    steps, above about `1e-8 * max(1, |E|)` in double precision, a warning is shown unless
    `warn=false`.

    Only three vectors are in memory. The Lanczos vectors are therefore not stored but
    computed a second time to build the state. With `vector=false`, this second pass is
    skipped, two vectors are enough, and `nothing` is returned in place of the state.
    """
    function lanczos_groundstate(
                applyH!,
                model::SpinModel.AbstractModel;
                lanc_m::Int=100,
                tol::Float64=1e-12,
                vector::Bool=true,
                precision::Type{<:AbstractFloat}=Float64,
                start=nothing,
                rng::AbstractRNG=Random.default_rng(),
                warn::Bool=true,
            )
        lanc_m >= 1 || throw(ArgumentError("lanc_m must be at least 1"))
        N = SpinModel.dimension(model)
        m = min(lanc_m, N)
        α, β = Float64[], Float64[]
        E, y = 0.0, [1.0]
        residual = Inf

        T = SpinModel.scalartype(model) <: Complex ? Complex{precision} : precision
        seed = rand(rng, UInt64)        # to create the same starting vector twice
        v = Vector{T}(undef, N)
        _start!(v, model, start, seed)
        w = zeros(T, N)
        for j in 1:m
            _recursion!(w, applyH!, v, model, j == 1 ? 0.0 : β[j-1])
            push!(α, _dot(v, w))
            axpy!(-α[j], v, w)
            b = sqrt(_dot(w, w))

            E, y = _lowest_eigenpair(α, β)
            residual = b * abs(y[j])
            (j == m || residual <= tol * max(1, abs(E))) && break

            push!(β, b)
            rdiv!(w, b)
            v, w = w, v
        end
        # With m = N steps, the Lanczos vectors span the whole space.
        if warn && m < N && residual > max(tol, sqrt(eps(precision))) * max(1, abs(E))
            @warn "Lanczos has not converged after lanc_m=$m steps: the residual |Hψ - Eψ| " *
                  "is about $(round(residual; sigdigits=2)). Use a larger `lanc_m`."
        end
        vector || return E, nothing

        # The same recursion again, now with known coefficients
        _start!(v, model, start, seed)
        fill!(w, 0)
        ψ = y[1] .* v
        for j in 1:(length(α) - 1)
            _recursion!(w, applyH!, v, model, j == 1 ? 0.0 : β[j-1])
            axpy!(-α[j], v, w)
            rdiv!(w, β[j])
            v, w = w, v
            axpy!(y[j+1], v, ψ)
        end
        return E, normalize!(ψ)
    end


     # Lanczos tridiagonalization (real symmetric) starting from v = phi.
    # Returns α (length m), β (length m-1), norm_phi.
    """
        lanczos_tridiag(applyH!, model, v; m=200, tol=1e-14)

    Lanczos tridiagonalization of H with starting vector v (not normalized).
    - applyH!(out, ψ, model) must write H*ψ into out
    - v: starting vector, complex if H is
    Returns (α, β, norm_v). Only two vectors besides `v` are in memory.
    """
    function lanczos_tridiag(applyH!, model::SpinModel.AbstractModel, 
                            v::AbstractVector{<:Number};
                            lanc_m::Int=100, tol::Float64=1e-12)

        m = min(lanc_m, length(v))
        normv = norm(v)
        if normv == 0
            error("starting vector has zero norm")
        end

        α, β = Float64[], Float64[]
        current = v ./ normv
        w = zero(current)               # also holds the previous vector
        for j in 1:m
            _recursion!(w, applyH!, current, model, j == 1 ? 0.0 : β[j-1])
            push!(α, real(dot(current, w)))
            j == m && break

            axpy!(-α[j], current, w)
            b = norm(w)
            b < tol && break
            push!(β, b)
            rdiv!(w, b)
            current, w = w, current
        end

        return α, β, normv
    end

    
    """
        estimate_energy_bounds(applyH!, N::Int, model::SpinModel.AbstractModel; m=80)

    Estimate the minimum and maximum eigenvalues (Emin, Emax) of the Hamiltonian 
    using Lanczos applied to `ψ0`.
    """
    function estimate_energy_bounds(applyH!, model::SpinModel.AbstractModel;
                                    lanc_m::Int=80)
        # Estimate Emax
        _, Emax    = lanczos_extremal(applyH!, model; lanc_m=lanc_m)
        
        # Define negative Hamiltonian
        function apply_H_neg!(out, ψ, model)
                applyH!(out, ψ, model)
                @. out = -out
                return out
        end

        _, Emax_neg = lanczos_extremal(apply_H_neg!, model; lanc_m=lanc_m)
        Emin = -Emax_neg
        
        return Emin, Emax
    end

    
end # modele