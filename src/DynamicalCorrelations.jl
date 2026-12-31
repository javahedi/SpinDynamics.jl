module DynamicalCorrelations

    # From correlations in space and time to S(q, ω). How the correlations were computed
    # does not matter here; ext/SpinDynamicsITensorMPSExt.jl does it with TDVP.

    using ..SpinModel

    export SpinCorrelations, spin_correlations


    """
        SpinCorrelations

    Correlation functions in space and time, as returned by [`spin_correlations`](@ref).

    # Fields
    - `values`: `values[j, s, k]` is `⟨Oⱼ†(t) O_c⟩` for site `j`, source `c = sources[s]`
      and `t = times[k]`.
    - `sources`: the sites where the excitation is created at time 0.
    - `times`: evenly spaced times, starting at 0.
    - `component`: `:zz`, `:pm` or `:mp`.
    """
    struct SpinCorrelations
        values::Array{ComplexF64,3}
        sources::Vector{Int}
        times::Vector{Float64}
        component::Symbol
    end


    """
        spin_correlations(model, ψ0; tmax, component=:zz, sources=:center, dt=0.2, kwargs...)

    Compute the correlation functions

        C_jc(t) = ⟨ψ0| Oⱼ†(t) O_c |ψ0⟩

    of an eigenstate `ψ0`, given as an `MPS`, by time evolution with TDVP up to `tmax`.
    Requires `using ITensorMPS`. The result is a [`SpinCorrelations`](@ref).

    The operator `O` is set by `component`, as in `dynamical_structure_factor`.
    `sources` are the sites `c`: a site, a list of sites, `:all`, or `:center` for the
    sites closest to the center. Each source needs its own time evolution; they run in
    parallel if Julia has several threads.

    `dt` is the time step. `maxdim`, `cutoff`, `nsite` and `krylov_expand` have the same
    meaning as in `time_evolve`. With `outputlevel=1`, the progress is printed.
    """
    function spin_correlations end


    # Turn the `sources` keyword into a list of sites.
    function source_sites(model, sources::Symbol)
        sources === :all && return collect(1:model.L)
        sources === :center || throw(ArgumentError(
            "sources must be :center, :all, a site or a list of sites; got :$sources"
        ))
        r = model.positions
        center = sum(r; dims=2) ./ model.L
        distance = vec(sqrt.(sum(abs2, r .- center; dims=1)))
        return findall(<=(minimum(distance) + 1e-8), distance)
    end
    source_sites(model, source::Integer) = source_sites(model, [source])
    function source_sites(model, sources::AbstractVector{<:Integer})
        !isempty(sources) && allunique(sources) && all(in(1:model.L), sources) ||
            throw(ArgumentError(
                "sources must be different sites between 1 and $(model.L)"
            ))
        return collect(Int, sources)
    end


    # S(q, ω) = 1/2π ∫ dt exp(iωt - (ηt)²/2) S(q, t), with
    # S(q, t) = 1/|sources| Σ_c Σ_j exp(-iq⋅(r_j - r_c)) C_jc(t)
    function correlations_sqw(
        model::SpinModel.Model, C::SpinCorrelations,
        q_list::AbstractVector, ω_range::AbstractVector{Float64};
        eta::Real=4 / last(C.times),
    )
        L, times = model.L, C.times
        size(C.values, 1) == L || throw(DimensionMismatch(
            "the correlations have $(size(C.values, 1)) sites, but the model has $L"
        ))
        eta > 0 || throw(ArgumentError("eta must be positive"))
        q_list = SpinModel.momentum_list(model, q_list)

        dt = times[2] - times[1]
        maximum(abs, ω_range; init=0.0) * dt < π || throw(ArgumentError(
            "the time step $dt is too long for these frequencies; use dt < π / max|ω|"
        ))
        if eta * last(times) < 2.5
            @warn "The correlations stop at t = $(last(times)), before the broadening has " *
                  "damped them, so S(q, ω) will show ringing. Use a larger `eta` or `tmax`."
        end

        # C(-t) = conj(C(t)), so positive times suffice. Trapezoidal rule.
        weights = [(k == 1 ? 1 : 2) * dt / 2π * exp(-(eta * t)^2 / 2)
                   for (k, t) in enumerate(times)]
        transform = [w * cis(ω * t) for (w, t) in zip(weights, times), ω in ω_range]

        S = zeros(Float64, length(q_list), length(ω_range))
        for (iq, q) in enumerate(q_list)
            phases = SpinModel.phase_factors(model, q)
            Sqt = zeros(ComplexF64, length(times))
            for k in eachindex(times), (s, c) in enumerate(C.sources), j in 1:L
                Sqt[k] += conj(phases[j]) * phases[c] * C.values[j, s, k]
            end
            Sqt ./= length(C.sources)
            S[iq, :] = real.(transpose(transform) * Sqt)
        end
        return S
    end

end # module
