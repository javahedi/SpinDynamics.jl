module SpinDynamicsITensorMPSExt

using ITensorMPS
using ITensorMPS: ITensor, dag, op, scalar
using LinearAlgebra: norm
using SpinDynamics
using SpinDynamics: Model

# --------------------------------------------------
# Model → ITensorMPS
# --------------------------------------------------

# Sᶻ is only conserved by construction when the model fixes `nup`.
_sites(model::Model) =
    ITensorMPS.siteinds("S=1/2", model.L; conserve_qns=model.nup !== nothing)

"""
    OpSum(model)

Return the Hamiltonian of `model` as an `ITensorMPS.OpSum`.
"""
function ITensorMPS.OpSum(model::Model)
    os = OpSum()
    for (i, j, J) in model.hopping_list
        os += (J, "S+", i, "S-", j)
        os += (J, "S-", i, "S+", j)
    end
    for (i, j, Jz) in model.zz_list
        os += (Jz, "Sz", i, "Sz", j)
    end
    for (i, j, D) in model.dm_list
        os += (im * D / 2, "S+", i, "S-", j)
        os += (-im * D / 2, "S-", i, "S+", j)
    end
    for (i, h) in enumerate(model.onsite_field)
        os += (h, "Sz", i)
    end
    # Sˣ does not exist for sites that conserve Sᶻ, so leave out zeros.
    for (i, h) in enumerate(model.transverse_field)
        iszero(h) || (os += (h, "Sx", i))
    end
    return os
end

"""
    MPO(model, sites)

Return the Hamiltonian of `model` as a matrix product operator on `sites`.
"""
ITensorMPS.MPO(model::Model, sites::Vector{<:ITensorMPS.Index}) = MPO(OpSum(model), sites)

function _check_length(model::Model, ψ::MPS)
    length(ψ) == model.L || throw(DimensionMismatch(
        "MPS has $(length(ψ)) sites, expected $(model.L)"
    ))
    return nothing
end

function _warn_if_saturated(ψ::MPS, maxdim, method)
    χ = maxlinkdim(ψ)
    if χ >= last(maxdim)
        @warn "$method reached the maximum bond dimension $χ; the result may be " *
              "inaccurate. Increase `maxdim` and compare."
    end
    return nothing
end

# --------------------------------------------------
# Initial states
# --------------------------------------------------
function _product_state(model::Model, up, sites)
    model.nup === nothing || count(up) == model.nup || throw(ArgumentError(
        "requested state has $(count(up)) up spins, but the model has nup=$(model.nup)"
    ))
    return MPS(sites, [u ? "Up" : "Dn" for u in up])
end

function SpinDynamics.neel_state(::Type{MPS}, model::Model; sites=_sites(model))
    return _product_state(model, isodd.(1:model.L), sites)
end

function SpinDynamics.domain_wall_state(::Type{MPS}, model::Model; sites=_sites(model))
    nup = something(model.nup, cld(model.L, 2))
    return _product_state(model, (1:model.L) .<= nup, sites)
end

function SpinDynamics.polarized_state(
    ::Type{MPS}, model::Model; up::Bool=true, sites=_sites(model),
)
    return _product_state(model, fill(up, model.L), sites)
end

function SpinDynamics.polarized_state_with_flips(
    ::Type{MPS}, model::Model, flips::Vector{Int}; sites=_sites(model),
)
    up = trues(model.L)
    for site in flips
        1 <= site <= model.L || throw(ArgumentError(
            "flip site $site is outside the model with L=$(model.L)"
        ))
        up[site] = !up[site]
    end
    return _product_state(model, up, sites)
end

# --------------------------------------------------
# Ground state
# --------------------------------------------------
function _random_start(model::Model, sites)
    model.nup === nothing && return random_mps(sites; linkdims=10)

    # Spread the up spins evenly to start near a low-energy configuration.
    L, nup = model.L, model.nup
    up = [fld(i * nup, L) > fld((i - 1) * nup, L) for i in 1:L]
    return random_mps(sites, [u ? "Up" : "Dn" for u in up]; linkdims=10)
end

function SpinDynamics.PublicAPI._dmrg_groundstate(
    model::Model;
    sites=nothing,
    init=nothing,
    nsweeps::Int=12,
    maxdim=[10, 20, 50, 100, 200, 400],
    cutoff=1e-10,
    noise=[1e-5, 1e-6, 1e-7, 1e-8, 0.0],
    outputlevel::Int=0,
    kwargs...,
)
    model.L >= 2 || throw(ArgumentError("method=:dmrg needs at least two sites"))

    if init === nothing
        ψ = _random_start(model, sites === nothing ? _sites(model) : sites)
    else
        sites === nothing || throw(ArgumentError("give either `init` or `sites`, not both"))
        _check_length(model, init)
        ψ = init
    end
    isempty(model.dm_list) || (ψ = complex.(ψ))

    E0, ψ0 = dmrg(
        MPO(model, siteinds(ψ)), ψ;
        nsweeps, maxdim, cutoff, noise, outputlevel, kwargs...,
    )
    _warn_if_saturated(ψ0, maxdim, "DMRG")
    return E0, ψ0
end

# --------------------------------------------------
# Time evolution
# --------------------------------------------------
_has_long_bonds(model::Model) =
    any(b -> abs(b[1] - b[2]) > 1, model.hopping_list) ||
    any(b -> abs(b[1] - b[2]) > 1, model.zz_list) ||
    any(b -> abs(b[1] - b[2]) > 1, model.dm_list)

# Evolve ψ by one time step.
function _tdvp_step(
    H::MPO, ψ::MPS, dt::Real;
    maxdim, cutoff, nsite, krylov_expand,
    outputlevel=0,
    updater_backend="applyexp",     # much faster here than the default "exponentiate"
    kwargs...,
)
    # Two-site TDVP cannot create the entanglement that bonds beyond
    # nearest neighbours need, so enlarge the bond basis first.
    if krylov_expand
        χ = min(last(maxdim), max(20, 2 * maxlinkdim(ψ)))
        ψ = expand(
            ψ, H;
            alg="global_krylov", krylovdim=2, cutoff=1e-8,
            apply_kwargs=(; maxdim=χ, cutoff=1e-12),
        )
    end
    return tdvp(
        H, -im * dt, ψ;
        nsteps=1, nsite, maxdim, cutoff, outputlevel, updater_backend, kwargs...,
    )
end

function SpinDynamics.time_evolve(
    model::Model,
    ψ0::MPS,
    t::Real;
    method::Symbol=:tdvp,
    dt::Real=0.05,
    maxdim=400,
    cutoff=1e-10,
    nsite::Int=2,
    krylov_expand::Bool=_has_long_bonds(model),
    outputlevel::Int=0,
    kwargs...,
)
    method === :tdvp || throw(ArgumentError(
        "unsupported time-evolution method for an MPS: $method; use :tdvp"
    ))
    dt > 0 || throw(ArgumentError("dt must be positive"))
    _check_length(model, ψ0)
    iszero(t) && return copy(ψ0)

    H = MPO(model, siteinds(ψ0))
    nsteps = ceil(Int, abs(t) / dt)

    ψ = ψ0
    for _ in 1:nsteps
        ψ = _tdvp_step(
            H, ψ, t / nsteps;
            maxdim, cutoff, nsite, krylov_expand, outputlevel, kwargs...,
        )
    end
    _warn_if_saturated(ψ, maxdim, "TDVP")
    return ψ
end

# --------------------------------------------------
# Loschmidt echo
# --------------------------------------------------
_is_real(ψ::MPS) = all(T -> eltype(T) <: Real, ψ)

# H is real and symmetric. For real φ and ψ0 this gives
#     ⟨φ| exp(-iHt) |ψ0⟩ = ⟨φ(t/2)*|ψ0(t/2)⟩,
# so evolving to t/2 is enough. It needs much less entanglement, and the overlap is not
# computed between two almost orthogonal states of which only one was truncated.
#
# A Dzyaloshinskii–Moriya interaction makes H complex. Then ⟨φ| is evolved backwards on its
# own, ⟨φ(-t/2)|ψ0(t/2)⟩, which needs a second evolution.
function SpinDynamics.loschmidt_echo(
    model::Model,
    ψ0::MPS,
    times::AbstractVector{<:Real};
    targets=(ψ0,),
    method::Symbol=:tdvp,
    dt::Real=0.05,
    maxdim=400,
    cutoff=1e-10,
    nsite::Int=2,
    krylov_expand::Bool=_has_long_bonds(model),
    kwargs...,
)
    method === :tdvp || throw(ArgumentError(
        "unsupported time-evolution method for an MPS: $method; use :tdvp"
    ))
    dt > 0 || throw(ArgumentError("dt must be positive"))
    SpinDynamics.Loschmidt.check_times(times)
    states = MPS[ψ0]
    # For each target, the position of its evolved state in `states`
    index = map(collect(targets)) do φ
        n = findfirst(ψ -> ψ === φ, states)
        n === nothing || return n
        push!(states, φ)
        return length(states)
    end
    for ψ in states
        _check_length(model, ψ)
        siteinds(ψ) == siteinds(ψ0) || throw(ArgumentError(
            "all states must have the same site indices; pass `sites=siteinds(ψ0)` when " *
            "you create the targets"
        ))
        !isempty(model.dm_list) || _is_real(ψ) || throw(ArgumentError(
            "the Loschmidt echo of an MPS needs states with real tensors"
        ))
    end

    H = MPO(model, siteinds(ψ0))
    is_real = isempty(model.dm_list)
    evolved = copy(states)              # to positive times; only ψ0 if H is complex
    is_real || resize!(evolved, 1)
    backward = is_real ? evolved : copy(states)
    t = 0.0
    P = map(times) do tnext
        τ = (tnext - t) / 2
        nsteps = ceil(Int, τ / dt - 1e-9)
        for n in eachindex(evolved), _ in 1:nsteps
            evolved[n] = _tdvp_step(
                H, evolved[n], τ / nsteps; maxdim, cutoff, nsite, krylov_expand, kwargs...,
            )
        end
        if !is_real
            for n in unique(index), _ in 1:nsteps
                backward[n] = _tdvp_step(
                    H, backward[n], -τ / nsteps;
                    maxdim, cutoff, nsite, krylov_expand, kwargs...,
                )
            end
        end
        t = Float64(tnext)
        bra(n) = is_real ? conj.(evolved[n]) : backward[n]
        sum(n -> abs2(inner(bra(n), evolved[1])), index)
    end
    foreach(ψ -> _warn_if_saturated(ψ, maxdim, "TDVP"), is_real ? evolved : [evolved; backward])
    return P
end

# --------------------------------------------------
# Observables
# --------------------------------------------------
function SpinDynamics.magnetization_per_site(ψ::MPS, model::Model)
    _check_length(model, ψ)
    return Float64.(real.(expect(ψ, "Sz")))
end

function _spin_correlations(ψ::MPS, model::Model)
    Sz = SpinDynamics.magnetization_per_site(ψ, model)
    return Sz, real.(correlation_matrix(ψ, "Sz", "Sz"))
end

function SpinDynamics.connected_correlations(ψ::MPS, model::Model)
    L = model.L
    Sz, SzSz = _spin_correlations(ψ, model)
    return [
        sum(SzSz[i, mod1(i + r, L)] - Sz[i] * Sz[mod1(i + r, L)] for i in 1:L) / L
        for r in 0:(L - 1)
    ]
end

function SpinDynamics.entanglement_entropy(
    ψ::MPS, model::Model; sites=1:(model.L ÷ 2), α::Real=1,
)
    E = SpinDynamics.Entanglement
    _check_length(model, ψ)
    E.check_arguments(model, sites, α)
    L, n = model.L, length(sites)
    block = sort(collect(sites))
    cut = block == 1:n ? n : block == (L - n + 1):L ? L - n : throw(ArgumentError(
        "for an MPS, `sites` must be a block at either end of the chain"
    ))
    # An empty subsystem or the whole chain has no entanglement.
    0 < cut < L || return 0.0

    ϕ = orthogonalize(ψ, cut)
    _, S, _ = ITensorMPS.svd(ϕ[cut], ITensorMPS.uniqueinds(ϕ[cut], ϕ[cut + 1]))
    return E.entropy_from_weights([abs2(S[k, k]) for k in 1:minimum(size(S))], α)
end

SpinDynamics.structure_factor(model::Model, ψ::MPS, q::AbstractVector) =
    SpinDynamics.Observables._fourier(_spin_correlations(ψ, model)..., model, q)

function SpinDynamics.structure_factor(model::Model, ψ::MPS)
    SpinDynamics.Observables._require_chain(model)
    C = SpinDynamics.connected_correlations(ψ, model)
    L = model.L
    return Dict(
        2π * n / L => sum(C[r + 1] * cos(2π * n * r / L) for r in 0:(L - 1))
        for n in 0:(L - 1)
    )
end

# --------------------------------------------------
# Correlations in space and time, and S(q, ω)
# --------------------------------------------------

# The operator O that creates the excitation, and O†
function _excitation_names(component::Symbol)
    component === :zz && return "Sz", "Sz"
    component === :pm && return "S-", "S+"
    component === :mp && return "S+", "S-"
    throw(ArgumentError("unsupported component: $component; expected :zz, :pm or :mp"))
end

# ⟨ψ|Aⱼ|ϕ⟩ for every site j, in one sweep from each side
function _local_matrix_elements(ψ::MPS, A::String, ϕ::MPS)
    L = length(ψ)
    s = siteinds(ψ)
    bra = dag(ITensorMPS.sim(ITensorMPS.linkinds, ψ))

    right = Vector{ITensor}(undef, L + 1)
    right[L + 1] = ITensor(1)
    for j in L:-1:2
        right[j] = right[j + 1] * ϕ[j] * bra[j]
    end

    values = Vector{ComplexF64}(undef, L)
    left = ITensor(1)
    for j in 1:L
        Aϕ = ITensorMPS.noprime(op(A, s[j]) * ϕ[j])
        values[j] = scalar(left * Aϕ * bra[j] * right[j + 1])
        left = left * ϕ[j] * bra[j]
    end
    return values
end

function SpinDynamics.spin_correlations(
    model::Model,
    ψ0::MPS;
    tmax::Real,
    component::Symbol=:zz,
    sources=:center,
    dt::Real=0.2,
    maxdim=400,
    cutoff=1e-7,
    nsite::Int=2,
    krylov_expand::Bool=_has_long_bonds(model),
    outputlevel::Int=0,
    kwargs...,
)
    _check_length(model, ψ0)
    dt > 0 || throw(ArgumentError("dt must be positive"))
    tmax > 0 || throw(ArgumentError("tmax must be positive"))
    create, measure = _excitation_names(component)
    sites = SpinDynamics.DynamicalCorrelations.source_sites(model, sources)

    s = siteinds(ψ0)
    ψ0 = ITensorMPS.normalize(ψ0)
    E0 = real(inner(ψ0', MPO(model, s), ψ0))
    # With the energy of ψ0 as zero, ⟨ψ0|Oⱼ†(t) = ⟨ψ0|Oⱼ† exp(-iHt).
    H = MPO(OpSum(model) + (-E0, "Id", 1), s)

    nsteps = ceil(Int, tmax / dt - 1e-9)
    times = collect(range(0.0, tmax; length=nsteps + 1))
    values = zeros(ComplexF64, model.L, length(sites), nsteps + 1)
    χ = zeros(Int, length(sites))

    Threads.@threads for n in eachindex(sites)
        c = sites[n]
        ϕ = orthogonalize(ψ0, c)
        ϕ[c] = ITensorMPS.noprime(op(create, s[c]) * ϕ[c])
        scale = norm(ϕ)
        scale < 1e-12 && continue       # O_c annihilates ψ0
        ϕ[c] /= scale

        for k in 0:nsteps
            if k > 0
                ϕ = _tdvp_step(
                    H, ϕ, tmax / nsteps; maxdim, cutoff, nsite, krylov_expand, kwargs...,
                )
            end
            values[:, n, k + 1] = scale .* _local_matrix_elements(ψ0, measure, ϕ)
            if outputlevel > 0
                println("source $c: t = $(round(times[k + 1]; digits=4)) of $tmax, " *
                        "bond dimension $(maxlinkdim(ϕ))")
                flush(stdout)
            end
        end
        χ[n] = maxlinkdim(ϕ)
    end

    if maximum(χ) >= last(maxdim)
        @warn "TDVP reached the maximum bond dimension $(maximum(χ)); the correlations " *
              "may be inaccurate at long times. Increase `maxdim` and compare."
    end
    return SpinCorrelations(values, sites, times, component)
end

function SpinDynamics.dynamical_structure_factor(
    model::Model,
    ψ0::MPS,
    q::AbstractVector,
    ω::AbstractVector;
    method::Symbol=:tdvp,
    eta::Real=0.1,
    tmax::Real=4 / eta,
    kwargs...,
)
    method === :tdvp || throw(ArgumentError(
        "unsupported dynamical structure-factor method for an MPS: $method; use :tdvp"
    ))
    eta > 0 || throw(ArgumentError("eta must be positive"))
    SpinDynamics.SpinModel.momentum_list(model, q)      # fail before the long part
    C = spin_correlations(model, ψ0; tmax, kwargs...)
    return dynamical_structure_factor(model, C, q, ω; eta)
end

end # module
