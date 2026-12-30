module SpinDynamicsITensorMPSExt

using ITensorMPS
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
    for (i, h) in enumerate(model.onsite_field)
        os += (h, "Sz", i)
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
    any(b -> abs(b[1] - b[2]) > 1, model.zz_list)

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
    updater_backend="applyexp",     # much faster here than the default "exponentiate"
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
    τ = -im * t / nsteps

    ψ = ψ0
    for _ in 1:nsteps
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
        ψ = tdvp(
            H, τ, ψ;
            nsteps=1, nsite, maxdim, cutoff, outputlevel, updater_backend, kwargs...,
        )
    end
    _warn_if_saturated(ψ, maxdim, "TDVP")
    return ψ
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

end # module
