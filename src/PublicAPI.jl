module PublicAPI

using LinearAlgebra: norm
using ..SpinModel
using ..Lattices
using ..Hamiltonian
using ..Symmetries
using ..Lanczos
using ..TimeEvolution
using ..Observables
using ..LanczosSqw
using ..KPM_Sqw
using ..Typicality
using ..DynamicalCorrelations
using ..TruncatedWigner

export groundstate,
       time_evolve,
       structure_factor,
       dynamical_structure_factor


# Implemented in ext/SpinDynamicsITensorMPSExt.jl
function _dmrg_groundstate end


"""
    groundstate(model; method=:lanczos, kwargs...)

Compute the ground-state energy and wavefunction.

Currently supported methods:
- `:lanczos`: exact; returns a vector. `lanc_m=100` is the largest number of steps; the
  iteration stops earlier once the residual is below `tol=1e-12`. A warning is shown if
  the state has not converged. Only three vectors are
  in memory. With `vector=false`, only the energy is computed, in half the time, and the
  state is returned as `nothing`. `precision=Float32` halves the memory of the vectors.
  `start` can be a function `s -> ⟨s|ψ⟩` with a guess for the state; see
  `lanczos_groundstate`.
- `:dmrg`: density-matrix renormalization group; returns an `ITensorMPS.MPS`.
  Requires `using ITensorMPS`.

Keywords for `:dmrg`: `nsweeps`, `maxdim`, `cutoff`, `noise` and `outputlevel` are
passed on to `ITensorMPS.dmrg`; `init` is an optional starting MPS; `sites` are the
site indices to use.

`model` can also be a [`SymmetricModel`](@ref), with `method=:lanczos`. The result is then the
lowest state of that symmetry sector.
"""
function groundstate(model::SpinModel.Model; method::Symbol=:lanczos, kwargs...)
    if method === :lanczos
        SpinModel.require_basis(model)
        return Lanczos.lanczos_groundstate(
            Hamiltonian.apply_H!,
            model;
            kwargs...
        )

    elseif method === :dmrg
        hasmethod(_dmrg_groundstate, Tuple{SpinModel.Model}) || throw(ArgumentError(
            "method=:dmrg requires the ITensorMPS package; run `using ITensorMPS` first"
        ))
        return _dmrg_groundstate(model; kwargs...)
    end

    throw(ArgumentError("unsupported ground-state method: $method"))
end

function groundstate(sym::SymmetricModel; method::Symbol=:lanczos, kwargs...)
    method === :lanczos ||
        throw(ArgumentError("a SymmetricModel needs method=:lanczos"))
    SpinModel.require_basis(sym)
    return Lanczos.lanczos_groundstate(Hamiltonian.apply_H!, sym; kwargs...)
end





"""
    time_evolve(model, ψ0, t; method=:krylov, kwargs...)

Evolve a state by time `t`.

Currently supported methods:
- `:krylov`: `kry_m` sets the Krylov dimension.
- `:chebyshev`: `cheb_n` sets the number of Chebyshev terms and `Ebounds` the
  spectral bounds, which are estimated if not given.

`t` can be arbitrarily long. Both methods split it into substeps internally to keep
the estimated error of the evolution below `tol` (default `1e-10`).

With `using ITensorMPS`, `ψ0` can also be an `MPS`. It is then evolved with
`method=:tdvp`, whose keywords are the time step `dt` (default `0.05`), `maxdim`,
`cutoff`, `nsite`, `krylov_expand` and `outputlevel`.

`model` can be a [`SymmetricModel`](@ref), if `ψ0` is a state of that symmetry sector.

The norm of `ψ0` is kept, so `ψ0` does not have to be normalized.
"""
function time_evolve(
    model::SpinModel.AbstractModel,
    ψ0::AbstractVector,
    t::Real;
    method::Symbol=:krylov,
    Ebounds=nothing,
    kwargs...
)
    method === :tdvp && throw(ArgumentError(
        "method=:tdvp evolves an MPS, not a vector; run `using ITensorMPS` and pass an MPS"
    ))
    SpinModel.require_basis(model)

    if method === :krylov
        return norm(ψ0) .* TimeEvolution.krylov_time_evolve(
            ψ0,
            Float64(t),
            Hamiltonian.apply_H!,
            model;
            kwargs...
        )

    elseif method === :chebyshev
        bounds = if isnothing(Ebounds)
            Lanczos.estimate_energy_bounds(
                Hamiltonian.apply_H!,
                model,
            )
        else
            Ebounds
        end

        return TimeEvolution.chebyshev_time_evolve(
            ψ0,
            Float64(t),
            Hamiltonian.apply_H!,
            model;
            Ebounds=bounds,
            kwargs...
        )
    end

    throw(ArgumentError("unsupported time-evolution method: $method"))
end


"""
    time_evolve(H::DrivenModel, ψ0, t; tol=1e-8, dtmax=Inf, kry_m=30, max_steps=100_000)
    time_evolve(H::DrivenModel, ψ0, (t1, t2); kwargs...)

Evolve a state with a time-dependent Hamiltonian, from time 0 to `t` or from `t1` to `t2`.

The time step adapts to keep the estimated total error below `tol`. Each step is a
fourth-order commutator-free Magnus step with Krylov exponentials.

If `H(t)` is constant for a long time and then has a short pulse, set `dtmax` below the
length of the pulse, so that no step can skip it. A drive that jumps is allowed.

The norm of `ψ0` is kept.
"""
function time_evolve(H::SpinModel.DrivenModel, ψ0::AbstractVector,
                     tspan::Tuple{Real,Real}; method::Symbol=:krylov, kwargs...)
    method === :krylov || throw(ArgumentError(
        "a DrivenModel can only be evolved with method=:krylov"
    ))
    return norm(ψ0) .* TimeEvolution.Driven.driven_time_evolve(
        H, ψ0, Float64(tspan[1]), Float64(tspan[2]); kwargs...)
end

time_evolve(H::SpinModel.DrivenModel, ψ0::AbstractVector, t::Real; kwargs...) =
    time_evolve(H, ψ0, (0.0, t); kwargs...)




"""
    structure_factor(model, ψ)

Compute the static spin structure factor `S(q)` of a chain at the momenta `2πn/L`.

Returns the same momentum-to-value mapping as the underlying
`structure_factor_Sq` implementation.
"""
function structure_factor(
    model::SpinModel.Model,
    ψ::AbstractVector,
)
    return Observables.structure_factor_Sq(ψ, model)
end

"""
    structure_factor(model, ψ, q)

Compute the static spin structure factor at the momenta `q`, for sites in any geometry:

    S(q) = 1/L Σᵢⱼ exp(-iq⋅(rᵢ - rⱼ)) (⟨SᶻᵢSᶻⱼ⟩ - ⟨Sᶻᵢ⟩⟨Sᶻⱼ⟩)

The result is a vector with one value per momentum. See
[`dynamical_structure_factor`](@ref) for the form of `q`. The momenta do not have to fit
on the cluster.
"""
function structure_factor(
    model::SpinModel.Model,
    ψ::AbstractVector,
    q::AbstractVector,
)
    return Observables.structure_factor_Sq(ψ, model, q)
end

function structure_factor(sym::SymmetricModel, ψ::AbstractVector, q::AbstractVector)
    return Observables._fourier(Symmetries.sz_correlations(sym, ψ)..., sym.model, q)
end






"""
    dynamical_structure_factor(model, ψ0, q, ω; component=:zz, method=:lanczos, kwargs...)

Compute the dynamical spin structure factor `S(q, ω)` of the state `ψ0`, which should be
an eigenstate such as the ground state. The result has one row per `q`.

`component` selects the operator that creates the excitations `n` in

    S(q, ω) = Σₙ |⟨n|O_q|ψ0⟩|² δ(ω - Eₙ + E₀),   O_q = L^(-1/2) Σ_r exp(iq⋅r) O_r

- `:zz`: `O = Sᶻ`, the longitudinal spectrum. It keeps the magnetization.
- `:pm`: `O = S⁻`, the spectrum of `⟨S⁺S⁻⟩`. It lowers the magnetization by one.
- `:mp`: `O = S⁺`, the spectrum of `⟨S⁻S⁺⟩`. It raises the magnetization by one.

`q` is a vector of numbers for a chain. For a ladder or a two-dimensional lattice, it is a
vector of momenta with one component per dimension, such as `[(0, 0), (π, π)]` or
[`momenta(lattice)`](@ref momenta). The positions `r` of the sites come from the model; see
[`XXZModel`](@ref) and [`build_model`](@ref).

If the model has a fixed `nup`, the basis of the neighbouring sector is built
automatically.

Currently supported methods:
- `:lanczos`
- `:kpm`

`model` can also be a [`SymmetricModel`](@ref). The sector that contains the
excitations is built for each `q`, which must be one of the lattice momenta.
"""
function dynamical_structure_factor(
    model::SpinModel.Model,
    ψ0::AbstractVector,
    q::AbstractVector,
    ω::AbstractVector;
    method::Symbol=:lanczos,
    kwargs...
)
    q_list = SpinModel.momentum_list(model, q)
    ω_range = Float64.(ω)

    if method === :lanczos
        return LanczosSqw.lanczos_sqw(
            ψ0,
            model,
            q_list,
            ω_range;
            kwargs...
        )

    elseif method === :kpm
        return KPM_Sqw.kpm_sqw(
            ψ0,
            model,
            q_list,
            ω_range;
            kwargs...
        )
    end

    throw(ArgumentError(
        "unsupported dynamical structure-factor method: $method"
    ))
end

function dynamical_structure_factor(
    sym::SymmetricModel, ψ0::AbstractVector, q::AbstractVector, ω::AbstractVector;
    method::Symbol=:lanczos, kwargs...
)
    method === :lanczos &&
        return LanczosSqw.lanczos_sqw(ψ0, sym, q, Float64.(ω); kwargs...)
    method === :kpm && return KPM_Sqw.kpm_sqw(ψ0, sym, q, Float64.(ω); kwargs...)
    throw(ArgumentError("unsupported dynamical structure-factor method: $method"))
end



"""
    dynamical_structure_factor(model, q, ω; β, method=:typicality, component=:zz, eta=0.1,
                               samples, kwargs...)

Compute the spin structure factor `S(q, ω)` in thermal equilibrium at inverse
temperature `β`.

Currently supported methods:
- `:typicality`: quantum typicality, which has no error besides the statistical one. It is
  limited to small systems, like the other exact methods. `samples=1` by default.
- `:dtwa`: the discrete truncated Wigner approximation, for thousands of spins. Only for
  `β=0` and models without fixed `nup`. `samples=1000` by default.
- `:ctwa`: the same with clusters of neighbouring sites, whose size is `cluster_size=2` by
  default, or with the given `clusters`. See [`dtwa`](@ref) and [`ctwa`](@ref) for
  `sampling`, `rng` and `dt`.

Peaks are broadened by a Gaussian of standard deviation `eta`; a smaller `eta` needs a
longer time evolution. The result has a statistical error, which decreases as
`1/sqrt(samples)` and is largest for small systems at low temperature. At
negative `ω` the system gives up energy.

`q` and `component` have the same form as in the method above. If the model has a fixed
`nup`, the average runs over that sector only.
See [`thermal_average`](@ref) for the keywords `rng`, `kry_m` and `tol` of `:typicality`.
"""
function dynamical_structure_factor(
    model::SpinModel.Model,
    q::AbstractVector,
    ω::AbstractVector;
    β::Real,
    method::Symbol=:typicality,
    kwargs...
)
    ω_range = Float64.(ω)
    if method === :typicality
        return Typicality.typicality_sqw(model, Float64(β), q, ω_range; kwargs...)
    elseif method in (:dtwa, :ctwa)
        iszero(β) || throw(ArgumentError(
            "method=:$method is only available at infinite temperature, β=0"
        ))
        method === :ctwa &&
            return TruncatedWigner.wigner_sqw(model, q, ω_range; cluster_size=2, kwargs...)
        any(k -> haskey(kwargs, k), (:cluster_size, :clusters)) &&
            throw(ArgumentError("cluster_size and clusters need method=:ctwa"))
        return TruncatedWigner.wigner_sqw(model, q, ω_range; kwargs...)
    end
    throw(ArgumentError("unsupported thermal structure-factor method: $method"))
end



"""
    dynamical_structure_factor(model, ψ0::MPS, q, ω; component=:zz, method=:tdvp, eta=0.1,
                               tmax=4/eta, sources=:center, dt=0.2, kwargs...)
    dynamical_structure_factor(model, C::SpinCorrelations, q, ω; eta=4/tmax)

Compute `S(q, ω)` of a matrix product state, for systems that are too large for exact
methods. Requires `using ITensorMPS`.

The correlations `⟨Oⱼ†(t) O_c⟩` are computed with TDVP up to time `tmax` and then Fourier
transformed. Peaks are broadened by a Gaussian of standard deviation `eta`; a smaller
`eta` needs a longer time evolution.

- `sources=:center` creates the excitation only at the center of the system. This is fast
  and approximates the infinite system, as long as the excitation does not reach the edges.
  In a system with inequivalent sites, list the sites of one unit cell at the center.
- `sources=:all` creates it at every site, one after the other. The result is the same
  quantity as from the exact methods, for the finite system.

To try several `eta`, `q` or `ω` without repeating the time evolution, compute the
correlations once with [`spin_correlations`](@ref), which also describes the remaining
keywords, and pass them in place of the state.
"""
function dynamical_structure_factor(
    model::SpinModel.Model,
    C::SpinCorrelations,
    q::AbstractVector,
    ω::AbstractVector;
    kwargs...
)
    return DynamicalCorrelations.correlations_sqw(model, C, q, Float64.(ω); kwargs...)
end

end
