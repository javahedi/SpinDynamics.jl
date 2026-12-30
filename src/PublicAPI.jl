module PublicAPI

using ..SpinModel
using ..Hamiltonian
using ..Lanczos
using ..TimeEvolution
using ..Observables
using ..LanczosSqw
using ..KPM_Sqw
using ..Typicality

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
- `:lanczos`: exact; returns a vector.
- `:dmrg`: density-matrix renormalization group; returns an `ITensorMPS.MPS`.
  Requires `using ITensorMPS`.

Keywords for `:dmrg`: `nsweeps`, `maxdim`, `cutoff`, `noise` and `outputlevel` are
passed on to `ITensorMPS.dmrg`; `init` is an optional starting MPS; `sites` are the
site indices to use.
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
"""
function time_evolve(
    model::SpinModel.Model,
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
        return TimeEvolution.krylov_time_evolve(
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
"""
function time_evolve(H::SpinModel.DrivenModel, ψ0::AbstractVector,
                     tspan::Tuple{Real,Real}; method::Symbol=:krylov, kwargs...)
    method === :krylov || throw(ArgumentError(
        "a DrivenModel can only be evolved with method=:krylov"
    ))
    return TimeEvolution.Driven.driven_time_evolve(
        H, ψ0, Float64(tspan[1]), Float64(tspan[2]); kwargs...)
end

time_evolve(H::SpinModel.DrivenModel, ψ0::AbstractVector, t::Real; kwargs...) =
    time_evolve(H, ψ0, (0.0, t); kwargs...)




"""
    structure_factor(model, ψ)

Compute the static spin structure factor `S(q)`.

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
    dynamical_structure_factor(model, ψ0, q, ω; component=:zz, method=:lanczos, kwargs...)

Compute the dynamical spin structure factor `S(q, ω)` of the state `ψ0`, which should be
an eigenstate such as the ground state. The result has one row per `q`.

`component` selects the operator that creates the excitations `n` in

    S(q, ω) = Σₙ |⟨n|O_q|ψ0⟩|² δ(ω - Eₙ + E₀),   O_q = L^(-1/2) Σ_r exp(iqr) O_r

- `:zz`: `O = Sᶻ`, the longitudinal spectrum. It keeps the magnetization.
- `:pm`: `O = S⁻`, the spectrum of `⟨S⁺S⁻⟩`. It lowers the magnetization by one.
- `:mp`: `O = S⁺`, the spectrum of `⟨S⁻S⁺⟩`. It raises the magnetization by one.

If the model has a fixed `nup`, the basis of the neighbouring sector is built
automatically.

Currently supported methods:
- `:lanczos`
- `:kpm`
"""
function dynamical_structure_factor(
    model::SpinModel.Model,
    ψ0::AbstractVector,
    q::AbstractVector,
    ω::AbstractVector;
    method::Symbol=:lanczos,
    kwargs...
)
    q_list = Float64.(q)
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



"""
    dynamical_structure_factor(model, q, ω; β, component=:zz, eta=0.1, samples=1, kwargs...)

Compute the spin structure factor `S(q, ω)` in thermal equilibrium at inverse
temperature `β`, using quantum typicality.

Peaks are broadened by a Gaussian of standard deviation `eta`; a smaller `eta` needs a
longer time evolution. The result has a statistical error, which decreases as
`1/sqrt(samples)` and is largest for small systems at low temperature. At
negative `ω` the system gives up energy.

`component` is `:zz`, `:pm` or `:mp`, as in the method above. If the model has a fixed
`nup`, the average runs over that sector only.
See [`thermal_average`](@ref) for `rng`, `kry_m` and `tol`.
"""
function dynamical_structure_factor(
    model::SpinModel.Model,
    q::AbstractVector,
    ω::AbstractVector;
    β::Real,
    kwargs...
)
    return Typicality.typicality_sqw(model, Float64(β), Float64.(q), Float64.(ω); kwargs...)
end

end
