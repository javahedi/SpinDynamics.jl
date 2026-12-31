# Finite temperature

There are two ways to finite temperature. [`thermodynamics`](@ref) computes the energy, entropy, specific heat and susceptibility as functions of temperature, with a choice of [methods](#Specific-heat-and-susceptibility). [`thermal_average`](@ref) and [`thermal_correlation`](@ref) give any other observable, and `S(q, ω)` is also available.

Thermal averages use quantum typicality: a single random vector, cooled with `exp(-βH/2)`, represents the thermal state of a large system. No density matrix is needed, so the same system sizes are reachable as for ground states.

`β` is the inverse temperature. If the model has a fixed `nup`, all averages run over that magnetization sector only. Leave `nup` out to average over the full Hilbert space.

## Thermal averages

```julia
using SpinDynamics

model = XXZChain(14; Jz = 0.5, hz = 0.2)

m = thermal_average(magnetization_per_site, model, 2.0; samples = 20)
m.value    # average
m.error    # statistical standard error
```

Any function `f(ψ, model)` that returns an expectation value works. For example, the energy:

```julia
using LinearAlgebra

energy(ψ, model) = real(dot(ψ, apply_H!(similar(ψ), ψ, model)))
E = thermal_average(energy, model, 2.0; samples = 20)
```

The statistical error decreases as `1/sqrt(samples)`. It also decreases with the number of thermally accessible states, so small systems at low temperature need the most samples.

For many temperatures at once, pass a vector:

```julia
T = 0.1:0.1:2.0
m = thermal_average(magnetization_per_site, model, 1 ./ T; samples = 20)
m.value[1]    # average at T[1]
```

This is the low-temperature Lanczos method (LTLM). One set of Lanczos vectors serves all temperatures, at the cost of keeping `lanc_m = 100` vectors in memory.

## Specific heat and susceptibility

```julia
model = XXZChain(18; boundary = :periodic, basis = false)
T = 0.05:0.05:2.0
result = thermodynamics(model, 1 ./ T; method = :ftlm, samples = 20)

result.specific_heat
result.susceptibility
result.error.susceptibility    # statistical standard error
```

The result also contains `energy`, `free_energy` and `entropy`. All quantities are per site.

| `method` | Systems | Limits |
| --- | --- | --- |
| `:ftlm` | up to about 24 spins, any model | statistical error, finite size |
| `:kpm` | the same | the same; `kpm_m` must grow at low temperature |
| `:purification` | long chains and narrow ladders, with `using ITensorMPS` | open ends; bond dimension grows at low temperature |
| `:msw` | thousands of spins, unfrustrated antiferromagnets | an approximation |
| `:exact` | up to about 14 spins | |

The first four were compared for the spin-1 chain by [Faridfar and Vahedi (2022)](https://doi.org/10.1007/s10948-021-06086-4). Here the spins are 1/2.

**Finite-temperature Lanczos (`:ftlm`) and KPM (`:kpm`).** Both replace the trace by an average over random states, separately in each magnetization sector. With the same `rng`, both give the same numbers once `lanc_m` and `kpm_m` are large enough. The ground state of each sector is treated without random states, which removes most of the noise at low temperature. With few samples the error bars there can still be too small by a factor of two or three, so compare different values of `samples`.

By default, KPM uses no kernel. The Boltzmann factor is smooth, so the Chebyshev series converges without one. `kernel = :jackson` gives a density of states without oscillations, but its broadening adds a false specific heat at low temperature. A warning appears if `kpm_m` is too small for the lowest temperature.

**Matrix product states (`:purification`).** Each spin is paired with an auxiliary spin, and the pairs are cooled from infinite temperature with TDVP in imaginary time. There is no statistical error. Check `dt`, `cutoff` and `maxdim`. Open ends add a boundary contribution, which is large in the susceptibility at low temperature. It cancels in the difference of two lengths, as long as both are much longer than the correlation length:

```julia
using ITensorMPS

a, b = [thermodynamics(XXZChain(L; basis = false), 1 ./ T; method = :purification)
        for L in (24, 48)]
bulk = (48 .* b.susceptibility .- 24 .* a.susceptibility) ./ 24
```

For other observables, [`thermal_state`](@ref) returns the purified state itself:

```julia
ψ = thermal_state(MPS, XXZChain(40; basis = false), 2.0)
correlation_matrix(ψ, "Sz", "Sz")
```

**Modified spin waves (`:msw`).** Free magnons with a Lagrange multiplier that makes the staggered magnetization vanish at every temperature. The susceptibility follows the Curie law at high temperature. The specific heat is only qualitative: at high temperature it is about twice too large for spin 1/2. The formula for the susceptibility averages over the directions of the spins, so it is meant for couplings close to the Heisenberg point.

In the figure, the specific heat and susceptibility of the Heisenberg chain are compared. The 18-site ring agrees with the infinite chain down to about `T = 0.2`. Below, the finite-size gap suppresses its susceptibility, while that of the infinite chain stays finite. The script is [`example_thermodynamics.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_thermodynamics.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/thermodynamics_L18.png"
       alt="Specific heat and susceptibility of the Heisenberg chain from four methods"
       style="width: 100%; max-width: 1200px;">
</div>
```

## Correlation functions in time

```julia
Sz = create_spin_operator(7, :z)
C = thermal_correlation(model, 0.5, Sz, Sz, 0.0:0.1:10.0; samples = 10)
```

This returns `⟨A(t) B⟩`, here with `A = B = Sz` on site 7.

## Dynamical structure factor

Pass `β` instead of a state to [`dynamical_structure_factor`](@ref):

```julia
S = dynamical_structure_factor(
    model,
    momenta(model),
    range(-3.0, 4.0; length = 200);
    β = 1.0,
    eta = 0.1,
    samples = 5,
)
```

Add `component = :pm` or `:mp` for the [transverse spectra](spectroscopy.md).

For systems that are too large for this, `method = :dtwa` and `:ctwa` give an approximation at `β = 0`. See [S(q, ω) at high temperature](semiclassics_sqw.md).

At finite temperature there is also weight at negative `ω`, where the system gives up energy.

## Example

The energy from typicality agrees with exact diagonalization. In the structure factor of a 12-site Heisenberg chain, the hot system has almost as much weight at negative as at positive `ω`. Cooling moves the weight to positive `ω` and concentrates it near `q = π`. The script is [`example_thermal.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_thermal.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/thermal_L12.png"
       alt="Thermal energy compared with exact diagonalization, and the dynamical structure factor at high and low temperature"
       style="width: 100%; max-width: 1500px;">
</div>
```

## Reference

```@docs
thermodynamics
thermal_average
thermal_state
thermal_correlation
```
