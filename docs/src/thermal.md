# Finite temperature

SpinDynamics.jl computes thermal averages with quantum typicality: a single random vector, cooled with `exp(-βH/2)`, represents the thermal state of a large system. No density matrix is needed, so the same system sizes are reachable as for ground states.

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
thermal_average
thermal_state
thermal_correlation
```
