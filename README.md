# SpinDynamics.jl


[![Build Status](https://github.com/javahedi/SpinDynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/javahedi/SpinDynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://javahedi.github.io/SpinDynamics.jl/dev/)

<p align="center">
  <img src="docs/src/assets/lanczos_xxz_spectra_L20_Sz0.png"
       alt="Lanczos dynamical structure factor for the XXZ chain"
       width="720">
</p>

**SpinDynamics.jl** is a Julia package for ground-state calculations, real-time evolution, and dynamical spectroscopy of quantum spin systems.

It provides matrix-free Lanczos, Krylov, Chebyshev, and Kernel Polynomial Method (KPM) algorithms together with a compact high-level API for common spin-1/2 workflows.

> **Status:** SpinDynamics.jl is under active development. The API is usable but may evolve as the package develops.

## Features

- Spin-1/2 models in the full Hilbert space or fixed-`nup` sectors
- Chains, ladders, and square, triangular and honeycomb lattices, or any list of bonds
- Longitudinal and transverse fields, uniform or site-dependent
- Matrix-free Hamiltonian application
- Lanczos ground-state calculations
- Krylov and Chebyshev real-time evolution
- Time-dependent Hamiltonians: ramps, and Floquet drives with quasienergies
- Loschmidt echo and dynamical quantum phase transitions
- Static spin structure factors `S(q)`, in one and two dimensions
- Dynamical structure factors `S(q, ω)` using Lanczos or KPM, longitudinal (`SᶻSᶻ`) and transverse (`S⁺S⁻`, `S⁻S⁺`)
- Entanglement entropy (von Neumann and Rényi) of any set of sites
- Common initial states and local observables
- Optional DMRG, TDVP and `S(q, ω)` for long chains through [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl)
- Thermal averages, correlation functions and `S(q, ω)` at finite temperature (quantum typicality)
- Semiclassical dynamics of large systems with DTWA and cluster TWA, and their `S(q, ω)` at infinite temperature

## Installation

SpinDynamics.jl supports **Julia 1.10 and later**.

Until registration in the Julia General registry, install directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/javahedi/SpinDynamics.jl")
```

## Quick start

```julia
using SpinDynamics

L = 16

model = XXZChain(
    L;
    Jxy = 1.0,
    Jz = 1.0,
    nup = L ÷ 2,
)

E0, ψ0 = groundstate(model)

q = momenta(model)
ω = range(0.0, 5.0; length=100)

S = dynamical_structure_factor(
    model,
    ψ0,
    q,
    ω;
    method = :lanczos,
    lanc_m = 100,
    eta = 0.05,
)
```

For a ladder or a two-dimensional lattice, momenta are vectors:

```julia
lattice = SquareLattice(4, 4; boundary=:periodic)
model = XXZModel(lattice; nup=8)
E0, ψ0 = groundstate(model)
S = dynamical_structure_factor(model, ψ0, [(π, 0), (π, π)], ω)
```

Real-time evolution uses the same high-level interface:

```julia
ψt = time_evolve(model, ψ0, 0.5; method=:krylov)
```

Couplings can depend on time, for ramps and periodic drives:

```julia
H = XXZChain(L; Jz=t -> 1 + 0.5cos(3t), nup=L ÷ 2)
ψt = time_evolve(H, neel_state(H(0.0)), 10.0)
```

For chains that are too long for exact methods, load ITensorMPS.jl and build the model without its many-body basis:

```julia
using SpinDynamics, ITensorMPS

model = XXZChain(100; nup=50, basis=false)
E0, ψ0 = groundstate(model; method=:dmrg)
S = dynamical_structure_factor(model, ψ0, [π / 2, π], 0.0:0.02:4.0; eta=0.1)
```


## Documentation

Full documentation, tutorials, examples, and API reference are available at:

- [Documentation] https://javahedi.github.io/SpinDynamics.jl/dev/

## Examples

Runnable scripts are kept in [`examples/`](examples/):

- [`example_lanczosSqw.jl`](examples/example_lanczosSqw.jl)
- [`example_kpmSqw.jl`](examples/example_kpmSqw.jl)
- [`example_time_evolution.jl`](examples/example_time_evolution.jl)
- [`example_transverseSqw.jl`](examples/example_transverseSqw.jl): `S⁺S⁻` and `S⁻S⁺` spectra
- [`example_lattices.jl`](examples/example_lattices.jl): structure factors of a ladder and 2D lattices
- [`example_entanglement.jl`](examples/example_entanglement.jl): entanglement entropy
- [`example_ramp.jl`](examples/example_ramp.jl): ramp through a phase transition
- [`example_kibble_zurek.jl`](examples/example_kibble_zurek.jl): Kibble–Zurek scaling in the transverse-field Ising chain
- [`example_dqpt.jl`](examples/example_dqpt.jl): dynamical quantum phase transitions after a quench
- [`example_floquet.jl`](examples/example_floquet.jl): heating and quasienergies under periodic driving
- [`example_mps.jl`](examples/example_mps.jl): TDVP with ITensorMPS.jl
- [`example_mpsSqw.jl`](examples/example_mpsSqw.jl): `S(q, ω)` of a 100-site chain with ITensorMPS.jl
- [`example_thermal.jl`](examples/example_thermal.jl): finite temperature
- [`example_semiclassics.jl`](examples/example_semiclassics.jl): DTWA and cluster TWA
- [`example_semiclassicsSqw.jl`](examples/example_semiclassicsSqw.jl): their `S(q, ω)` at infinite temperature

The plotting dependencies used by these scripts are isolated in `examples/Project.toml`. See [`examples/README.md`](examples/README.md) for how to run them.

## Public API

| Task | Function |
| --- | --- |
| XXZ model construction | `XXZChain` |
| XXZ model on a lattice | `XXZModel` with `Ladder`, `SquareLattice`, `TriangularLattice` or `HoneycombLattice` |
| Momentum grid | `momenta` |
| Ground state | `groundstate` |
| Real-time evolution | `time_evolve` |
| Time-dependent model | `DrivenModel`, or `XXZChain` with functions of time |
| Periodic driving | `stroboscopic`, `floquet_spectrum`, `floquet_operator` |
| Return probability after a quench | `loschmidt_echo`, `rate_function` |
| Static structure factor | `structure_factor` |
| Dynamical structure factor | `dynamical_structure_factor` |
| Entanglement entropy | `entanglement_entropy` |
| Thermal averages | `thermal_average` |
| Thermal correlation functions | `thermal_correlation` |
| Semiclassical dynamics | `dtwa`, `ctwa` |

Lower-level Lanczos, KPM, Krylov, Chebyshev, basis, Hamiltonian, initial-state, and observable routines are also available for advanced use.

## Testing

Run the complete test suite with:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

The test suite includes package-quality checks with Aqua.jl and is also run through GitHub Actions.

## Contributing

Contributions, bug reports, and suggestions are welcome through GitHub issues and pull requests.

## License

SpinDynamics.jl is distributed under the terms of the repository's [`LICENSE`](LICENSE) file.