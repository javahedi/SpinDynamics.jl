<p align="center">
  <img src="docs/src/assets/logo.svg" alt="SpinDynamics.jl logo" width="180">
</p>

# SpinDynamics.jl

[![Documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://javahedi.github.io/SpinDynamics.jl/dev/)
[![Build Status](https://github.com/javahedi/SpinDynamics.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/javahedi/SpinDynamics.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

SpinDynamics.jl is a Julia package for ground states, real-time evolution and dynamical spectroscopy of spin-1/2 systems, on chains, ladders and two-dimensional lattices. Exact, matrix-product-state and semiclassical methods share the same models, so you can check one against another.

![Spin correlations and S(q, ω) of a 100-site Heisenberg chain, and a comparison with Lanczos on 12 sites](docs/src/assets/mps_sqw_L100.png)

*Spin correlations and `S(q, ω)` of a 100-site Heisenberg chain, and a check against Lanczos on 12 sites ([script](examples/example_mpsSqw.jl)).*

## Installation

SpinDynamics.jl requires Julia 1.10 or later. It is not in the General registry yet, so install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/javahedi/SpinDynamics.jl")
```

## Quick start

Compute the ground state of a 16-site Heisenberg chain, its dynamical structure factor, and the evolution of a Néel state:

```julia
using SpinDynamics

L = 16
model = XXZChain(L; Jxy=1.0, Jz=1.0, nup=L ÷ 2)

# Ground state
E0, ψ0 = groundstate(model)

# Dynamical structure factor S(q, ω)
q = momenta(model)
ω = range(0.0, 5.0; length=100)
S = dynamical_structure_factor(model, ψ0, q, ω; method=:lanczos, eta=0.05)

# Real-time evolution up to t = 2
ψt = time_evolve(model, neel_state(model), 2.0)
magnetization_per_site(ψt, model)
```

On a lattice, momenta are vectors:

```julia
model = XXZModel(SquareLattice(4, 4; boundary=:periodic); nup=8)
E0, ψ0 = groundstate(model)
S = dynamical_structure_factor(model, ψ0, [(π, 0), (π, π)], ω)
```

Symmetries reduce the basis, so that exact calculations reach [36 spins and more](https://javahedi.github.io/SpinDynamics.jl/dev/large_systems/):

```julia
model = XXZChain(32; nup=16, boundary=:periodic, basis=false)
sector = SymmetricModel(model; momentum=0, reflection=1, spinflip=1)
E0, ψ0 = groundstate(sector)
```

For chains too long for exact methods, add [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl) and build the model without its many-body basis:

```julia
using SpinDynamics, ITensorMPS

model = XXZChain(100; nup=50, basis=false)
E0, ψ0 = groundstate(model; method=:dmrg)
```

## Features

**Models:** XXZ couplings on chains, ladders, square, triangular and honeycomb lattices, or any list of bonds. Fields can be longitudinal or transverse, uniform or site-dependent, and couplings can depend on time.

| Task | Functions | Methods |
| --- | --- | --- |
| Build a model | `XXZChain`, `XXZModel`, `DrivenModel` | full Hilbert space or fixed `nup` |
| [Large exact calculations](https://javahedi.github.io/SpinDynamics.jl/dev/large_systems/) | `SymmetricModel` | momentum, reflection, spin-flip and other symmetry sectors |
| [Ground states](https://javahedi.github.io/SpinDynamics.jl/dev/mps/) | `groundstate` | Lanczos, DMRG |
| [Time evolution](https://javahedi.github.io/SpinDynamics.jl/dev/time_evolution/) | `time_evolve` | Krylov, Chebyshev, TDVP |
| [Ramps and Floquet driving](https://javahedi.github.io/SpinDynamics.jl/dev/driven/) | `stroboscopic`, `floquet_spectrum`, `floquet_operator` | exact |
| [Dynamical quantum phase transitions](https://javahedi.github.io/SpinDynamics.jl/dev/dqpt/) | `loschmidt_echo`, `rate_function` | exact, TDVP |
| [Structure factors](https://javahedi.github.io/SpinDynamics.jl/dev/spectroscopy/) `S(q)` and `S(q, ω)` | `structure_factor`, `dynamical_structure_factor` | Lanczos, KPM, TDVP, typicality, DTWA |
| [Entanglement entropy](https://javahedi.github.io/SpinDynamics.jl/dev/entanglement/) | `entanglement_entropy` | von Neumann, Rényi |
| [Finite temperature](https://javahedi.github.io/SpinDynamics.jl/dev/thermal/) | `thermodynamics`, `thermal_average`, `thermal_correlation` | FTLM, LTLM, KPM, MPS purification, modified spin waves, quantum typicality |
| [Semiclassical dynamics](https://javahedi.github.io/SpinDynamics.jl/dev/semiclassics/) of large systems | `dtwa`, `ctwa` | DTWA, cluster TWA |

DMRG, TDVP and purification need ITensorMPS.jl. The lower-level Lanczos, KPM, Krylov and Chebyshev routines are also available.

## Documentation

- [**Documentation**](https://javahedi.github.io/SpinDynamics.jl/dev/): guides for every method, and the [API reference](https://javahedi.github.io/SpinDynamics.jl/dev/api/).
- [**Examples**](examples/README.md): runnable scripts with figures, from spectra to Kibble–Zurek scaling.

## Contributing

SpinDynamics.jl is under active development, and the API may still change. Bug reports, questions and suggestions are welcome as [issues](https://github.com/javahedi/SpinDynamics.jl/issues), and so are pull requests. To run the tests:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Acknowledgements

The matrix-product-state methods (DMRG and TDVP) are built on [ITensors.jl](https://github.com/ITensor/ITensors.jl) and [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl). If you use them in your work, please cite the [ITensor paper](https://scipost.org/10.21468/SciPostPhysCodeb.4), and the [codebase release](https://github.com/ITensor/ITensors.jl#citation) for the version you used:

```bibtex
@article{ITensor,
    title={{The ITensor Software Library for Tensor Network Calculations}},
    author={Matthew Fishman and Steven R. White and E. Miles Stoudenmire},
    journal={SciPost Phys. Codebases},
    pages={4},
    year={2022},
    publisher={SciPost},
    doi={10.21468/SciPostPhysCodeb.4},
    url={https://scipost.org/10.21468/SciPostPhysCodeb.4},
}
```

## Use of AI tools

Substantial parts of the code, tests, examples and documentation were written with Claude Code, an AI coding assistant, starting in December 2026. This includes the matrix-product-state, symmetry-sector, finite-temperature, semiclassical and time-dependent methods. Tests compare these methods with exact results on small systems.

## License

SpinDynamics.jl is released under the [MIT License](LICENSE).
