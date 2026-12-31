# SpinDynamics.jl

SpinDynamics.jl is a Julia package for matrix-free simulations of quantum spin systems.

It provides tools for constructing spin models, computing ground states, performing real-time evolution, and calculating static and dynamical spin structure factors.

## Features

- XXZ models on chains, ladders, and square, triangular and honeycomb lattices
- Longitudinal and transverse fields
- Dzyaloshinskii–Moriya interaction along `z`
- Matrix-free Hamiltonian application
- Lanczos ground-state calculations
- Momentum, reflection and spin-flip sectors, for exact calculations with 36 spins and more
- Krylov time evolution
- Chebyshev time evolution
- Time-dependent Hamiltonians: ramps, and Floquet drives with quasienergies
- Loschmidt echo and dynamical quantum phase transitions
- Static structure factors, in one and two dimensions
- Dynamical structure factors using Lanczos
- Dynamical structure factors using the Kernel Polynomial Method (KPM)
- DMRG ground states, TDVP time evolution and `S(q, ω)` of long chains through ITensorMPS.jl
- Thermal averages, correlation functions and `S(q, ω)` at finite temperature
- Specific heat and susceptibility with finite-temperature Lanczos, KPM, matrix product states and modified spin-wave theory
- Semiclassical dynamics of large systems with DTWA and cluster TWA

## Quick start

```julia
using SpinDynamics

L = 16

model = XXZChain(
    L;
    Jxy = 1.0,
    Jz = 1.0,
    nup = div(L, 2),
)

E0, ψ0 = groundstate(model)

println("Ground-state energy: ", E0)
```

## Documentation

```@contents
Pages = [
    "time_evolution.md",
    "driven.md",
    "kibble_zurek.md",
    "dqpt.md",
    "dm.md",
    "spectroscopy.md",
    "large_systems.md",
    "mps.md",
    "mps_sqw.md",
    "thermal.md",
    "semiclassics.md",
    "semiclassics_sqw.md",
    "api.md",
]
Depth = 2
```