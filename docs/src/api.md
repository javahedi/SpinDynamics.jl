# API

This page lists the main SpinDynamics.jl interfaces and selected lower-level routines.

```@meta
CurrentModule = SpinDynamics
```

## Model construction

```@docs
XXZChain
XXZModel
build_model
momenta
```

## Symmetry sectors

```@docs
SymmetricModel
translations
expand_state
```

## Lattices

```@docs
Lattice
Ladder
SquareLattice
TriangularLattice
HoneycombLattice
```

## Ground states and Lanczos

```@docs
groundstate
lanczos_groundstate
lanczos_extremal
lanczos_tridiag
estimate_energy_bounds
```

## Time evolution

```@docs
time_evolve
krylov_time_evolve
krylov_time_evolve!
chebyshev_time_evolve
```

## Loschmidt echo

```@docs
loschmidt_echo
rate_function
```

## Observables and operators

```@docs
structure_factor
create_spin_operator
apply_H!
apply_rescaled_H!
```

## Dynamical structure factors

```@docs
dynamical_structure_factor
spin_correlations
SpinCorrelations
```
