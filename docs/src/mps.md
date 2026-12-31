# Matrix product states

Exact methods store the full many-body state, which limits them to short chains. For longer chains, SpinDynamics.jl can use matrix product states through [ITensorMPS.jl](https://github.com/ITensor/ITensorMPS.jl). This is an optional extension: install ITensorMPS.jl and load it next to SpinDynamics.jl.

```julia
using SpinDynamics, ITensorMPS
```

## Long chains

Build the model with `basis = false`, so that its many-body basis is not constructed:

```julia
model = XXZChain(100; Jz = 1.0, nup = 50, basis = false)
```

All sites are spin-1/2. If the model has a fixed `nup`, the matrix product states conserve the total magnetization.

## Ground states with DMRG

```julia
E0, ψ0 = groundstate(model; method = :dmrg)
```

`ψ0` is an `ITensorMPS.MPS`. Accuracy is controlled by `nsweeps`, `maxdim`, `cutoff` and `noise`:

```julia
E0, ψ0 = groundstate(
    model;
    method = :dmrg,
    nsweeps = 20,
    maxdim = [20, 100, 400, 800],
    cutoff = 1e-11,
)
```

## Time evolution with TDVP

The initial-state functions return a matrix product state when `MPS` is their first argument:

```julia
ψ0 = neel_state(MPS, model)
ψt = time_evolve(model, ψ0, 2.0; dt = 0.05, maxdim = 400)
```

`dt` is the time step. Entanglement grows during the evolution, which limits the times that can be reached. A warning is shown if the state has reached `maxdim`, because the result may then be inaccurate. Always check that results do not change with a smaller `dt` and a larger `maxdim`.

For models with bonds beyond nearest neighbours, including periodic chains, the basis of the state is enlarged before each step (`krylov_expand = true`). This is slower, but plain two-site TDVP can be inaccurate for such models.

## Example

A domain wall melts in a 40-site chain, which is beyond exact methods, because the initial state has no useful symmetry. For 12 sites, TDVP agrees with the exact result. The script is [`example_mps.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_mps.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/mps_domain_wall_L40.png"
       alt="Domain wall melting in a 40-site chain, and TDVP compared with exact evolution for 12 sites"
       style="width: 100%; max-width: 1200px;">
</div>
```

## Observables

```julia
magnetization_per_site(ψt, model)
connected_correlations(ψt, model)
structure_factor(model, ψt)       # structure_factor(model, ψt, q) for ladders and 2D
entanglement_entropy(ψt, model)
```

## Dynamical structure factor

```julia
S = dynamical_structure_factor(model, ψ0, q, ω; eta = 0.1)
```

This evolves a local excitation of the ground state with TDVP and Fourier transforms its correlations. [S(q, ω) with matrix product states](mps_sqw.md) explains the method and how to check its accuracy.

## Using ITensorMPS.jl directly

A model can be converted for use with any other ITensorMPS.jl function:

```julia
os = OpSum(model)
sites = siteinds("S=1/2", model.L; conserve_qns = true)
H = MPO(model, sites)
```
