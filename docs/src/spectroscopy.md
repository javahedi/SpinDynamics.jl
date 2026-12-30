# Spectroscopy

SpinDynamics.jl provides static and dynamical spin structure factors through a high-level interface.

## Dynamical structure factor

A typical zero-temperature calculation starts from the ground state:

```julia
using SpinDynamics

L = 20

model = XXZChain(
    L;
    Jxy = 1.0,
    Jz = 1.0,
    nup = L ÷ 2,
)

E0, ψ0 = groundstate(model)

q = momenta(model)
ω = collect(range(0.0, 5.0; length = 100))
```

The same public interface can then use either Lanczos or KPM.

### Lanczos

```julia
S_lanczos = dynamical_structure_factor(
    model,
    ψ0,
    q,
    ω;
    method = :lanczos,
    lanc_m = 100,
    eta = 0.05,
)
```

### Kernel Polynomial Method

```julia
S_kpm = dynamical_structure_factor(
    model,
    ψ0,
    q,
    ω;
    method = :kpm,
    kpm_m = 80,
    kernel = :jackson,
)
```

For chains that are too long for these two methods, see [S(q, ω) with matrix product states](mps_sqw.md).

Both approaches describe the same spectral structure but use different numerical representations and broadening mechanisms.

```@raw html
<div style="display: flex; gap: 1rem; align-items: flex-start;">
  <div style="width: 50%; text-align: center;">
    <strong>Lanczos</strong><br>
    <img src="../assets/lanczos_xxz_spectra_L20_Sz0.png" style="width:100%;">
  </div>
  <div style="width: 50%; text-align: center;">
    <strong>KPM</strong><br>
    <img src="../assets/kpm_xxz_spectra_L20_Sz0.png" style="width:100%;">
  </div>
</div>
```

## Transverse spectra

By default, `dynamical_structure_factor` measures `Sᶻ`. With `component`, the excitation is a spin flip instead:

| `component` | Spectrum | Operator acting on the state |
| --- | --- | --- |
| `:zz` | `⟨SᶻSᶻ⟩` | `Sᶻ`, keeps the magnetization |
| `:pm` | `⟨S⁺S⁻⟩` | `S⁻`, lowers it by one |
| `:mp` | `⟨S⁻S⁺⟩` | `S⁺`, raises it by one |

```julia
S = dynamical_structure_factor(model, ψ0, q, ω; component = :pm, eta = 0.05)
```

This works with Lanczos, KPM and [at finite temperature](thermal.md). A model with fixed `nup` can be used as it is: the neighbouring sector is built automatically.

For the ground state of a Heisenberg chain without a field, `⟨S⁺S⁻⟩` and `⟨S⁻S⁺⟩` are both twice `⟨SᶻSᶻ⟩`. An anisotropy or a magnetization makes them differ. Energies `ω` are measured from the energy of `ψ0` and include the field. In a fixed sector, `ω` can therefore be negative, unless the field in the model makes that sector the ground state.

The figure shows a 16-site Heisenberg chain magnetized by a field, with 11 spins up. `⟨SᶻSᶻ⟩` has low-energy modes away from `q = π`, at a momentum set by the magnetization. In the transverse spectra, the low-energy mode stays at `q = π`. `⟨S⁺S⁻⟩` also has a peak at `q = 0` at the energy of the field. The script is [`example_transverseSqw.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_transverseSqw.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/transverse_sqw_L16.png"
       alt="Longitudinal and the two transverse dynamical structure factors of a magnetized Heisenberg chain"
       style="width: 100%; max-width: 1500px;">
</div>
```

## Ladders and two-dimensional lattices

[`Ladder`](@ref), [`SquareLattice`](@ref), [`TriangularLattice`](@ref) and [`HoneycombLattice`](@ref) describe a finite cluster, and [`XXZModel`](@ref) turns it into a model. Momenta are then vectors:

```julia
lattice = SquareLattice(4, 4; boundary = :periodic)
model = XXZModel(lattice; nup = 8)
E0, ψ0 = groundstate(model)

S = dynamical_structure_factor(model, ψ0, [(0, 0), (π, 0), (π, π)], ω; eta = 0.05)
S = dynamical_structure_factor(model, ψ0, momenta(lattice), ω; eta = 0.05)
Sq = structure_factor(model, ψ0, momenta(lattice))
```

This works for every method and `component`, and [at finite temperature](thermal.md).

The couplings can differ between bond directions. For a ladder, they are the legs and the rungs:

```julia
ladder = XXZModel(Ladder(8; boundary = :periodic); Jxy = (1, 2), Jz = (1, 2), nup = 8)
E0, ψ0 = groundstate(ladder)
S = dynamical_structure_factor(ladder, ψ0, [(k, π) for k in 2π .* (0:7) ./ 8], ω)
```

For any other geometry, give [`build_model`](@ref) the bonds and the position of each site:

```julia
triangle = build_model(
    3;
    nup = 1,
    hopping = [(1, 2, 0.5), (2, 3, 0.5), (3, 1, 0.5)],
    zz = [(1, 2, 1.0), (2, 3, 1.0), (3, 1, 1.0)],
    positions = [(0, 0), (1, 0), (1/2, √3/2)],
)
```

`S(q, ω)` accepts any momentum, but on a periodic cluster only those from `momenta(lattice)` belong to a symmetry of the model. Others interpolate between them. Exact methods are limited by the number of sites, not by the dimension, so two-dimensional clusters stay small.

The figure shows three Heisenberg antiferromagnets. In the ladder, one flipped rung (a triplon) moves along the legs. It appears at `q⊥ = π` as a sharp mode with its minimum at `q = π`; at `q⊥ = 0`, the weight lies in excitations of higher energy. On the square lattice, the strongest peak is at `(π, π)`, the momentum of Néel order; it saturates the color scale. On the triangular lattice, `S(q)` is largest at the corners of the Brillouin zone (white), the momenta of 120° order; the peaks are elongated because the 3 × 6 cluster is. The script is [`example_lattices.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_lattices.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/lattices.png"
       alt="Dynamical structure factor of a ladder and a square lattice, and static structure factor of a triangular lattice"
       style="width: 100%; max-width: 1000px;">
</div>
```

## Static structure factor

The static structure factor is available through [`structure_factor`](@ref):

```julia
Sq = structure_factor(model, ψ0)
```

For a chain, this returns a dictionary with the momenta `2πn/L` as keys. `structure_factor(model, ψ0, q)` returns a vector for the momenta you choose, in any geometry.

## Momentum grid

For chains, the discrete lattice momenta can be obtained with:

```julia
q = momenta(model)
```

The returned values correspond to the lattice momenta compatible with the system size. For ladders and two-dimensional lattices, use `momenta(lattice)`.
