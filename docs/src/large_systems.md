# Large exact calculations

The number of basis states grows by almost a factor of four with every two spins. How far exact methods reach depends on the symmetries of the model, because each symmetry divides the basis into sectors that can be treated one at a time.

- With a fixed magnetization (`nup`) only, about 28 to 30 spins fit on a laptop and 34 on a large server.
- With translations, reflection and spin flip as well, a ground state with 36 spins takes minutes on 4 cores. The energy of 40 spins fits in 16 GB of memory.

## Symmetry sectors

[`SymmetricModel`](@ref) restricts a model to given eigenvalues of its symmetries. Build the model with `basis = false`, because its own basis is not needed:

```julia
using SpinDynamics

L = 32
model = XXZChain(L; nup = L ÷ 2, boundary = :periodic, basis = false)
sector = SymmetricModel(model; momentum = 0, reflection = 1, spinflip = 1)

E0, ψ0 = groundstate(sector)
```

This sector has 4.7 million basis states instead of 601 million.

Energies from different sectors can be compared to find the ground state of the model. For the antiferromagnetic Heisenberg chain with an even number of sites, it is in this sector:

| `L` | `momentum` | `reflection` | `spinflip` |
| --- | --- | --- | --- |
| multiple of 4 | `0` | `1` | `1` |
| other even `L` | `π` | `-1` | `-1` |

The state `ψ0` holds one number per basis state of the sector. These functions accept it:

```julia
q = momenta(sector)
S = dynamical_structure_factor(sector, ψ0, q, 0:0.01:4; eta = 0.05)
Sq = structure_factor(sector, ψ0, q)
```

`S(q, ω)` works with every `component`, with Lanczos and with `method = :kpm`. The excitations have another momentum, so their sector is built for each `q`. It is about twice as large as the one of the ground state, because a general momentum has no reflection symmetry, and its vectors are complex.

[`time_evolve`](@ref) and [`loschmidt_echo`](@ref) also work, for initial states with the symmetry. Models with the same `L`, `nup` and symmetries share a basis, so the ground state of one can be evolved with another:

```julia
quenched = XXZChain(L; Jz = 0.2, nup = L ÷ 2, boundary = :periodic, basis = false)
after = SymmetricModel(quenched; momentum = 0, reflection = 1, spinflip = 1)
P = loschmidt_echo(after, ψ0, 0:0.1:5)
```

For any other function of the package, [`expand_state`](@ref) converts the state to the basis of an ordinary model, if that fits in memory.

### Lattices and other symmetries

For a periodic lattice, pass the lattice and one of its momenta:

```julia
lattice = SquareLattice(6, 4; boundary = :periodic)
model = XXZModel(lattice; nup = 12, basis = false)
sector = SymmetricModel(model; lattice, momentum = [0, 0], spinflip = 1)
```

Any permutation of the sites that leaves the model unchanged can be added with `symmetries`, as a pair `permutation => eigenvalue`. For example, this adds the reflection of the lattice in the x direction:

```julia
index = LinearIndices((4, 6))       # sites are numbered along y first
mirror = vec([index[y, 7 - x] for y in 1:4, x in 1:6])
sector = SymmetricModel(model; lattice, momentum = [0, 0], spinflip = 1,
                        symmetries = [mirror => 1])
```

## What supports symmetry sectors

| Calculation | `SymmetricModel` |
| --- | --- |
| `groundstate` with Lanczos | yes |
| `structure_factor`, `dynamical_structure_factor` with Lanczos and KPM | yes |
| `time_evolve`, `loschmidt_echo` | yes, for initial states in the sector |
| `magnetization_per_site`, `entanglement_entropy` and other observables | after `expand_state` |
| Finite temperature, [`DrivenModel`](@ref), Floquet functions | no |
| Matrix product states, `dtwa`, `ctwa` | do not use the many-body basis |

## When symmetries do not help

- **Open boundaries** leave only reflection and spin flip, a factor of 4 instead of `4L`.
- **Random fields or couplings** leave only the magnetization.
- **A longitudinal field, or `nup` other than `L/2`,** removes the spin flip. Translations and reflection remain.
- **A [Dzyaloshinskii–Moriya interaction](dm.md)** removes the spin flip, and in a uniform chain also the reflection. Translations remain, with complex vectors.
- **Dynamics from a domain wall** breaks all of these symmetries, whatever the model. A Néel state is a sum of states with momentum 0 and `π`, so it is not in one sector either.

Without symmetries, use an ordinary `Model` with `nup`, or [matrix product states](mps.md) for long chains.

## Which computer for which size

### Memory

These numbers are **estimates** for the ground state and its energy at `nup = L ÷ 2`, in GiB. Add about half a GiB for Julia itself.

| `L` | `nup` only | all symmetries | all symmetries, energy only, `Float32` | `S(q, ω)`, all symmetries |
| --- | --- | --- | --- | --- |
| 28 | 1.2 | < 0.1 | < 0.1 | < 0.1 |
| 30 | 4.6 | < 0.1 | < 0.1 | 0.1 |
| 32 | 18 | 0.1 | 0.1 | 0.5 |
| 34 | 70 | 0.5 | 0.2 | 1.7 |
| 36 | 270 | 1.7 | 0.8 | 6.2 |
| 38 | 1100 | 6.3 | 2.8 | 23 |
| 40 | 4100 | 23 | 10 | 85 |
| 42 | – | 87 | 39 | 320 |
| 44 | – | 320 | 140 | 1200 |

"All symmetries" means translations, reflection and spin flip of a periodic chain. For other cases, take the number of basis states `N`: an ordinary model needs `32N` bytes, and a sector `29N` bytes if its vectors are real, or `53N` if they are complex. `N` is about `binomial(L, nup)` divided by the number of symmetry operations.

So for a periodic chain:

- **Laptop with 16 GB:** ground states up to 38 sites, the energy up to 40, `S(q, ω)` up to 36.
- **Workstation with 128 GB:** ground states up to 42 sites, `S(q, ω)` up to 40.
- **Server with 512 GB:** ground states up to 44 sites, `S(q, ω)` up to 42.

Beyond that, a calculation must be distributed over several computers, which this package does not do.

### Time

These numbers are **measured** for the periodic Heisenberg chain with all symmetries, on a machine with 4 cores and 15 GB of memory. The peak memory is that of the whole process. Only the energy was computed, which needs two vectors.

| `L` | Basis states | Building the basis | Applying `H` once | Peak memory | Result |
| --- | --- | --- | --- | --- | --- |
| 32 | 4.7 million | 1.7 s | 0.9 s | 0.8 GB | exact energy to 12 digits after 23 steps |
| 36 | 63 million | 17 s | 22 s | 2.2 GB | exact energy to 12 digits after 25 steps, 9 minutes |
| 40 | 862 million | 280 s | 8 minutes | 11.6 GB | stopped after 5 steps; not converged, error `3e-4` |

The exact energies come from the Bethe ansatz. The run with 40 sites used `precision = Float32`. At this rate, 15 to 25 steps take 2 to 3.5 hours (estimate).

`S(q, ω)` of 32 sites at 17 momenta, with `lanc_m = 50`, took 25 minutes and at most 1.8 GB.

All cores of one computer are used if Julia is started with `--threads=auto`. The time per step should decrease with the number of cores, but this was not measured beyond 4 cores.

```@raw html
<div style="text-align: center;">
  <img src="../assets/large_systems.png"
       alt="Memory against system size, error of the ground-state energy against Lanczos steps, and S(q, ω) of 32 spins"
       style="width: 100%; max-width: 1500px;">
</div>
```

- **Left:** memory for the ground state. Dashed lines are estimates, and points are measured.
- **Middle:** error of the energy after each Lanczos step. The run with 40 sites was stopped after 5 steps.
- **Right:** `S(q, ω)` of 32 sites. The dashed lines are the edges of the two-spinon continuum of the infinite chain. The strongest peaks saturate the color scale.

The script is [`example_large_systems.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_large_systems.jl).

## Saving memory and time

- `groundstate(sector; vector = false)` returns only the energy. It needs half the time and two vectors instead of three.
- `groundstate(sector; precision = Float32)` halves the memory of the vectors. The energy is then accurate to about 6 or 7 digits.
- `groundstate(sector; start = f)` starts from a guess instead of a random vector. `f(s)` returns an approximate amplitude for the basis state `s`, whose bit `i - 1` is 1 if spin `i` points up. The runs above started from the ground state of the Haldane–Shastry chain; the script contains the function.
- For large systems, check that the energy is converged: a larger `lanc_m` must not change it. The default is `lanc_m = 100`. `groundstate` warns if the state is far from converged.

