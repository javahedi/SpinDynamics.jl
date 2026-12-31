# Dzyaloshinskii–Moriya interaction

In materials without inversion symmetry, spin–orbit coupling adds an interaction that twists neighbouring spins. For a vector along ``z``,

```math
H_{DM} = \sum D_{ij}\, \hat z\cdot(\mathbf S_i\times\mathbf S_j)
       = \sum D_{ij}\,(S^x_iS^y_j - S^y_iS^x_j)
       = \sum \frac{iD_{ij}}{2}\,(S^+_iS^-_j - S^-_iS^+_j).
```

For chains and lattices, use `D`:

```julia
using SpinDynamics

model = XXZChain(16; Jz = 0.8, D = 0.5, nup = 8, boundary = :periodic)

lattice = SquareLattice(4, 4)
model2d = XXZModel(lattice; D = (0.5, 0.0), nup = 8)   # only along one direction
```

For any other bonds, use `dm` in [`build_model`](@ref):

```julia
L = 14
model = build_model(
    L;
    hopping = long_range_hopping(L, (i, j) -> 0.5 / (j - i)^2),
    dm = long_range_hopping(L, (i, j) -> 0.3 / (j - i)^2),
    nup = 7,
)
```

- **Direction:** a bond `(i, j, D)` points from `i` to `j`, and `(j, i, D)` has the opposite sign. With `D` in `XXZChain` or `XXZModel`, bonds point along the directions of the lattice.
- **Conventions:** `hopping = J` stands for ``2J(S^x_iS^x_j + S^y_iS^y_j)``, but `dm = D` for ``D(S^x_iS^y_j - S^y_iS^x_j)``, without the factor of 2.
- **Magnetization:** ``S^z`` is conserved, so `nup` works. Only vectors along ``z`` are supported; ``D`` along ``x`` or ``y`` is not.
- **State vectors are complex,** also for ground states. They need twice the memory of real ones.

## What it works with

All methods accept these models: Lanczos, KPM, time evolution, [ramps and drives](driven.md) with `D` as a function of time, finite temperature, [matrix product states](mps.md), and [DTWA and cluster TWA](semiclassics.md).

For [symmetry sectors](large_systems.md), use translations. ``H_{DM}`` changes sign under spin flip, and in a uniform chain also under reflection, so [`SymmetricModel`](@ref) rejects these two. (Their product is a symmetry, but it is not implemented.) The ground state of a ring with ``D`` can have any momentum:

```julia
model = XXZChain(16; D = 0.5, nup = 8, boundary = :periodic)
energies = [first(groundstate(SymmetricModel(model; momentum = q); vector = false))
            for q in momenta(model)]
```

## When it changes the physics

In an open chain with nearest neighbours only, a rotation of the spins about ``z`` by an angle that grows along the chain removes ``D``. The chain has the same energies as one without ``D`` and with

```math
J_{xy} \to \sqrt{J_{xy}^2 + D^2}.
```

``D`` then has no effect on ``S^z`` when the initial state is a product of up and down spins. It does have one in a ring, where the rotation generally does not fit; with longer-range couplings; and in the transverse spectra, whose momenta it shifts.

The figure shows this for ``J_{xy} = D = 1``. On the left and in the middle, one spin of a polarized chain is flipped. With nearest neighbours it spreads symmetrically. With couplings ``1/r^2`` it prefers one direction: at the last time, 35% of the probability is on the left and 61% on the right. The spectrum on the right differs between ``q`` and ``-q``.

```@raw html
<div style="text-align: center;">
  <img src="../assets/dm.png"
       alt="Spreading of one flipped spin with nearest-neighbour and long-range couplings, and the transverse spectrum of a ring with DM interaction"
       style="width: 100%; max-width: 1500px;">
</div>
```

Run `examples/example_dm.jl` to reproduce it.
