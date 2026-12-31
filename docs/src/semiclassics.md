# Semiclassical dynamics

Truncated Wigner methods sample the quantum fluctuations of an initial product state at random and evolve every sample with classical equations of motion. They are approximate, but they reach far larger systems than exact or matrix-product-state methods, in any geometry and with long-range couplings.

| Method | Dynamics | Use it for |
| --- | --- | --- |
| [`dtwa`](@ref) | every spin is classical | thousands of spins, long-range couplings, higher dimensions |
| [`ctwa`](@ref) | exact inside clusters, classical between them | strong correlations inside small groups of spins, checking `dtwa` |

## Discrete truncated Wigner (DTWA)

```julia
using SpinDynamics

L = 1000
model = XXZChain(L; Jz = 0.5, basis = false)

result = dtwa(model, isodd.(1:L), 0.0:0.1:5.0; samples = 500)

result.spins[3, 1, :]    # ⟨Sᶻ⟩ on site 1 at each time
result.error[3, 1, :]    # its statistical error
```

The initial state is a vector of `Bool` (`true` for up), or a 3 × L matrix with the direction of each spin. For example, all spins along x:

```julia
directions = repeat([1.0, 0.0, 0.0], 1, L)
result = dtwa(model, directions, 0.0:0.1:5.0)
```

`sampling = :gaussian` gives the ordinary truncated Wigner approximation. `correlations = true` also computes `⟨SᶻᵢSᶻⱼ⟩`.

DTWA reproduces the single-spin expectation values of Ising models (`zz` couplings and fields only) exactly, up to the statistical error, when every spin starts along x, y or z.

## Cluster truncated Wigner (cTWA)

```julia
model = XXZChain(100; basis = false)
result = ctwa(model, isodd.(1:100), 0.0:0.1:5.0; cluster_size = 4, samples = 500)
```

Consecutive sites are grouped into clusters, whose internal dynamics is exact. The result becomes exact when one cluster covers the whole system.

The convergence with `cluster_size` is not always steady. For a Néel state in a 12-site Heisenberg chain, clusters of 2 to 4 sites are no better than `dtwa` up to `t = 1`. Compare several sizes instead of relying on one.

The initial fluctuations are sampled from discrete values by default. `sampling = :gaussian` gives the original cTWA; it was less accurate in the same test.

### Disordered systems: choose the clusters

`clusters` sets which sites belong together, in any order and with different sizes, up to 8 sites each. This matters when the couplings are disordered. If the spins sit at random positions, some pairs are very close and flip back and forth much faster than anything else happens. A cluster has to contain such a pair, or its motion is treated classically.

[`rg_clusters`](@ref) finds these pairs with the rule of the strong-disorder renormalization group: take the strongest coupling, make a pair of its two spins, and continue with the remaining spins.

```julia
using Random

N = 100
x = sort(randperm(10N)[1:N])                  # 10% of the lattice sites are filled
J(i, j) = 1 / abs(x[i] - x[j])^3
model = build_model(N; hopping = long_range_hopping(N, (i, j) -> J(i, j) / 2), basis = false)

result = ctwa(model, isodd.(1:N), 0.0:1.0:100.0;
              clusters = rg_clusters(model), samples = 100, pair_entropy = true)

result.pair_entropy[1, 2, :]    # Rényi-2 entropy of sites 1 and 2 at each time
```

The figure compares the methods with the exact result for 12 spins, averaged over 40 random arrangements. The script is [`example_disordered.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_disordered.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/disordered.png"
       alt="Staggered magnetization and pair entropy of a disordered XX chain: exact result, DTWA, cTWA with neighbouring sites and cTWA with RG clusters"
       style="width: 100%; max-width: 1200px;">
</div>
```

With RG clusters, cTWA stays close to the exact curves. With clusters of neighbouring sites, it is better than DTWA but misses part of the oscillation. The pairs work well when the disorder is strong, that is, for low filling and couplings that decay fast. For weak disorder or a clean chain, larger clusters help more. The approach and a systematic comparison are in A. Braemer, J. Vahedi and M. Gärttner, [Phys. Rev. B 110, 054204 (2024)](https://arxiv.org/abs/2407.01682).

## Example

On the left, both methods follow the exact result for a short chain at early times and drift away later. On the right, DTWA evolves 144 spins on a square lattice with dipolar couplings. The script is [`example_semiclassics.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_semiclassics.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/semiclassics.png"
       alt="DTWA and cluster TWA compared with exact evolution, and the total spin of a dipolar XY model on a square lattice"
       style="width: 100%; max-width: 1200px;">
</div>
```

## Dynamical structure factor

`dynamical_structure_factor(model, q, ω; β = 0, method = :dtwa)` computes `S(q, ω)` at infinite temperature. See [S(q, ω) at high temperature](semiclassics_sqw.md).

## How far to trust the results

`error` only measures the statistical error, not the error of the approximation. The approximation is good at short times and gets worse later, especially in nearest-neighbour chains. To judge it, compare several values of `cluster_size`, or compare a small system with [`time_evolve`](@ref).

## Reference

```@docs
dtwa
ctwa
rg_clusters
```

- DTWA: J. Schachenmayer, A. Pikovski and A. M. Rey, [Phys. Rev. X 5, 011022 (2015)](https://arxiv.org/abs/1408.4441)
- cTWA: J. Wurtz, A. Polkovnikov and D. Sels, [arXiv:1804.10217](https://arxiv.org/abs/1804.10217)
- Clusters for disordered systems: A. Braemer, J. Vahedi and M. Gärttner, [arXiv:2407.01682](https://arxiv.org/abs/2407.01682)
- Discrete sampling for clusters: B. Zhu, A. M. Rey and J. Schachenmayer, [arXiv:1905.08782](https://arxiv.org/abs/1905.08782)
