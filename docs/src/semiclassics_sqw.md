# S(q, ω) at high temperature

At infinite temperature, DTWA and cTWA give `S(q, ω)` for thousands of spins, in any geometry:

```julia
using SpinDynamics

lattice = SquareLattice(32, 32; boundary = :periodic)
model = XXZModel(lattice; basis = false)
q = [(π, 0), (π, π)]
ω = range(0, 4; length = 101)

S = dynamical_structure_factor(model, q, ω; β = 0, method = :dtwa, samples = 8000)
S = dynamical_structure_factor(model, q, ω; β = 0, method = :ctwa, cluster_size = 2)
```

This complements [matrix product states](mps_sqw.md), which reach large one-dimensional systems at zero temperature. Build the model without `nup`, because the average runs over all magnetizations. `component = :pm` and `:mp` give the transverse spectra.

## What infinite temperature means

At ``\beta = 0``, all ``2^L`` states are equally likely. In practice this describes temperatures well above the couplings, ``k_B T \gg J``, as in nuclear magnetic resonance and in many experiments with cold atoms. There is no order, but the spins still move, and `S(q, ω)` shows how: how fast a spin pattern of wavelength ``2\pi/q`` decays, and whether it oscillates on the way.

The spectrum is again the Fourier transform of a correlation function in time, now averaged over all states:

```math
S(q, \omega) = \frac{1}{2\pi} \int_{-\infty}^{\infty} dt \, e^{i \omega t} \, C(q, t),
\qquad
C(q, t) = \frac{1}{2^L} \, \mathrm{Tr} \big[ O_q^\dagger(t) \, O_q \big],
\qquad
O_q = \frac{1}{\sqrt{L}} \sum_j e^{i q \cdot r_j} O_j .
```

For `:zz`, the spectrum is symmetric in ``\omega``: the system gives up energy as easily as it absorbs it.

## From quantum spins to random classical spins

The truncated Wigner approximation replaces the trace by an average over random classical spins ``\mathbf{s}_j``:

```math
C(q, t) \approx \overline{ O_q^\mathrm{cl}(t)^* \; O_q^\mathrm{cl}(0) } .
```

1. **Sample.** Each component of each spin is ``+\tfrac12`` or ``-\tfrac12`` at random.
2. **Evolve.** Each spin precesses in the field of its neighbours, ``\dot{\mathbf{s}}_j = \mathbf{B}_j \times \mathbf{s}_j`` with ``\mathbf{B}_j = \partial H / \partial \mathbf{s}_j``.
3. **Correlate.** Multiply the spin pattern at time ``t`` with the one at time 0, and average over the samples.

Three facts make infinite temperature the natural case for this method:

- **The start is exact.** Without interactions between the spins in the initial state, nothing has to be approximated at ``t = 0``. The random spins reproduce ``\mathrm{Tr}[S^a_i S^b_j] / 2^L = \tfrac14 \delta_{ij} \delta_{ab}``.
- **The order of the operators does not matter.** Classical variables can only describe the symmetric product ``\tfrac12 (AB + BA)``. In general that differs from ``AB``, but under the trace ``\mathrm{Tr}[AB] = \mathrm{Tr}[BA]``, so nothing is lost.
- **Only the motion is approximated.** In the exact equations, the field ``\mathbf{B}_j`` and the spin ``\mathbf{s}_j`` can become entangled. DTWA replaces the product of operators by the product of their classical values. This is good at short times and when many neighbours contribute to the field.

## What clusters add

cTWA treats groups of `cluster_size` neighbouring sites exactly. Its classical variables are the values of all ``4^n`` operators of a cluster with ``n`` sites, not only of the single spins. At infinite temperature, all of these variables are random and uncorrelated with equal variance, which both kinds of `sampling` reproduce.

If one cluster covers the whole system, the result is exact apart from the statistical error. Smaller clusters capture the fast motion inside a cluster, which dominates `S(q, ω)` at large ``\omega``. The price is that they break the translation symmetry of the lattice, since bonds inside a cluster are treated differently from bonds between clusters.

## Resolution and errors

As for the other methods, `eta` is the standard deviation of a Gaussian broadening, and the evolution time is proportional to `1 / eta`. The statistical error decreases as ``1/\sqrt{\text{samples}}``. The error of the approximation does not: compare values of `cluster_size`, or compare a small system with `method = :typicality`, which is exact.

For a check, the integral over all energies does not depend on ``q``. It is ``\tfrac14`` for `:zz` and ``\tfrac12`` for `:pm` and `:mp`.

## Example

The script is [`example_semiclassicsSqw.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_semiclassicsSqw.jl). All systems are Heisenberg models with ``J = 1``.

- **Left:** a chain is the hardest case, because each spin has only two neighbours. DTWA finds the right range of energies, but smooths the maximum near ``\omega = 1.75``; the largest error is about 20% of the height of the spectrum. Clusters of two sites hardly help, and clusters of four sites reduce the error to about 13%.
- **Middle:** on a square lattice with four neighbours per spin, DTWA is closer, with a largest error of about 9%. Clusters of three sites do not improve it (12%).
- **Right:** a lattice of 1024 spins took about two minutes on four cores with 8000 samples. At small ``q``, the weight is concentrated near ``\omega = 0``: the total magnetization is conserved, so long-wavelength patterns can only decay slowly. At ``(\pi, \pi)``, neighbouring spins can exchange directly, and the spectrum is broad.

```@raw html
<div style="text-align: center;">
  <img src="../assets/semiclassics_sqw.png"
       alt="DTWA and cluster TWA compared with exact infinite-temperature spectra of a chain and a square lattice, and the spectrum of a 32 by 32 square lattice"
       style="width: 100%; max-width: 1700px;">
</div>
```

## Why not at zero temperature?

Both methods start from random spins that are independent of each other, or of the spins in other clusters. The ground state of an antiferromagnet is entangled, so it has no such description. The equations of motion would also not keep it stationary, and sharp features such as the spinon continuum would be lost. Use [Lanczos or KPM](spectroscopy.md) for small systems and [matrix product states](mps_sqw.md) for long chains. At finite temperature, small systems can be treated with [quantum typicality](thermal.md).

## References

- J. Wurtz and A. Polkovnikov, *Quantum hydrodynamics in spin chains with phase space methods*, [Phys. Rev. E 101, 052120 (2020)](https://arxiv.org/abs/1808.08977): spectral functions and diffusion at infinite temperature with cTWA.
- J. Schachenmayer, A. Pikovski and A. M. Rey, *Many-body quantum spin dynamics with Monte Carlo trajectories on a discrete phase space*, [Phys. Rev. X 5, 011022 (2015)](https://arxiv.org/abs/1408.4441): DTWA.
