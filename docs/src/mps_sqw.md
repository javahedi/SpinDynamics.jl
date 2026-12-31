# S(q, ω) with matrix product states

`S(q, ω)` is what inelastic neutron scattering measures: how strongly the spins absorb momentum `q` and energy `ω`. Exact methods reach about 20 sites, or [about 36 with symmetries](large_systems.md). With matrix product states, SpinDynamics.jl computes it for chains of around 100 sites and for narrow ladders.

```julia
using SpinDynamics, ITensorMPS

model = XXZChain(100; nup = 50, basis = false)
E0, ψ0 = groundstate(model; method = :dmrg)

q = range(0, 2π; length = 101)
ω = range(0, 4; length = 201)
S = dynamical_structure_factor(model, ψ0, q, ω; eta = 0.1)
```

The calculation has three steps: create an excitation at one site and evolve it in time with TDVP, measure the correlations in space and time, and Fourier transform them. The rest of this page explains why this gives `S(q, ω)`, and what limits its accuracy.

## From energies to time

At zero temperature, the dynamical structure factor is a sum over all excited states ``|n\rangle`` that the operator ``O_q`` can reach from the ground state ``|0\rangle``:

```math
S(q, \omega) = \sum_n |\langle n | O_q | 0 \rangle|^2 \, \delta(\omega - E_n + E_0),
\qquad
O_q = \frac{1}{\sqrt{L}} \sum_j e^{i q \cdot r_j} O_j .
```

``O_j`` is ``S^z_j``, ``S^-_j`` or ``S^+_j``, depending on `component`. A long chain has far too many states ``|n\rangle`` to compute them one by one. The way out is to write the delta function as an integral over time:

```math
\delta(\omega - E_n + E_0) = \frac{1}{2\pi} \int_{-\infty}^{\infty} dt \, e^{i (\omega - E_n + E_0) t} .
```

The energies then appear only in the phases ``e^{-i E_n t}`` and ``e^{i E_0 t}``, which are what time evolution with ``H`` produces. The sum over ``n`` is a sum over a complete basis, so it drops out:

```math
S(q, \omega) = \frac{1}{2\pi} \int_{-\infty}^{\infty} dt \, e^{i \omega t} \,
\langle 0 | O_q^\dagger(t) \, O_q | 0 \rangle ,
\qquad
O(t) = e^{i H t} O e^{-i H t} .
```

Written out in sites, this is a Fourier transform in space and time:

```math
S(q, \omega) = \frac{1}{2\pi} \int_{-\infty}^{\infty} dt \, e^{i \omega t} \,
\frac{1}{L} \sum_{j, c} e^{-i q \cdot (r_j - r_c)} \, C_{jc}(t),
\qquad
C_{jc}(t) = \langle 0 | O_j^\dagger(t) \, O_c | 0 \rangle .
```

## What is computed

Since ``|0\rangle`` is an eigenstate, ``\langle 0 | e^{i H t} = e^{i E_0 t} \langle 0 |``, and only one state has to be evolved:

```math
C_{jc}(t) = \langle 0 | \, O_j^\dagger \; e^{-i (H - E_0) t} \, O_c | 0 \rangle .
```

Read from right to left, this is the recipe:

1. ``O_c | 0 \rangle``: disturb the ground state at the site ``c``, the source.
2. ``e^{-i (H - E_0) t}``: let the disturbance spread, using TDVP.
3. ``\langle 0 | O_j^\dagger``: ask how much of it is at site ``j`` at time ``t``.

``C_{jc}(t)`` is the probability amplitude for the disturbance to travel from ``c`` to ``j``. If the excitations are particles with energy ``\varepsilon(q)``, such as magnons, the amplitude oscillates as ``e^{-i \varepsilon(q) t}`` for each momentum, and the Fourier transform has a sharp peak at ``\omega = \varepsilon(q)``. If the disturbance breaks up into several particles that share the momentum, `S(q, ω)` is a broad continuum instead.

Negative times need no extra work: ``C_{jc}(-t) = C_{cj}(t)^*``, so that the contribution of ``-t`` to `S(q, ω)` is the complex conjugate of that of ``t``.

## Finite time and resolution

The evolution stops at a finite time `tmax`. Cutting the integral there would add oscillations to every peak. The correlations are therefore damped smoothly:

```math
S_\eta(q, \omega) = \frac{1}{2\pi} \int_{-t_\mathrm{max}}^{t_\mathrm{max}} dt \,
e^{i \omega t} \, e^{-(\eta t)^2 / 2} \, S(q, t) .
```

Multiplying by a Gaussian in time is the same as convolving with a Gaussian in energy. Each delta function becomes a peak of standard deviation ``\eta``, or full width at half maximum ``2.35\,\eta``. This is the uncertainty relation: to resolve energies ``\eta`` apart, you must evolve for a time of about ``1/\eta``.

By default, `tmax = 4 / eta`, where the damping factor is ``e^{-8} \approx 3 \times 10^{-4}``. Halving `eta` doubles the time, and the cost grows faster than that, because entanglement grows during the evolution.

`eta` is also the width of the Gaussian with `method = :lanczos, broaden = :gauss`. The default broadening of `:lanczos` is Lorentzian, so its peaks have a different shape.

## Which sites to disturb

The double sum over ``j`` and ``c`` needs one time evolution per source ``c``. There are two choices.

**`sources = :center`** is the default. In an infinite chain, all sites are equivalent, so ``C_{jc}`` depends only on ``r_j - r_c`` and one source is enough:

```math
S(q, \omega) \approx \frac{1}{2\pi} \int dt \, e^{i \omega t} \,
\sum_{j} e^{-i q \cdot (r_j - r_c)} \, C_{jc}(t) .
```

The function averages over the sites closest to the center, which are two for an even chain. This describes the infinite chain as long as the disturbance has not reached the edges. If the fastest excitations move at velocity ``v``, that means ``v \, t_\mathrm{max} \lesssim L/2``. The momenta `q` are then not restricted to multiples of ``2\pi/L``.

The approximation can make `S(q, ω)` slightly negative in places. If the sites are not equivalent, use as sources all sites of one unit cell near the center. For example, use one rung of a ladder with three legs:

```julia
ladder = Ladder(31; legs = 3)
model = XXZModel(ladder; nup = 46, basis = false)
E0, ψ0 = groundstate(model; method = :dmrg)
S = dynamical_structure_factor(model, ψ0, [(π, 0), (π, π)], ω; sources = 46:48)
```

**`sources = :all`** uses every site. No approximation is made, and the result is the `S(q, ω)` of the finite system that Lanczos and KPM compute, including its edges. This needs ``L`` time evolutions, so it is mostly useful for checks and for systems without translation symmetry.

The time evolutions of different sources run in parallel. Start Julia with `--threads`, and call `BLAS.set_num_threads(1)` from `LinearAlgebra` so that the two levels of threading do not compete.

## Working with the correlations

The time evolution takes nearly all of the time. To try several `eta`, `q` or `ω`, compute the correlations once:

```julia
C = spin_correlations(model, ψ0; tmax = 40)

S1 = dynamical_structure_factor(model, C, q, ω; eta = 0.1)
S2 = dynamical_structure_factor(model, C, q, ω; eta = 0.2)
```

Add `outputlevel = 1` to see the progress of a long run.

`C.values[j, s, k]` is ``C_{jc}(t)`` for the source `c = C.sources[s]` at the time `t = C.times[k]`. Both functions accept the same `component` values as the exact methods: pass `component = :pm` or `:mp` for the [transverse spectra](spectroscopy.md#Transverse-spectra).

## Checking the accuracy

| Error | Sign of it | Remedy |
| --- | --- | --- |
| Too little time | warning about ringing; oscillations around peaks | larger `eta` or `tmax` |
| Edges | the light cone of `C.values` reaches sites 1 or `L` | larger `L`, larger `eta` |
| Truncation | warning about the bond dimension | larger `maxdim`, smaller `cutoff` |
| Time step | result changes with `dt` | smaller `dt` |
| Ground state | result changes with the DMRG parameters | more sweeps, larger `maxdim` |

Two exact relations are also useful. For `sources = :all`, the integral over all energies is the static correlation at ``t = 0``:

```math
\int_{-\infty}^{\infty} d\omega \, S(q, \omega) = \langle 0 | O_q^\dagger O_q | 0 \rangle .
```

And at zero temperature, no energy can be taken from the ground state, so `S(q, ω)` vanishes for ``\omega < 0`` apart from the broadening. (In a model with fixed `nup` and `component = :pm` or `:mp`, this holds only if the field makes that sector the ground state.)

If ``\langle S^z_j \rangle`` is not zero, the `:zz` spectrum also contains an elastic peak at ``\omega = 0``, as it does for the exact methods.

## Example: spinons in the Heisenberg chain

The figure shows the Heisenberg chain with ``J = 1``. The script is [`example_mpsSqw.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_mpsSqw.jl). It took about 40 minutes on two cores, nearly all of it for the 100-site chain.

- **Left:** the real part of ``C_{jc}(t)`` for 100 sites. The disturbance spreads inside a light cone. Its edges move at the spinon velocity ``v = \pi J / 2`` (dashed), known from the exact solution of the infinite chain. They reach the ends of the chain at ``t \approx 32``, where the damping factor for `eta = 0.1` has dropped below 0.01.
- **Middle:** the Fourier transform. A flipped spin does not move as one particle: it breaks up into two spinons, which share its momentum and energy. The spectrum is therefore a continuum and not a single line. The dashed lines are the exact edges of the two-spinon continuum of the infinite chain, ``\frac{\pi}{2} |\sin q|`` and ``\pi |\sin \frac{q}{2}|``. Most of the weight lies near the lower edge, and the peak at ``q = \pi`` saturates the color scale.
- **Right:** with `sources = :all`, a 12-site chain agrees with Lanczos to about ``10^{-4}``; a smaller `cutoff` brings it closer.

For the 100-site chain, one source computed with `cutoff = 1e-6` instead of `1e-7` changes `S(q, ω)` by at most 0.09, compared with a maximum of 3.7. The most negative value is ``-0.08``. Both effects shrink with a larger `eta`: for `eta = 0.2`, they are 0.02.

```@raw html
<div style="text-align: center;">
  <img src="../assets/mps_sqw_L100.png"
       alt="Correlations spreading in a 100-site Heisenberg chain, the dynamical structure factor, and a comparison with Lanczos for 12 sites"
       style="width: 100%; max-width: 1700px;">
</div>
```

## Reach of the method

The cost is set by entanglement. In a one-dimensional ground state disturbed at one site, entanglement grows slowly, so long times are possible. In wide ladders and two-dimensional lattices, the ground state already needs a bond dimension that grows exponentially with the width, so only narrow systems are practical. Periodic boundaries work, but are slower than open ones; since the center of an open chain already describes the infinite system, open boundaries are the better choice.

This method is for zero temperature. For `S(q, ω)` of small systems in thermal equilibrium, see [Finite temperature](thermal.md).

## References

- S. R. White and I. Affleck, *Spectral function for the S = 1 Heisenberg antiferromagnetic chain*, [Phys. Rev. B 77, 134437 (2008)](https://doi.org/10.1103/PhysRevB.77.134437): `S(q, ω)` from real-time evolution of a disturbance at the center of the chain.
- J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken and F. Verstraete, *Unifying time evolution and optimization with matrix product states*, [Phys. Rev. B 94, 165116 (2016)](https://doi.org/10.1103/PhysRevB.94.165116): the TDVP algorithm.
