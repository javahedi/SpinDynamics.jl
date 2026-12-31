# Dynamical quantum phase transitions

An ordinary phase transition happens when a parameter such as the temperature or a field reaches a critical value. A dynamical quantum phase transition happens at a critical *time*: the parameters are changed once, suddenly, and then a quantity that describes the evolving state becomes non-analytic at certain moments. This page explains the idea and shows it in the transverse-field Ising chain.

## The idea

Prepare the ground state ``|\psi_0\rangle`` of one Hamiltonian and suddenly switch to another one, ``H``. This is a quantum quench. The amplitude to find the system back in its initial state after a time ``t`` is the Loschmidt amplitude

```math
G(t) = \langle \psi_0 | e^{-iHt} | \psi_0 \rangle ,
```

and the probability ``P(t) = |G(t)|^2`` is the Loschmidt echo.

``G(t)`` looks like a partition function ``Z(\beta) = \mathrm{Tr}\, e^{-\beta H}``, with an imaginary inverse temperature ``it`` and with boundary states in place of the trace. In equilibrium, ``Z`` is exponential in the system size, the free energy per site is ``-\log(Z) / (\beta L)``, and a phase transition is a point where it is not analytic. Do the same here. ``P(t)`` is exponentially small in ``L``, and its rate function

```math
\lambda(t) = -\lim_{L \to \infty} \frac{1}{L} \log P(t)
```

plays the role of the free energy. A **dynamical quantum phase transition** is a time at which ``\lambda(t)`` is not analytic. In one dimension this is usually a kink.

## Critical times of the Ising chain

Take the chain of [Transverse field and the Kibble–Zurek mechanism](kibble_zurek.md),

```math
H = -J \sum_i S^z_i S^z_{i+1} + h_x \sum_i S^x_i , \qquad g = \frac{2 h_x}{J} ,
```

which has its equilibrium transition at ``g = 1``, and change the field from ``g_0`` to ``g_1``. The periodic chain maps to free fermions, and each pair of momenta ``(k, -k)`` is an independent two-level system, a small spin that precesses with frequency ``2\varepsilon_k``, where ``\varepsilon_k = \frac{J}{2} \sqrt{1 + g_1^2 - 2 g_1 \cos k}``. If ``\theta_k`` is the angle between the directions of the effective field before and after the quench,

```math
\lambda(t) = -\frac{1}{2\pi} \int_0^\pi dk \, \log\left[ 1 - \sin^2\theta_k \, \sin^2(\varepsilon_k t) \right] .
```

The logarithm diverges if one small spin becomes orthogonal to its initial state. That needs an angle ``\theta_k = \pi/2``, which happens at

```math
\cos k^* = \frac{1 + g_0 g_1}{g_0 + g_1} ,
```

and it then happens periodically, at the critical times

```math
t_n = \frac{\pi}{\varepsilon_{k^*}} \left( n + \frac{1}{2} \right), \qquad n = 0, 1, 2, \ldots
```

For positive fields, a solution ``k^*`` exists only if ``g_0`` and ``g_1`` are on opposite sides of ``g = 1``. In this chain, the quench has to cross the equilibrium transition.

## Computing the rate function

[`loschmidt_echo`](@ref) returns ``P(t)``, and [`rate_function`](@ref) turns it into ``\lambda(t)``:

```julia
using SpinDynamics

L = 12
ising(g) = XXZChain(L; Jxy = 0.0, Jz = -1.0, hx = g / 2, boundary = :periodic)

E0, ψ0 = groundstate(ising(2.0))
times = 0:0.05:12
P = loschmidt_echo(ising(0.2), ψ0, times)
λ = rate_function(P, L)
```

In a short chain the kinks are not sharp. Its momenta are discrete, so depending on ``L`` the curve is rounded at the critical time, or has a peak that is too high if one momentum is close to ``k^*``. Compare several lengths before you call a feature a transition.

## Degenerate ground states

At ``g < 1`` the ferromagnet has two ground states. If the system starts in one of them, for example with all spins up, the natural question is whether it returns to *either* of them. Pass both as `targets`, and their probabilities are added:

```julia
model = ising(2.0)
up = polarized_state(model)
down = polarized_state(model; up = false)
P = loschmidt_echo(model, up, times; targets = (up, down))
```

This also shows what the kink means. Each probability is exponentially small with its own rate, ``P_\uparrow \sim e^{-L \lambda_\uparrow}`` and ``P_\downarrow \sim e^{-L \lambda_\downarrow}``. In the sum, the larger one wins by an exponential factor, so

```math
\lambda(t) = \min\left( \lambda_\uparrow(t), \lambda_\downarrow(t) \right) .
```

A kink appears when the two curves cross. It is the same mechanism as in a first-order transition, where two free energies cross.

The same keyword works for other models with degenerate ground states, such as a quench of the XXZ chain from the Néel state, with both Néel states as targets.

## Long chains

With ITensorMPS.jl the same function takes matrix product states:

```julia
using ITensorMPS

L = 100
model = XXZChain(L; Jxy = 0.0, Jz = -1.0, hx = 1.0, basis = false)
up = polarized_state(MPS, model)
down = polarized_state(MPS, model; up = false, sites = siteinds(up))
P = loschmidt_echo(model, up, 0:0.1:6; targets = (up, down), dt = 0.1)
λ = rate_function(P, L)
```

Because all Hamiltonians of this package are real, ``\langle\phi|e^{-iHt}|\psi_0\rangle`` is computed from two states that are each evolved only to ``t/2``. This needs much less entanglement. The initial state and the targets must be real too, as product states and DMRG ground states are.

``P(t)`` can be as small as ``10^{-23}`` here. Check that ``\lambda`` does not change with a smaller `cutoff` and `dt`.

## Result

```@raw html
<div style="text-align: center;">
  <img src="../assets/dqpt.png"
       alt="Rate function of two quenches of the infinite chain, and rates of the return probabilities to two states in 100-site chains"
       style="width: 100%; max-width: 1200px;">
</div>
```

- **Left:** the infinite chain. The quench across the critical point has kinks at the critical times ``t_n`` (dotted). The quench within the paramagnet has none.
- **Middle:** the same quench across the critical point, for 100 sites with open ends. See the next section.
- **Right:** a 100-site chain that starts with all spins up. At the first critical time, all spins down becomes more likely than all spins up, and at the second one it changes back. The more likely of the two follows the exact result for the infinite chain (dashed).

The script is [`example_dqpt.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_dqpt.jl).

## Open ends can hide the kink

In the middle panel, the return to the initial state ``|\psi_0\rangle`` (blue) goes straight through the critical time without a kink. This is not a numerical error: the exact free-fermion solution for open ends gives the same curve.

Here too, two contributions cross at the critical time. The paramagnetic ground state is symmetric under flipping all spins, ``S^z_i \to -S^z_i``, and with open ends this symmetry lets only one of the two contribute, even after the other one has become larger. The second one appears if the final state differs at both ends, ``|\phi\rangle = 4 S^z_1 S^z_L |\psi_0\rangle`` (orange). The smaller of the two rates follows the periodic chain.

So for a quench from the paramagnet, use `boundary = :periodic`, or add ``|\phi\rangle`` to the `targets`. A quench from one of the ferromagnetic states does not have this problem, because that state is not symmetric.

## What a kink does and does not tell you

- **It is not an equilibrium transition.** In this chain, kinks appear exactly when the quench crosses ``g = 1``. In other models they can also appear for a quench within one phase, or be missing for a quench across a transition.
- **It is hard to see in local observables.** ``P(t)`` is a property of the whole state, and it is exponentially small. Quantities such as the magnetization stay smooth.
- **It has been measured.** For short chains ``P(t)`` is still large enough. An experiment with trapped ions observed the crossing of ``\lambda_\uparrow`` and ``\lambda_\downarrow`` in an Ising chain with long-range couplings.

## References

- M. Heyl, A. Polkovnikov and S. Kehrein, *Dynamical quantum phase transitions in the transverse-field Ising model*, Phys. Rev. Lett. **110**, 135704 (2013), [arXiv:1206.2505](https://arxiv.org/abs/1206.2505).
- M. Heyl, *Dynamical quantum phase transitions in systems with broken-symmetry phases*, Phys. Rev. Lett. **113**, 205701 (2014), [arXiv:1403.4570](https://arxiv.org/abs/1403.4570).
- S. Vajna and B. Dóra, *Disentangling dynamical phase transitions from equilibrium phase transitions*, Phys. Rev. B **89**, 161105 (2014), [arXiv:1401.2865](https://arxiv.org/abs/1401.2865).
- F. Andraschko and J. Sirker, *Dynamical quantum phase transitions and the Loschmidt echo: a transfer matrix approach*, Phys. Rev. B **89**, 125120 (2014), [arXiv:1312.4165](https://arxiv.org/abs/1312.4165).
- P. Jurcevic et al., *Direct observation of dynamical quantum phase transitions in an interacting many-body system*, Phys. Rev. Lett. **119**, 080501 (2017), [arXiv:1612.06902](https://arxiv.org/abs/1612.06902).
- M. Heyl, *Dynamical quantum phase transitions: a review*, Rep. Prog. Phys. **81**, 054001 (2018), [arXiv:1709.07461](https://arxiv.org/abs/1709.07461).
