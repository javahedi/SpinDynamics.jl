# Transverse field and the Kibble–Zurek mechanism

A phase transition that is crossed in a finite time leaves defects behind, however slowly it is crossed. The Kibble–Zurek mechanism explains why, and predicts how the number of defects depends on the speed. This page explains the idea and shows it in the transverse-field Ising chain.

## Transverse field

All model constructors accept a field along ``x``. For a uniform field, use `hx`:

```julia
using SpinDynamics

model = XXZChain(12; Jxy = 0.0, Jz = -1.0, hx = 0.5, boundary = :periodic)
E0, ψ0 = groundstate(model)
```

With `Jxy = 0` this is the transverse-field Ising chain. Written with ``J = -J_z > 0``, its Hamiltonian is

```math
H = -J \sum_i S^z_i S^z_{i+1} + h_x \sum_i S^x_i .
```

For a field that varies from site to site, pass `transverse_field` to [`build_model`](@ref). [`XXZModel`](@ref) also accepts `hx`, and in [`XXZChain`](@ref) it can be a function of time.

A transverse field flips single spins, so the magnetization is not conserved. Build the model without `nup`; the exact methods then need all ``2^L`` states.

## The transition

The coupling ``J`` and the field ``h_x`` compete. It is convenient to measure the field by

```math
g = \frac{2 h_x}{J} .
```

- For ``g > 1`` the field wins. Each spin aligns with the field, and ``S^z`` has no order. This is the paramagnet.
- For ``g < 1`` the coupling wins. The spins align with each other, all up or all down along ``z``. This is the ferromagnet.

At ``g = 1`` there is a second-order (continuous) quantum phase transition.

## Critical slowing down

Two things happen as ``g`` approaches 1.

**The correlation length diverges.** Spins closer than the correlation length ``\xi`` fluctuate together, and

```math
\xi \sim |g - 1|^{-\nu}, \qquad \nu = 1 .
```

At the critical point, correlations no longer decay exponentially but as a power of the distance, so there are correlated regions of every size. This does not mean that all spins do the same thing. It means that a small disturbance at one site has an effect very far away, and that the system responds collectively.

**The response becomes slow.** A large correlated region needs a long time to rearrange, because the news has to travel across it. In a quantum system, the response time is set by the energy gap ``\Delta`` to the lowest excitation:

```math
\frac{1}{\Delta} \sim \xi^{z} \sim |g - 1|^{-z\nu}, \qquad z = 1 .
```

For this chain the gap is known exactly, ``\Delta = \frac{J}{2} |g - 1|``. It closes at the transition, and the response time becomes infinite.

## Why a ramp leaves defects

Now lower the field at a constant rate, so that the transition is crossed at ``t = 0``:

```math
g(t) = 1 - \frac{t}{\tau} .
```

The ramp time ``\tau`` is large for a slow ramp. At time ``t``, two times compete: the response time ``1/\Delta`` of the system, and the time ``|t|`` that is left until the transition.

1. **Far from the transition**, the system responds quickly and follows its ground state. The evolution is adiabatic.
2. **Close to the transition**, the response time is longer than the time that is left. The system cannot keep up, and its state is roughly frozen.
3. **On the other side**, the system responds again, but it starts from the frozen state and not from the new ground state.

The system freezes when both times are equal, ``1/\Delta(\hat t) = \hat t``. For the Ising chain,

```math
\frac{2 \tau}{J \hat t} = \hat t
\quad\Rightarrow\quad
\hat t = \sqrt{\frac{2 \tau}{J}},
\qquad
\hat \xi \approx \frac{1}{|g(\hat t) - 1|} = \sqrt{\frac{J \tau}{2}} ,
```

with ``\hat \xi`` the correlation length, in lattice spacings, at that moment.

In the ferromagnet, each region must choose between up and down. Regions further apart than ``\hat \xi`` have not had time to agree, so they choose independently. Where two different choices meet, there is a **kink**, or domain wall:

```
↑ ↑ ↑ ↑ ↑ | ↓ ↓ ↓ ↓ | ↑ ↑ ↑ ↑ ↑ ↑
        kink      kink
```

So there is about one kink per length ``\hat \xi``, and the density of kinks is

```math
n \sim \frac{1}{\hat \xi} \sim \tau^{-1/2} .
```

A ramp that is four times slower leaves half as many kinks. Because the gap closes completely, no finite ramp in an infinite system is slow enough to leave none.

The same argument works for any continuous transition. For point-like defects in ``d`` dimensions,

```math
n \sim \tau^{-d \nu / (1 + z \nu)} ,
```

which gives ``1/2`` here, with ``d = \nu = z = 1``. The exponent depends only on the universality class of the transition and not on the details of the model.

The argument only gives the power law. For the Ising chain, an exact solution also gives the prefactor for slow ramps. In the units of this package,

```math
n = \frac{1}{2\pi} \sqrt{\frac{2}{J \tau}} .
```

## Running a ramp

Pass the field as a function of time. This ramp starts in the paramagnet at ``g = 2`` and ends at ``g = 0``:

```julia
using LinearAlgebra

L, J, τ = 12, 1.0, 4.0
g(t) = 2 - t / τ
H = XXZChain(L; Jxy = 0.0, Jz = -J, hx = t -> g(t) * J / 2, boundary = :periodic)

E0, ψ0 = groundstate(H(0.0))
ψ = time_evolve(H, ψ0, 2τ)
```

At the end only the Ising coupling is left. Each kink costs an energy ``J/2``, so the energy counts the kinks:

```julia
E = real(dot(ψ, apply_H!(similar(ψ), ψ, H(2τ))))
kinks_per_bond = 1 / 2 + 2E / (J * L)
```

For longer chains, use a matrix product state. TDVP needs a constant Hamiltonian, so replace the ramp by many small steps, each with the field at its middle:

```julia
using ITensorMPS

L = 60
H = XXZChain(L; Jxy = 0.0, Jz = -J, hx = t -> g(t) * J / 2, basis = false)
E0, ψ = groundstate(H(0.0); method = :dmrg)

dt = 0.2
for k in 1:round(Int, 2τ / dt)
    global ψ = time_evolve(H((k - 1 / 2) * dt), ψ, dt; dt)
end

middle = 15:45      # away from the ends of the chain
C = real(correlation_matrix(ψ, "Sz", "Sz"; sites = middle))
kinks_per_bond = 1 / 2 - 2 * sum(diag(C, 1)) / (length(middle) - 1)
```

Check that the result does not change with a smaller `dt`.

## Result

```@raw html
<div style="text-align: center;">
  <img src="../assets/kibble_zurek.png"
       alt="Response time against time to the transition, density of kinks during ramps, and density of kinks after the ramp against the ramp time"
       style="width: 100%; max-width: 1200px;">
</div>
```

- **Left:** the response time and the time to the transition, for ``\tau = 8``. They cross at ``\hat t = 4``, and the system is frozen in between.
- **Middle:** the density of kinks during the ramp of a 60-site chain. A slow ramp follows the ground state (dashed) until it gets close to the transition, then falls behind and keeps too many kinks. For ``g > 0`` the ground state itself contains some kinks, because the field flips spins; at ``g = 0`` it has none, and everything that is left was produced by the ramp.
- **Right:** the density of kinks after the ramp. The 60-site chain agrees with the exact solution of the infinite chain, and from about ``\tau = 8`` on both follow the Kibble–Zurek law.

The figure also shows where the law does not apply:

- **Fast ramps.** For small ``\tau`` the system is already frozen when the ramp starts, and the density depends on the starting point.
- **Short chains.** A finite chain always has a gap. Once ``\hat \xi`` is comparable to ``L``, the ramp is adiabatic and the number of kinks drops exponentially. For a periodic chain this starts at about ``J\tau \approx 2L^2/\pi^3``, which is 9 for ``L = 12``. A power law fitted to a short chain at large ``\tau`` therefore gives a wrong exponent.

The script is [`example_kibble_zurek.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_kibble_zurek.jl).

## Why not the XXZ chain?

The XXZ chain also has a transition, at ``J_z = J_{xy}``, and [Ramps and Floquet driving](driven.md) shows a ramp through it. It is a poor test of the Kibble–Zurek law, for two reasons. The transition is of Berezinskii–Kosterlitz–Thouless type, where ``\xi`` grows exponentially instead of as a power, so there is no simple exponent. And the whole region ``|J_z| < J_{xy}`` is gapless, so a ramp that starts there is never adiabatic in an infinite system.

## References

- T. W. B. Kibble, *Topology of cosmic domains and strings*, J. Phys. A **9**, 1387 (1976).
- W. H. Zurek, *Cosmological experiments in superfluid helium?*, Nature **317**, 505 (1985).
- W. H. Zurek, U. Dorner and P. Zoller, *Dynamics of a quantum phase transition*, Phys. Rev. Lett. **95**, 105701 (2005), [arXiv:cond-mat/0503511](https://arxiv.org/abs/cond-mat/0503511).
- J. Dziarmaga, *Dynamics of a quantum phase transition: exact solution of the quantum Ising model*, Phys. Rev. Lett. **95**, 245701 (2005), [arXiv:cond-mat/0509490](https://arxiv.org/abs/cond-mat/0509490).
- A. del Campo and W. H. Zurek, *Universality of phase transition dynamics: topological defects from symmetry breaking*, Int. J. Mod. Phys. A **29**, 1430018 (2014), [arXiv:1310.1600](https://arxiv.org/abs/1310.1600).
