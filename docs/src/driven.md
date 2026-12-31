# Ramps and Floquet driving

A [`DrivenModel`](@ref) is a Hamiltonian that depends on time. It covers ramps, where a coupling moves from one value to another, and periodic (Floquet) drives.

## Time-dependent couplings

For a chain, pass a function of time instead of a number:

```julia
using SpinDynamics

H = XXZChain(12; Jz = t -> 1 + 0.5cos(3t), nup = 6)
ψ0 = neel_state(H(0.0))

ψt = time_evolve(H, ψ0, 10.0)
```

`H(t)` is the ordinary model at time `t`, so it can be used with [`groundstate`](@ref), the initial states and the observables.

For any other geometry or drive, add terms to a static model. Each term is a function of time and the model it multiplies:

```julia
chain = XXZChain(12; Jz = 0.5, nup = 6)
staggered = build_model(12; nup = 6, onsite_field = [(-1.0)^i for i in 1:12])

H = DrivenModel(chain, (t -> cos(4t)) => staggered)
```

The parentheses around `t -> cos(4t)` are needed. All terms must have the same `L` and `nup`. A drive along `x` works in the same way, with `hx` or `transverse_field` and without `nup`; see [Transverse field and the Kibble–Zurek mechanism](kibble_zurek.md).

## Accuracy

The time step adapts to the drive, and `tol` (default `1e-8`) sets the target for the total error. Drives that jump, such as a square wave or a sudden quench, are allowed. If `H(t)` is constant for a long time and then has a short pulse, set `dtmax` below the length of the pulse, so that no step can skip it.

Only Krylov evolution of state vectors supports a `DrivenModel`. TDVP, DTWA and cluster TWA need a constant Hamiltonian.

## Ramps

To record observables during a ramp, evolve from one time to the next with a tuple `(t1, t2)`:

```julia
τ = 20.0
H = XXZChain(12; Jz = t -> 2t / τ, nup = 6)
times = range(0, τ; length = 41)

function ramp(H, times)
    E, ψ = groundstate(H(times[1]))
    correlations = [connected_correlations(ψ, H(times[1]))]
    for k in 2:length(times)
        ψ = time_evolve(H, ψ, (times[k-1], times[k]))
        push!(correlations, connected_correlations(ψ, H(times[k])))
    end
    return correlations
end
```

The figure shows a 12-site chain ramped from `Jz = 0` to `Jz = 2`. A slower ramp stays closer to the ground state and leaves less energy behind. The script is [`example_ramp.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_ramp.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/ramp_L12.png"
       alt="Excess energy during ramps of the Ising coupling, and at the end against the ramp duration"
       style="width: 100%; max-width: 1000px;">
</div>
```

## Floquet driving

For a drive with period `T`, [`stroboscopic`](@ref) evaluates an observable once per period:

```julia
Ω = 4.0
T = 2π / Ω
H = DrivenModel(chain, (t -> cos(Ω * t)) => staggered)

m = stroboscopic(magnetization_per_site, H, ψ0, T, 100)
```

For small systems, [`floquet_spectrum`](@ref) returns the quasienergies and Floquet states:

```julia
small = XXZChain(8; Jz = 0.5, nup = 4)
field = build_model(8; nup = 4, onsite_field = [(-1.0)^i for i in 1:8])
H = DrivenModel(small, (t -> cos(Ω * t)) => field)

quasienergies, states = floquet_spectrum(H, T)
```

The left panel shows a 12-site chain with nearest- and next-nearest-neighbour exchange in an oscillating staggered field. A slow drive heats it towards infinite temperature, while a fast drive leaves its energy almost unchanged over the time shown. The right panel shows one magnon in a tilted potential that oscillates with amplitude `K`. The drive rescales its hopping by the Bessel function `J₀(K/Ω)`, so the band closes at `K/Ω ≈ 2.405`. The script is [`example_floquet.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_floquet.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/floquet.png"
       alt="Energy of driven chains against time for three drive frequencies, and quasienergies of a magnon in a shaken tilt"
       style="width: 100%; max-width: 1000px;">
</div>
```

## Reference

```@docs
DrivenModel
stroboscopic
floquet_operator
floquet_spectrum
```
