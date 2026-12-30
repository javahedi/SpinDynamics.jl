# Entanglement entropy

[`entanglement_entropy`](@ref) measures how strongly one part of the system is entangled with the rest:

```julia
using SpinDynamics

model = XXZChain(16; nup = 8)
E0, ψ0 = groundstate(model)

entanglement_entropy(ψ0, model)                     # half of the chain
entanglement_entropy(ψ0, model; sites = 1:3)        # the first three sites
entanglement_entropy(ψ0, model; sites = [2, 5, 9])  # any set of sites
```

The result is the von Neumann entropy with the natural logarithm, so one singlet across the cut gives `log(2)`. Use `α` for a Rényi entropy:

```julia
entanglement_entropy(ψ0, model; α = 2)
```

The entropy is computed from a singular value decomposition of the state. This is fastest for small subsystems, and with a fixed `nup`, which splits it into smaller blocks.

## Growth in time

The arguments are in the same order as for the other observables, so the entropy can be recorded in the same way, including once per period of a Floquet drive with [`stroboscopic`](@ref):

```julia
function entropy_growth(model, ψ, dt, nsteps)
    S = [entanglement_entropy(ψ, model)]
    for _ in 1:nsteps
        ψ = time_evolve(model, ψ, dt)
        push!(S, entanglement_entropy(ψ, model))
    end
    return S
end

S = entropy_growth(model, neel_state(model), 0.2, 50)
```

The entropy is not an expectation value, so it cannot be used with [`thermal_average`](@ref).

## Matrix product states

With `using ITensorMPS`, the state can also be an `MPS` (see [Matrix product states](mps.md)). `sites` must then be a block at either end of the chain, such as `1:l`:

```julia
profile = [entanglement_entropy(ψ, model; sites = 1:l) for l in 1:(model.L - 1)]
```

A state with bond dimension `χ` has an entropy of at most `log(χ)`. If the result comes close to that, increase `maxdim`.

## Example

Left: in the ground state of a critical chain, the entropy of a block follows the conformal-field-theory form with central charge `c = 1`. Right: after a quench from the Néel state, the entropy grows quickly without a field, more slowly in weak random fields, and very little in strong ones. The script is [`example_entanglement.jl`](https://github.com/javahedi/SpinDynamics.jl/blob/main/examples/example_entanglement.jl).

```@raw html
<div style="text-align: center;">
  <img src="../assets/entanglement.png"
       alt="Entanglement entropy of ground states against block size, and its growth after a quench with and without random fields"
       style="width: 100%; max-width: 1000px;">
</div>
```

## Reference

```@docs
entanglement_entropy
```
