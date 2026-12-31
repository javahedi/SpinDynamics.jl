# Examples

Set up the environment once, from the repository root:

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

Then run a script. Each one saves its figure in this folder:

```bash
julia --project=examples --threads=auto examples/example_thermal.jl
```

| Script | Shows |
| --- | --- |
| `example_lanczosSqw.jl` | `S(q, ω)` with Lanczos |
| `example_kpmSqw.jl` | `S(q, ω)` with KPM |
| `example_time_evolution.jl` | Krylov and Chebyshev against exact evolution |
| `example_transverseSqw.jl` | `S⁺S⁻`, `S⁻S⁺` and `SᶻSᶻ` spectra of a magnetized chain |
| `example_lattices.jl` | `S(q, ω)` of a ladder and a square lattice, `S(q)` of a triangular lattice |
| `example_large_systems.jl` | symmetry sectors: `S(q, ω)` of 32 sites, memory and energies up to 40 sites, about 30 minutes |
| `example_entanglement.jl` | entanglement entropy of ground states and after a quench |
| `example_ramp.jl` | ramp of `Jz` through a phase transition |
| `example_kibble_zurek.jl` | defects after a ramp of the transverse-field Ising chain, with ITensorMPS, about 4 minutes |
| `example_dqpt.jl` | dynamical quantum phase transitions of the Ising chain, with ITensorMPS, about 4 minutes |
| `example_dm.jl` | Dzyaloshinskii–Moriya interaction: one-way spreading and an asymmetric spectrum |
| `example_floquet.jl` | heating and quasienergies under periodic driving |
| `example_mps.jl` | domain wall in a 40-site chain with TDVP (ITensorMPS) |
| `example_mpsSqw.jl` | `S(q, ω)` of a 100-site chain with TDVP (ITensorMPS), about 40 minutes |
| `example_thermal.jl` | energy and `S(q, ω)` at finite temperature |
| `example_thermodynamics.jl` | specific heat and susceptibility with FTLM, KPM, purification (ITensorMPS) and spin waves, a few minutes |
| `example_semiclassics.jl` | DTWA and cluster TWA, and a 12 × 12 lattice |
| `example_disordered.jl` | Quench of a disordered long-range chain: exact, DTWA, and cluster TWA with RG clusters |
| `example_semiclassicsSqw.jl` | `S(q, ω)` at infinite temperature with DTWA and cluster TWA, and a 32 × 32 lattice |
