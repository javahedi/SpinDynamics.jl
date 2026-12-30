# Internals

This page documents lower-level implementation helpers used internally by SpinDynamics.jl.

```@meta
CurrentModule = SpinDynamics
```

## Time-evolution helpers

```@docs
SpinDynamics.TimeEvolution.Chebyshev.run_chebyshev
SpinDynamics.TimeEvolution.Krylov.run_krylov
```

## Site-resolved KPM correlations

```@docs
SpinDynamics.TimeEvolution.KPM.get_rescaling_params
SpinDynamics.TimeEvolution.KPM.get_jackson_kernel
SpinDynamics.TimeEvolution.KPM.evaluate_chebyshev_series
SpinDynamics.TimeEvolution.KPM.compute_cross_chebyshev_moments
SpinDynamics.TimeEvolution.KPM.kpm_dynamical_correlation
SpinDynamics.TimeEvolution.KPM.kpm_correlation_matrix
SpinDynamics.TimeEvolution.KPM.run_kpm_dynamical
SpinDynamics.TimeEvolution.KPM.Sqω
```

## KPM spectroscopy helpers

```@docs
SpinDynamics.KPM_Sqw.get_rescaling_params
```