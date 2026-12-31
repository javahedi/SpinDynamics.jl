using Documenter
using SpinDynamics

makedocs(
    sitename = "SpinDynamics.jl",
    modules = [SpinDynamics],
    repo = Documenter.Remotes.GitHub("javahedi", "SpinDynamics.jl"),
    format = Documenter.HTML(
        edit_link = "main",
    ),
    pages = [
        "Home" => "index.md",
        "Time evolution" => "time_evolution.md",
        "Ramps and Floquet driving" => "driven.md",
        "Transverse field and Kibble–Zurek" => "kibble_zurek.md",
        "Dynamical quantum phase transitions" => "dqpt.md",
        "Dzyaloshinskii–Moriya interaction" => "dm.md",
        "Spectroscopy" => "spectroscopy.md",
        "Large exact calculations" => "large_systems.md",
        "Entanglement" => "entanglement.md",
        "Matrix product states" => "mps.md",
        "S(q, ω) with matrix product states" => "mps_sqw.md",
        "Finite temperature" => "thermal.md",
        "Semiclassical dynamics" => "semiclassics.md",
        "S(q, ω) at high temperature" => "semiclassics_sqw.md",
        "API" => "api.md",
        "Internals" => "internals.md",
    ],
    
)

deploydocs(
    repo = "github.com/javahedi/SpinDynamics.jl.git",
    devbranch = "main",
)
