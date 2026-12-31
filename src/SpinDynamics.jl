module SpinDynamics



    include("Basis.jl")
    using .Basis
    export build_full_basis, build_sector_basis


    include("SpinModel.jl")
    using .SpinModel
    export Model, DrivenModel, build_model, nn_hopping, long_range_hopping, XXZChain, momenta

    include("Lattices.jl")
    using .Lattices
    export Lattice, Ladder, SquareLattice, TriangularLattice, HoneycombLattice, XXZModel

    include("Hamiltonian.jl")
    using .Hamiltonian
    export apply_H!, apply_rescaled_H!, 
           bit_at, sz_value, flip_bits, create_spin_operator, Sz_q_vector

    include("Symmetries.jl")
    using .Symmetries
    export SymmetricModel, translations, expand_state

    include("Lanczos.jl")
    using .Lanczos
    export lanczos_extremal, lanczos_groundstate, 
           lanczos_tridiag, estimate_energy_bounds

    
  

    include("InitialStates.jl")
    using .InitialStates
    export domain_wall_state, neel_state, polarized_state, polarized_state_with_flips
            


    include("Observables.jl")
    using .Observables
    export magnetization_per_site, structure_factor_Sq, connected_correlations
            


    include("Entanglement.jl")
    using .Entanglement
    export entanglement_entropy


    include("LanczosSqw.jl")
    using .LanczosSqw
    export lanczos_sqw

    include("KPM_Sqw.jl")
    using .KPM_Sqw
    export kpm_sqw

    


    include("TimeEvolution/TimeEvolution.jl")
    using .TimeEvolution
    export TimeEvolution 


    export chebyshev_time_evolve, estimate_energy_bounds,
            run_chebyshev, ChebyshevWorkspace

    export krylov_time_evolve!, krylov_time_evolve, KrylovWorkspace, run_krylov

    export kpm_dynamical_correlation,
       run_kpm_dynamical,
       kpm_correlation_matrix,
       Sqω


    include("Floquet.jl")
    using .Floquet
    export stroboscopic, floquet_operator, floquet_spectrum


    include("Typicality.jl")
    using .Typicality
    export thermal_state, thermal_average, thermal_correlation


    include("Thermodynamics.jl")
    using .Thermodynamics
    export thermodynamics


    include("TruncatedWigner.jl")
    using .TruncatedWigner
    export dtwa, ctwa, rg_clusters


    include("DynamicalCorrelations.jl")
    using .DynamicalCorrelations
    export SpinCorrelations, spin_correlations


    include("PublicAPI.jl")
    using .PublicAPI
    export groundstate,
       time_evolve,
       structure_factor,
       dynamical_structure_factor


    include("Loschmidt.jl")
    using .Loschmidt
    export loschmidt_echo, rate_function



end
