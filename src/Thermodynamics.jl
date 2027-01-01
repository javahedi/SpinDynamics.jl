module Thermodynamics

    # Specific heat, susceptibility and related quantities as functions of temperature.
    #
    # The finite-temperature Lanczos method, the kernel polynomial method and exact
    # diagonalization all give the partition function as a sum over energies with weights,
    #
    #     Z = Σ_k w_k exp(-βE_k),
    #
    # separately in each magnetization sector. They only differ in how they find E_k and w_k.

    using LinearAlgebra
    using Random
    using ..SpinModel
    using ..Hamiltonian
    using ..Lanczos
    using ..KPM_Sqw: get_kernel, _rescaling_from_bounds

    export thermodynamics

    const QUANTITIES = (:energy, :free_energy, :entropy, :specific_heat, :susceptibility)

    # Implemented in ext/SpinDynamicsITensorMPSExt.jl
    function _purification end


    # ------------------------------------------------------------
    # Magnetization sectors
    # ------------------------------------------------------------

    # Models whose spectra together make up the spectrum of `model`, with the magnetization
    # and the number of sectors with this spectrum. A spin flip relates M to -M without a
    # field, so these sectors are calculated only once. (It also changes the sign of the DM
    # interaction, which complex conjugation undoes.)
    function _sectors(model)
        if model.nup !== nothing || _has_transverse_field(model)
            SpinModel.require_basis(model)
            return [(() -> model, NaN, 1)]
        end
        L = model.L
        symmetric = all(iszero, model.onsite_field)
        sector(nup) = () -> build_model(
            L; nup, hopping=model.hopping_list, onsite_field=model.onsite_field,
            zz=model.zz_list, positions=model.positions, dm=model.dm_list,
        )
        return [(sector(nup), nup - L / 2, symmetric && 2nup != L ? 2 : 1)
                for nup in 0:(symmetric ? L ÷ 2 : L)]
    end

    _has_transverse_field(model) = !all(iszero, model.transverse_field)


    # ------------------------------------------------------------
    # Energies and weights in one sector
    # ------------------------------------------------------------

    function _spectrum(model)
        T, N = SpinModel.scalartype(model), SpinModel.dimension(model)
        H = Matrix{T}(undef, N, N)
        e = zeros(T, N)
        for j in 1:N
            e[j] = 1
            apply_H!(view(H, :, j), e, model)
            e[j] = 0
        end
        return eigvals!(Hermitian(H))
    end

    # The trace of f(H) from random states. The ground state ψ0 of the sector is treated
    # separately, because its random weight would dominate the noise at low temperature:
    #
    #     tr f(H) ≈ ⟨ψ0|f(H)|ψ0⟩ + (N - 1) ⟨r|f(H)|r⟩,    r ⟂ ψ0.
    #
    # This holds on average for any ψ0, even if it has not converged. `nodes(v)` returns the
    # energies and weights of the spectral density of v.
    function _random_samples(nodes, model, samples, rng)
        N = SpinModel.dimension(model)
        _, ψ0 = lanczos_groundstate(apply_H!, model; lanc_m=200, tol=1e-10, rng=Xoshiro(0),
                                    warn=false)
        E0, w0 = nodes(ψ0)
        return map(1:samples) do _
            r = randn(rng, eltype(ψ0), N)
            for _ in 1:2
                axpy!(-dot(ψ0, r), ψ0, r)
            end
            E, w = nodes(normalize!(r))
            ([E0; E], [w0; (N - 1) .* w])
        end
    end

    # Gauss quadrature of the spectral density of v
    function _lanczos_nodes(model, v; lanc_m)
        α, β, _ = lanczos_tridiag(apply_H!, model, v; lanc_m)
        F = eigen(SymTridiagonal(α, β))
        return F.values, abs2.(F.vectors[1, :])
    end

    # Chebyshev moments ⟨r|Tₙ((H - b)/a)|r⟩ for n = 0, ..., M-1. The product relations
    # 2TₙTₙ = T₂ₙ + T₀ and 2TₙTₙ₊₁ = T₂ₙ₊₁ + T₁ give two moments for each application of H.
    function _chebyshev_moments(model, r, a, b, M)
        μ = Vector{Float64}(undef, M)
        old = copy(r)
        new = similar(r)
        apply_H!(new, r, model)
        @. new = (new - b * old) / a
        μ[1] = real(dot(r, r))
        M > 1 && (μ[2] = real(dot(r, new)))
        scaled = similar(r)
        for n in 1:((M - 1) ÷ 2)            # here old = Tₙ₋₁|r⟩ and new = Tₙ|r⟩
            μ[2n+1] = 2 * real(dot(new, new)) - μ[1]
            2n + 2 > M && break
            apply_H!(scaled, new, model)
            @. old = 2 * (scaled - b * new) / a - old
            old, new = new, old
            μ[2n+2] = 2 * real(dot(old, new)) - μ[2]
        end
        return μ
    end

    # Spectral density of v at the Chebyshev points
    function _kpm_nodes(model, v, (a, b); kpm_m, kernel)
        μ = _chebyshev_moments(model, v, a, b, kpm_m)
        μ .*= get_kernel(kpm_m, kernel)
        n_points = 2kpm_m
        θ = [π * (k + 0.5) / n_points for k in 0:(n_points - 1)]
        w = [μ[1] + 2 * sum(μ[n+1] * cos(n * x) for n in 1:(kpm_m - 1); init=0.0) for x in θ]
        return a .* cos.(θ) .+ b, w ./ n_points
    end

    function _kpm_rescaling(model, βmax; kpm_m, kernel)
        # A random number generator of its own, so that the same `rng` gives the same random
        # states as in the Lanczos method.
        bounds = lanczos_extremal(apply_H!, model; lanc_m=100, rng=Xoshiro(0))
        a, b = _rescaling_from_bounds(bounds...)
        N = SpinModel.dimension(model)
        # Without a kernel, term n of exp(-βH) is suppressed by exp(-n²/2βa). It has to be
        # small compared with the weight 1/N of one level.
        needed = ceil(Int, sqrt(2βmax * a * log(1e4 * N)))
        if kernel === :none && kpm_m < needed
            @warn "kpm_m=$kpm_m is too small for the lowest temperature; use about $needed " *
                  "or more" maxlog=1
        end
        return a, b
    end


    # ------------------------------------------------------------
    # From energies and weights to thermodynamics
    # ------------------------------------------------------------

    struct Block
        M::Float64              # magnetization
        copies::Int             # 2 if the block stands for M and -M
        samples::Vector{NTuple{2,Vector{Float64}}}      # energies and weights
    end

    # Sums over states of 1, E, E², M, M², one column per sample. Energies are relative to E0.
    function _moments(blocks, β, E0, R)
        sums = zeros(5, R)
        for block in blocks, r in 1:R
            energies, weights = block.samples[min(r, end)]      # exact blocks have one sample
            for (E, w) in zip(energies, weights)
                p = block.copies * w * exp(-β * (E - E0))
                sums[1, r] += p
                sums[2, r] += p * (E - E0)
                sums[3, r] += p * (E - E0)^2
                block.copies == 1 && (sums[4, r] += p * block.M)
                sums[5, r] += p * block.M^2
            end
        end
        return sums
    end

    # Quantities per site, in the order of QUANTITIES
    function _quantities((Z, E, E2, M, M2), β, E0, L)
        E, E2, M, M2 = E / Z, E2 / Z, M / Z, M2 / Z
        energy = E0 + E
        F = iszero(β) ? -Inf : E0 - log(Z) / β
        return [energy, F, log(Z) + β * E, β^2 * (E2 - E^2), β * (M2 - M^2)] ./ L
    end

    function _collect(blocks, βs, L)
        R = maximum(b -> length(b.samples), blocks)
        E0 = minimum(b -> minimum(s -> minimum(first(s)), b.samples), blocks)
        values, errors = zeros(5, length(βs)), zeros(5, length(βs))
        for (i, β) in enumerate(βs)
            sums = _moments(blocks, β, E0, R)
            total = vec(sum(sums; dims=2))
            values[:, i] = _quantities(total ./ R, β, E0, L)
            R > 1 || continue
            # Jackknife: leave out one random state of every sector.
            left_out = [_quantities((total .- sums[:, r]) ./ (R - 1), β, E0, L) for r in 1:R]
            mean = sum(left_out) ./ R
            errors[:, i] = sqrt.((R - 1) / R .* sum(x -> abs2.(x .- mean), left_out))
            iszero(β) && (errors[2, i] = 0)
        end
        return values, errors
    end

    _result(βs, values, errors) = (;
        β=βs,
        NamedTuple{QUANTITIES}(Tuple(values[i, :] for i in 1:5))...,
        error=NamedTuple{QUANTITIES}(Tuple(errors[i, :] for i in 1:5)),
    )


    # ------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------

    function _from_sectors(
        model, βs, method; samples::Int=20, rng::AbstractRNG=Random.default_rng(),
        dense_max::Int=300, lanc_m::Int=100, kpm_m::Int=400, kernel::Symbol=:none,
    )
        samples >= 1 || throw(ArgumentError("samples must be at least 1"))
        lanc_m >= 1 || throw(ArgumentError("lanc_m must be at least 1"))
        kpm_m >= 2 || throw(ArgumentError("kpm_m must be at least 2"))
        kernel in (:none, :jackson, :lorentz) || throw(ArgumentError(
            "unsupported kernel: $kernel; expected :none, :jackson or :lorentz"
        ))
        any_random = false
        blocks = map(_sectors(model)) do (build, M, copies)
            sector = build()
            nodes = if method === :exact || SpinModel.dimension(sector) <= max(dense_max, 2)
                E = _spectrum(sector)
                [(E, ones(length(E)))]
            else
                any_random = true
                if method === :ftlm
                    _random_samples(v -> _lanczos_nodes(sector, v; lanc_m), sector, samples, rng)
                else
                    scale = _kpm_rescaling(sector, maximum(βs; init=0.0); kpm_m, kernel)
                    _random_samples(v -> _kpm_nodes(sector, v, scale; kpm_m, kernel), sector,
                                    samples, rng)
                end
            end
            Block(M, copies, nodes)
        end
        values, errors = _collect(blocks, βs, model.L)
        any_random && samples == 1 && fill!(errors, NaN)
        return _result(βs, values, errors)
    end


    # Modified spin-wave theory. For a bipartite antiferromagnet in which all sites are
    # equivalent, the magnons have the energies
    #
    #     ε = √(d² - σ²),    d = S Σⱼ Jz + μ,
    #
    # twice for each singular value σ of the matrix S Jxy between the two sublattices. The
    # Lagrange multiplier μ makes the staggered magnetization vanish:
    #
    #     Σ_σ (d/ε) coth(ε/2T) = (2S + 1) × number of σ.
    function _modified_spin_waves(model, βs)
        all(>(0), βs) || throw(ArgumentError("method=:msw needs β > 0"))
        σ = _spin_wave_couplings(model)
        L, S = model.L, 1/2

        function occupations(T)
            # Solve for the gap Δ of the lowest magnon, d² = Δ² + max(σ)². The sum decreases
            # with Δ, from infinity to the number of σ.
            energies(Δ) = @. sqrt(Δ^2 + (σ[1] - σ) * (σ[1] + σ))
            excess(x) = (d = hypot(exp(x), σ[1]);
                         sum(ε -> d / ε * coth(ε / 2T), energies(exp(x))) - (2S + 1) * length(σ))
            low, high = log(1e-3 * min(T, σ[1])), log(10 * max(T, σ[1]))
            while excess(low) < 0
                low -= 5
            end
            while high - low > 1e-13 * max(1, abs(low))
                middle = (low + high) / 2
                middle in (low, high) && break
                excess(middle) > 0 ? (low = middle) : (high = middle)
            end
            return [1 / expm1(ε / T) for ε in energies(exp((low + high) / 2))]
        end
        entropy(T) = 2 / L * sum(n -> (n + 1) * log1p(n) - (n > 0 ? n * log(n) : 0.0),
                                 occupations(T))

        values = fill(NaN, 5, length(βs))
        for (i, β) in enumerate(βs)
            T = 1 / β
            h = 1e-3
            values[3, i] = entropy(T)
            values[4, i] = (entropy(T * (1 + h)) - entropy(T * (1 - h))) / 2h
            values[5, i] = β / 3 * 2 / L * sum(n -> n * (n + 1), occupations(T))
        end
        return _result(βs, values, zero(values))
    end

    # Check the model and return the singular values σ, in decreasing order.
    function _spin_wave_couplings(model)
        fail(reason) = throw(ArgumentError("method=:msw needs $reason"))
        model.nup === nothing || fail("a model without fixed `nup`")
        all(iszero, model.onsite_field) && !_has_transverse_field(model) &&
            isempty(model.dm_list) || fail("a model without fields and DM interaction")
        L = model.L
        Jz, Jxy = zeros(L, L), zeros(L, L)
        for (list, J, factor) in ((model.zz_list, Jz, 1), (model.hopping_list, Jxy, 2))
            for (i, j, Jij) in list
                J[i, j] += factor * Jij
                J[j, i] += factor * Jij
            end
        end
        all(>=(0), Jz) && any(>(0), Jz) || fail("antiferromagnetic couplings Jz")

        # Two colours, such that every bond connects different ones
        colour = zeros(Int, L)
        for start in 1:L
            colour[start] == 0 || continue
            colour[start] = 1
            queue = [start]
            while !isempty(queue)
                i = pop!(queue)
                for j in 1:L
                    iszero(Jz[i, j]) && iszero(Jxy[i, j]) && continue
                    colour[j] == colour[i] && fail("a bipartite lattice without frustration")
                    colour[j] == 0 || continue
                    colour[j] = -colour[i]
                    push!(queue, j)
                end
            end
        end
        field = vec(sum(Jz; dims=1))
        all(≈(field[1]), field) && count(==(1), colour) == L ÷ 2 && iseven(L) ||
            fail("equivalent sites, so use periodic boundaries")
        σ = svdvals(Jxy[colour .== 1, colour .== -1]) ./ 2
        σ[1] > 0 || fail("a coupling Jxy")
        return σ
    end


    """
        thermodynamics(model, β; method=:ftlm, kwargs...)

    Compute thermodynamic quantities of `model` at each inverse temperature in the vector `β`.

    The result is a named tuple of vectors with one element per temperature, all per site:

    - `energy`, `free_energy`, `entropy`
    - `specific_heat`: `C = β² (⟨H²⟩ - ⟨H⟩²) / L`
    - `susceptibility`: `χ = β (⟨M²⟩ - ⟨M⟩²) / L` with `M = Σᵢ Sᶻᵢ`
    - `β`: the inverse temperatures
    - `error`: the statistical standard errors, as `error.specific_heat` and so on. They are
      zero for methods without random states and `NaN` for a single sample.

    If the model has a fixed `nup`, only that sector contributes and `susceptibility` is `NaN`.
    It is also `NaN` in a transverse field, where `M` is not conserved.

    # Methods
    - `:ftlm`: the finite-temperature Lanczos method, with `samples=20` random states in each
      magnetization sector and `lanc_m=100` Lanczos steps. `rng` creates the random states.
    - `:kpm`: the kernel polynomial method, from `kpm_m=400` Chebyshev moments of the density
      of states. `samples` and `rng` are the same as for `:ftlm`. The default `kernel=:none`
      converges fast because the Boltzmann factor is smooth. `:jackson` and `:lorentz`
      broaden the levels, which is wrong at temperatures below the broadening of about
      `bandwidth / kpm_m`.
    - `:exact`: all eigenvalues, for small systems.
    - `:purification`: matrix product states, for long chains; needs `using ITensorMPS`. The
      time step is `dt=0.05` in `β/2`. The other keywords are those of
      `thermal_state` for an `MPS`. `nup` must not be fixed.
    - `:msw`: modified spin-wave theory, an approximation for Heisenberg and XXZ
      antiferromagnets without frustration, with up to thousands of spins. It needs a model
      without fields and with equivalent sites, for example a periodic chain. The specific
      heat and the entropy are too large at high temperature. `energy` and `free_energy` are
      `NaN`, because this order of the theory does not determine them.

    `:ftlm`, `:kpm` and `:exact` use one sector after the other, so the model can be built with
    `basis=false` unless it has a transverse field or fixed `nup`. Sectors with up to
    `dense_max=300` states are diagonalized exactly.

    # Example
    ```julia
    model = XXZChain(18; boundary=:periodic, basis=false)
    T = 0.05:0.05:2.0
    result = thermodynamics(model, 1 ./ T; samples=10)
    result.susceptibility, result.error.susceptibility
    ```
    """
    function thermodynamics(
        model::SpinModel.Model, β::AbstractVector{<:Real}; method::Symbol=:ftlm, kwargs...,
    )
        βs = collect(Float64, β)
        all(b -> isfinite(b) && b >= 0, βs) ||
            throw(ArgumentError("every β must be finite and not negative"))
        method in (:ftlm, :kpm, :exact) && return _from_sectors(model, βs, method; kwargs...)
        method === :msw && return _modified_spin_waves(model, βs; kwargs...)
        if method === :purification
            hasmethod(_purification, Tuple{SpinModel.Model,Vector{Float64}}) ||
                throw(ArgumentError("method=:purification requires the ITensorMPS package; " *
                                    "run `using ITensorMPS` first"))
            return _result(βs, _purification(model, βs; kwargs...)...)
        end
        throw(ArgumentError("unsupported thermodynamics method: $method"))
    end

end # module
