module Driven

    # Time evolution with a time-dependent Hamiltonian

    using LinearAlgebra
    using ...SpinModel
    using ...Hamiltonian
    using ..Krylov: _krylov_evolve!

    # Nodes and weights of the fourth-order commutator-free Magnus integrator
    const C1 = 1 / 2 - sqrt(3) / 6
    const C2 = 1 / 2 + sqrt(3) / 6
    const A1 = 1 / 4 - sqrt(3) / 6
    const A2 = 1 / 4 + sqrt(3) / 6

    struct DrivenWorkspace
        V::Vector{Vector{ComplexF64}}
        w::Vector{ComplexF64}
        coarse::Vector{ComplexF64}
        fine::Vector{ComplexF64}
    end

    DrivenWorkspace(n::Int, m::Int) = DrivenWorkspace(
        [zeros(ComplexF64, n) for _ in 1:min(m, n)],
        zeros(ComplexF64, n), zeros(ComplexF64, n), zeros(ComplexF64, n),
    )

    # One Magnus step of size h, given the drives at the nodes C1 and C2
    function _magnus_step!(ψ, H, f1, f2, h, ws; kry_m, tol, max_steps)
        for weights in (A2 .* f1 .+ A1 .* f2, A1 .* f1 .+ A2 .* f2)
            _krylov_evolve!(ψ, h, apply_H!, SpinModel.weighted_model(H, weights),
                            ws.V, ws.w; m=kry_m, tol, max_steps)
        end
        return ψ
    end

    # The nodes of two half steps, as fractions of the full step, and the points where
    # _drive_error looks for a jump that these nodes can miss. The outer points lie just
    # inside the step, because H(t) may jump exactly at its ends.
    const HALF_NODES = (C1 / 2, C2 / 2, (1 + C1) / 2, (1 + C2) / 2)
    const CHECKS = (1e-9, 0.5, 1 - 1e-9)
    # Cubic interpolation from HALF_NODES to CHECKS
    const INTERPOLATION = [
        prod((x - b) / (a - b) for b in HALF_NODES if b != a)
        for x in CHECKS, a in HALF_NODES
    ]

    # Error from H(t) not being a smooth function between the nodes, where it was
    # sampled as `f`. For a smooth H(t) this is of the same order as the Magnus error.
    function _drive_error(ψ, H, f, t, h, ws)
        err = 0.0
        for (k, x) in enumerate(CHECKS)
            missed = SpinModel.drive_weights(H, t + x * h)
            for (n, fn) in enumerate(f)
                missed .-= INTERPOLATION[k, n] .* fn
            end
            missed[1] = 0        # H0 is constant
            maximum(abs, missed) == 0 && continue
            apply_H!(ws.w, ψ, SpinModel.weighted_model(H, missed))
            err += 0.02 * abs(h) * norm(ws.w)
        end
        return err
    end

    # Evolve ψ in place from t1 to t2, comparing one step with two half steps to choose
    # the step size. `dt` is the first step to try. Returns the step to continue with.
    function driven_evolve!(
        ψ::Vector{ComplexF64}, H::SpinModel.DrivenModel, t1::Float64, t2::Float64,
        ws::DrivenWorkspace;
        tol::Float64, dtmax::Float64=Inf, kry_m::Int=30, max_steps::Int=100_000,
        dt::Float64=_first_step(H, t1),
    )
        isfinite(t1) && isfinite(t2) ||
            throw(ArgumentError("evolution times must be finite"))
        tol > 0 || throw(ArgumentError("tol must be positive"))
        dtmax > 0 || throw(ArgumentError("dtmax must be positive"))

        total = abs(t2 - t1)
        direction = sign(t2 - t1)
        t = t1
        dt = min(dt, dtmax)
        smallest = 16 * eps(max(abs(t1), abs(t2)))    # the resolution of t
        steps = 0

        while t != t2
            steps += 1
            steps <= max_steps || throw(ArgumentError(
                "driven evolution needs more than $max_steps steps; " *
                "increase tol or max_steps"
            ))

            dt = max(dt, smallest)
            last = dt >= abs(t2 - t)
            size = last ? abs(t2 - t) : dt
            h = direction * size
            allowed = max(tol * size / total, 1e-14)
            opts = (; kry_m, tol=max(allowed / 50, 1e-15), max_steps)

            f = [SpinModel.drive_weights(H, t + x * h) for x in HALF_NODES]
            err = _drive_error(ψ, H, f, t, h, ws)
            if err <= allowed
                g = [SpinModel.drive_weights(H, t + x * h) for x in (C1, C2)]
                _magnus_step!(copyto!(ws.coarse, ψ), H, g..., h, ws; opts...)
                _magnus_step!(copyto!(ws.fine, ψ), H, f[1], f[2], h / 2, ws; opts...)
                _magnus_step!(ws.fine, H, f[3], f[4], h / 2, ws; opts...)
                @. ws.coarse -= ws.fine
                err = max(err, norm(ws.coarse) / 15)
            end

            # A jump of H(t) is crossed with the smallest step, too short to change ψ.
            if size <= smallest
                t = last ? t2 : t + h
            elseif err <= allowed
                copyto!(ψ, ws.fine)
                ψ ./= norm(ψ)
                t = last ? t2 : t + h
            end
            # The error per unit time is of fourth order.
            factor = clamp(0.9 * (allowed / err)^(1 / 4), 0.1, 4.0)
            next = min(size * factor, dtmax)
            # Don't let a short final step reduce the step to continue with.
            dt = last && err <= allowed ? max(dt, next) : next
        end

        return dt
    end

    # Small compared with the time scale of the couplings
    function _first_step(H::SpinModel.DrivenModel, t::Float64)
        largest = max(maximum(abs, H.hopping; init=0.0), maximum(abs, H.zz; init=0.0),
                      maximum(abs, H.onsite_field; init=0.0),
                      maximum(abs, H.transverse_field; init=0.0),
                      maximum(abs, H.dm; init=0.0))
        largest *= maximum(abs, SpinModel.drive_weights(H, t))
        return largest > 0 ? 0.01 / largest : 0.01
    end

    function check_state(H::SpinModel.DrivenModel, ψ0::AbstractVector)
        SpinModel.require_basis(H)
        length(ψ0) == length(H.states) || throw(DimensionMismatch(
            "state vector has length $(length(ψ0)), expected $(length(H.states))"
        ))
        return nothing
    end

    function driven_time_evolve(H::SpinModel.DrivenModel, ψ0::AbstractVector,
                                t1::Float64, t2::Float64;
                                tol::Real=1e-8, dtmax::Real=Inf, kry_m::Int=30,
                                max_steps::Int=100_000)
        check_state(H, ψ0)
        ψ = Vector{ComplexF64}(ψ0)
        iszero(norm(ψ)) && return ψ
        ψ ./= norm(ψ)
        driven_evolve!(ψ, H, t1, t2, DrivenWorkspace(length(ψ), kry_m);
                       tol=Float64(tol), dtmax=Float64(dtmax), kry_m, max_steps)
        return ψ
    end

end # module
