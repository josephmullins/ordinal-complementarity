# Fully nonparametric (saturated) technology for the V3+ε_Y EM (2026-11-21, exploratory).
#   Π[θ', θ, I, z] = P(θ_{t+1} = θ' | θ_t = θ, I_t = I, regime z = (θ^P, ω)), one array per
#   transition group. M-step = weighted frequencies of the pairwise posteriors (closed form).
#   pooled = true drops the regime from the technology (one Π for all z).
# A pseudo-count `α` (default 1e-6 per θ' cell) only guards against 0/0 in cells with no
# posterior mass; with any mass the estimate is the raw frequency.
struct NonparamTransitionV3
    Π::Array{Float64,4}
    pooled::Bool
    α::Float64
end
NonparamTransitionV3(Π; pooled = false, α = 1e-6) = NonparamTransitionV3(Π, pooled, α)

"""Start a saturated technology at another spec's regime-specific Π_z (exact embedding)."""
function nonparam_from_spec(spec, r_θ, r_I, r_P, r_ω; pooled = false, α = 1e-6)
    b = _make_build_fn(spec, r_θ, r_I); v = _pack_spec(spec)
    Π = zeros(r_θ, r_θ, r_I, r_P * r_ω)
    for kP in 1:r_P, kω in 1:r_ω
        Π[:, :, :, (kP - 1) * r_ω + kω] = b(v, float(kP), float(kω))
    end
    if pooled
        Πm = dropdims(sum(Π; dims = 4); dims = 4) ./ (r_P * r_ω)
        Π = repeat(Πm, 1, 1, 1, r_P * r_ω)
    end
    NonparamTransitionV3(Π, pooled, α)
end

_pack_spec(s::NonparamTransitionV3) = vec(s.Π[1:end-1, :, :, s.pooled ? (1:1) : (:)])
n_trans_params(s::NonparamTransitionV3) = length(_pack_spec(s))

function precompute_Pi_z(trans_specs::Vector{NonparamTransitionV3}, transition_groups::Vector{Vector{Int}},
                         r_θ::Int, r_I::Int, r_P::Int, r_ω::Int; kwargs...)
    Pi_z = [Vector{Array{Float64,3}}(undef, sum(length, transition_groups)) for _ in 1:r_P*r_ω]
    for (g, group) in enumerate(transition_groups), z in 1:r_P*r_ω, t in group
        Pi_z[z][t] = trans_specs[g].Π[:, :, :, z]
    end
    Pi_z
end

function mstep_transition_v3_grouped(trans_specs::Vector{NonparamTransitionV3}, xi_sum_z::Vector{Vector{Array{Float64,4}}},
                                     transition_groups::Vector{Vector{Int}},
                                     r_θ::Int, r_I::Int, r_P::Int, r_ω::Int; kwargs...)
    out = similar(trans_specs)
    for (g, group) in enumerate(transition_groups)
        s = trans_specs[g]; rZ = r_P * r_ω
        Q = [reduce(.+, [_qsum_from_xi(xi_sum_z[z][t]) for t in group]) for z in 1:rZ]   # [θ',θ,I]
        Π = zeros(r_θ, r_θ, r_I, rZ)
        if s.pooled
            Qp = reduce(.+, Q) .+ s.α
            Πp = Qp ./ sum(Qp; dims = 1)
            for z in 1:rZ; Π[:, :, :, z] = Πp; end
        else
            for z in 1:rZ
                Qz = Q[z] .+ s.α
                Π[:, :, :, z] = Qz ./ sum(Qz; dims = 1)
            end
        end
        out[g] = NonparamTransitionV3(Π, s.pooled, s.α)
    end
    out
end
