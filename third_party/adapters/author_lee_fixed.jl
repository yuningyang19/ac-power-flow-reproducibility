# Exercise the published PowerFlowCVXRS branch envelopes on a prescribed load
# interval. Pass the upstream main.jl and a lee-fixed input from the exporter.
using LinearAlgebra, SparseArrays, Random, JuMP, Clarabel

length(ARGS) == 2 || error("usage: author_lee_fixed.jl upstream-main.jl input.jl")
source = read(ARGS[1], String)
include(abspath(ARGS[2]))

function section(text, start_marker, end_marker)
    first_match = findfirst(start_marker, text)
    first_match === nothing && error("upstream marker missing: " * start_marker)
    next_match = findnext(end_marker, text, last(first_match) + 1)
    next_match === nothing && error("upstream marker missing: " * end_marker)
    return text[first(first_match):prevind(text, first(next_match))]
end

# Reuse the upstream network map, Jacobian, and JuMP envelope statements.
include_string(Main, section(source, "function makeYbus(", "function runpf("),
               "PowerFlowCVXRS/makeYbus")
cvxrs = section(source, "function cvxrs(", "function test_cvxrs(")
setup = replace(section(cvxrs, "    num_bus=", "    if OPT_version=="),
                r"@error (\"[^\"]+\")" => s"error(\1)")
envelope = section(cvxrs, "    @variable(m_cvx, vmin", "    @constraint(m_cvx, ψᵘ_vvcos.")

include_string(Main, """
function lee_fixed_interval(network_data, target_power; phase_shift=false)
""" * setup * """
    m_cvx = Model(Clarabel.Optimizer)
    set_silent(m_cvx)
""" * envelope * """
    # The candidate includes the base state, and generator voltage magnitudes
    # are fixed. The reference generator absorbs the active imbalance.
    @constraint(m_cvx, vᵘ[idx_gen] .== v0[idx_gen])
    @constraint(m_cvx, vˡ .<= v0)
    @constraint(m_cvx, vᵘ .>= v0)
    @constraint(m_cvx, φˡ .<= φ0)
    @constraint(m_cvx, φᵘ .>= φ0)
    @constraint(m_cvx, deltaˡ <= delta0)
    @constraint(m_cvx, deltaᵘ >= delta0)
    # One region must contain both projected images. Injection enters
    # affinely, so these two endpoint constraints cover the entire interval.
    injection_map = view(K, :, 1:2*num_bus)
    load_image = max.(injection_map * [p_inj0; q_inj0],
                      injection_map * vcat(target_power...))
    upper_features = [gᵘ_vvcos; gᵘ_vvsin; gᵘ_vv]
    lower_features = [gˡ_vvcos; gˡ_vvsin; gˡ_vv]
    upper_box = [φᵘ; vᵘ[idx_pq]; deltaᵘ; -φˡ; -vˡ[idx_pq]; -deltaˡ]
    @variable(m_cvx, inclusion_margin >= 0)
    for row in axes(K, 1)
        image = AffExpr(load_image[row])
        for col in eachindex(upper_features)
            coefficient = K[row, 2*num_bus + col]
            if coefficient > 0
                add_to_expression!(image, coefficient, upper_features[col])
            elseif coefficient < 0
                add_to_expression!(image, coefficient, lower_features[col])
            end
        end
        @constraint(m_cvx, image + inclusion_margin <= upper_box[row])
    end
    @objective(m_cvx, Max, inclusion_margin)
    optimize!(m_cvx)
    feasible = termination_status(m_cvx) == JuMP.MOI.OPTIMAL &&
               isempty(primal_feasibility_report(m_cvx; atol=1e-7))
    return termination_status(m_cvx), feasible, solve_time(m_cvx)
end
""", "PowerFlowCVXRS/fixed-loading-adapter")

function fixed_network(bus, branch, power, base_mva)
    network = Dict{String,Any}("delta" => 0.0, "uncertainty" => (nothing, 0.0),
                               "cost" => 0.0)
    θ = deg2rad.(bus[:, 9])
    # The upstream restriction uses nonreference angles relative to a zero
    # slack angle. A common shift preserves injections and branch differences.
    θ .-= θ[only(findall(==(3.0), bus[:, 2]))]
    indices = Dict(Int(bus[i, 1]) => i for i in axes(bus, 1))
    network["bus"] = Dict(string(Int(bus[i, 1])) => Dict(
        "idx" => i, "bus_type" => Int(bus[i, 2]), "vm" => bus[i, 8],
        "va" => θ[i], "vmin" => 0.0, "vmax" => Inf,
    ) for i in axes(bus, 1))
    network["branch"] = Dict(string(e) => Dict(
        "index" => e, "f_bus" => Int(b[1]), "t_bus" => Int(b[2]),
        "br_status" => 1, "br_r" => b[3], "br_x" => b[4],
        "b_fr" => b[5] / 2, "b_to" => b[5] / 2,
        "tap" => iszero(b[9]) ? 1.0 : b[9], "shift" => deg2rad(b[10]),
        "angmin" => θ[indices[Int(b[1])]] - θ[indices[Int(b[2])]] - π,
        "angmax" => θ[indices[Int(b[1])]] - θ[indices[Int(b[2])]] + π,
        "rate_a" => Inf,
    ) for (e, b) in enumerate(eachrow(branch)))
    network["shunt"] = Dict(string(i) => Dict(
        "index" => i, "shunt_bus" => Int(bus[i, 1]),
        "gs" => bus[i, 5] / base_mva, "bs" => bus[i, 6] / base_mva,
    ) for i in axes(bus, 1))
    regulated = findall(!=(1.0), bus[:, 2])
    network["gen"] = Dict(string(g) => Dict(
        "index" => g, "gen_bus" => Int(bus[i, 1]), "gen_status" => 1,
        "ptc_factor" => Int(bus[i, 2] == 3), "cost" => zeros(3),
        "pg" => power[i, 1], "qg" => power[i, 2],
        "pmax" => Inf, "pmin" => -Inf, "qmax" => Inf, "qmin" => -Inf,
    ) for (g, i) in enumerate(regulated))
    network["load"] = Dict(string(i) => Dict(
        "index" => i, "load_bus" => Int(bus[i, 1]), "status" => 1,
        "pd" => bus[i, 2] == 1 ? -power[i, 1] : 0.0,
        "qd" => bus[i, 2] == 1 ? -power[i, 2] : 0.0,
    ) for i in axes(bus, 1))
    return network
end

Random.seed!(4021)
network = fixed_network(bus, branch, power, base_mva)
Y, _, _, _, _ = makeYbus(network)
V = bus[:, 8] .* cis.(deg2rad.(bus[:, 9]))
residual = maximum(abs, V .* conj.(Y * V) - complex.(power[:, 1], power[:, 2]))
residual <= 3e-9 || error("upstream network disagrees with archived injections: $residual")
end_power = power[:, 1:2] + target * power[:, 3:4]
status, feasible, seconds = lee_fixed_interval(network, (end_power[:, 1], end_power[:, 2]))
println("PF_LEE ", status, " ", feasible, " ", seconds, " ", residual)
