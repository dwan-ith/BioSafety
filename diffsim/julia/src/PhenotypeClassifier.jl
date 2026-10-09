"""
PhenotypeClassifier.jl — Classifies toggle switch dynamical behavior and failure modes.

Provides:
  - FailureMode enum (:bistable, :monostable_A, :monostable_B, :dead_switch, :unstable, :simulation_failed)
  - classify_phenotype(prob_highA, prob_highB)
  - wilson_score_interval(k, n, confidence=0.95)
"""
module PhenotypeClassifier

using OrdinaryDiffEq: solve, Tsit5, Rodas5P, ODEProblem
using SciMLBase: successful_retcode

export FailureMode, BISTABLE, MONOSTABLE_A, MONOSTABLE_B, DEAD_SWITCH,
       UNSTABLE, SIMULATION_FAILED, classify_phenotype, wilson_score_interval,
       simulate_two_start_phenotype

@enum FailureMode begin
    BISTABLE
    MONOSTABLE_A
    MONOSTABLE_B
    DEAD_SWITCH
    UNSTABLE
    SIMULATION_FAILED
end

"""
    wilson_score_interval(successes::Int, trials::Int; confidence::Float64=0.95) -> (lower, upper)

Calculate asymmetric Wilson score confidence interval for binomial proportion.
"""
function wilson_score_interval(k::Int, n::Int; confidence::Float64=0.95)
    if n <= 0
        return (0.0, 1.0)
    end
    # Normal quantile z (approx 1.96 for 95%)
    z = confidence == 0.99 ? 2.576 : (confidence == 0.90 ? 1.645 : 1.95996)
    p = k / n
    z2 = z^2
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * sqrt(p * (1.0 - p) / n + z2 / (4.0 * n^2))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))
end

"""
    classify_phenotype(ss_highA, ss_highB, success_A, success_B; threshold=2.0) -> FailureMode

Classify steady state endpoints into phenotypic modes.
State vector u = [mRNA_A, mRNA_B, A, B].
"""
function classify_phenotype(
    ss_highA::AbstractVector,
    ss_highB::AbstractVector,
    success_A::Bool,
    success_B::Bool;
    high_threshold::Float64=2.0,
    low_threshold::Float64=1.0,
    dist_threshold::Float64=1.5
)
    if !success_A || !success_B
        return SIMULATION_FAILED
    end

    A_from_highA, B_from_highA = ss_highA[3], ss_highA[4]
    A_from_highB, B_from_highB = ss_highB[3], ss_highB[4]

    # Check for bistability: state from highA has A > B, state from highB has B > A
    is_state_A = (A_from_highA > B_from_highA) && (A_from_highA > high_threshold) && (B_from_highA < low_threshold)
    is_state_B = (B_from_highB > A_from_highB) && (B_from_highB > high_threshold) && (A_from_highB < low_threshold)

    # Separation distance
    sep_dist = sqrt((A_from_highA - A_from_highB)^2 + (B_from_highA - B_from_highB)^2)

    if is_state_A && is_state_B && (sep_dist > dist_threshold)
        return BISTABLE
    elseif (A_from_highA > high_threshold) && (A_from_highB > high_threshold)
        return MONOSTABLE_A
    elseif (B_from_highA > high_threshold) && (B_from_highB > high_threshold)
        return MONOSTABLE_B
    elseif (A_from_highA < low_threshold) && (B_from_highA < low_threshold) &&
           (A_from_highB < low_threshold) && (B_from_highB < low_threshold)
        return DEAD_SWITCH
    else
        return UNSTABLE
    end
end

"""
    simulate_two_start_phenotype(rhs!, p_vec; tspan=(0.0, 200.0)) -> (FailureMode, ss_highA, ss_highB)
"""
function simulate_two_start_phenotype(rhs!, p_vec::Vector{Float64}; tspan=(0.0, 200.0))
    u0_highA = [1.0, 0.0, 10.0, 0.1]
    u0_highB = [0.0, 1.0, 0.1, 10.0]

    prob_A = ODEProblem(rhs!, u0_highA, tspan, p_vec)
    prob_B = ODEProblem(rhs!, u0_highB, tspan, p_vec)

    sol_A = solve(prob_A, Tsit5(); save_everystep=false, maxiters=10_000)
    sol_B = solve(prob_B, Tsit5(); save_everystep=false, maxiters=10_000)

    ok_A = successful_retcode(sol_A)
    ok_B = successful_retcode(sol_B)

    ss_A = ok_A ? sol_A.u[end] : zeros(4)
    ss_B = ok_B ? sol_B.u[end] : zeros(4)

    mode = classify_phenotype(ss_A, ss_B, ok_A, ok_B)
    return mode, ss_A, ss_B
end

end # module PhenotypeClassifier
