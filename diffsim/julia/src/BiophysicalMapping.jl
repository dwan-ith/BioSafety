"""
BiophysicalMapping.jl — Maps DNA sequence mutations to kinetic parameters.

Provides:
  - promoter_to_tx_rate: Position Weight Matrix (PWM) scoring for sigma70 promoters
  - rbs_to_tl_rate: Shine-Dalgarno alignment & spacing scoring
  - cds_to_protein_effect: ORF preservation, nonsense/frameshift damage
  - operator_to_binding_params: Repressor affinity (Kd) and cooperativity (n)
  - map_mutations_to_parameters: Combined perturbation mapping returning ToggleParams
"""
module BiophysicalMapping

using Random: AbstractRNG, default_rng
using ..SequenceMutator: AnnotatedRegion, Mutation, RegionType, PROMOTER, RBS, CDS, OPERATOR

export promoter_to_tx_rate, rbs_to_tl_rate, cds_to_protein_effect,
       operator_to_binding_params, map_mutations_to_parameters

# ---------------------------------------------------------------------------
# Promoter Position Weight Matrices (sigma70 consensus)
# ---------------------------------------------------------------------------
const MINUS_35_PWM = [
    Dict('T' => 1.0, 'A' => -0.5, 'G' => -1.0, 'C' => -1.0),
    Dict('T' => 1.0, 'A' => -0.5, 'G' => -1.0, 'C' => -1.0),
    Dict('G' => 1.0, 'A' => 0.3,  'T' => -0.5, 'C' => -1.0),
    Dict('A' => 1.0, 'G' => 0.2,  'T' => -0.5, 'C' => -0.5),
    Dict('C' => 1.0, 'T' => 0.3,  'A' => -0.3, 'G' => -0.5),
    Dict('A' => 1.0, 'G' => 0.1,  'T' => -0.3, 'C' => -0.5),
]

const MINUS_10_PWM = [
    Dict('T' => 1.0, 'A' => 0.2, 'G' => -1.0, 'C' => -1.0),
    Dict('A' => 1.0, 'T' => 0.1, 'G' => -0.5, 'C' => -0.5),
    Dict('T' => 1.0, 'A' => 0.3, 'G' => -0.5, 'C' => -0.5),
    Dict('A' => 1.0, 'T' => 0.3, 'G' => -0.3, 'C' => -0.5),
    Dict('A' => 1.0, 'T' => 0.5, 'G' => -0.5, 'C' => -0.5),
    Dict('T' => 1.0, 'A' => 0.3, 'G' => -0.5, 'C' => -0.5),
]

const SD_PWM = [
    Dict('A' => 1.0, 'G' => 0.3, 'T' => -0.5, 'C' => -0.5),
    Dict('G' => 1.0, 'A' => 0.3, 'T' => -0.5, 'C' => -0.5),
    Dict('G' => 1.0, 'A' => 0.3, 'T' => -0.5, 'C' => -0.5),
    Dict('A' => 1.0, 'G' => 0.5, 'T' => -0.3, 'C' => -0.5),
    Dict('G' => 1.0, 'A' => 0.3, 'T' => -0.5, 'C' => -0.3),
    Dict('G' => 1.0, 'A' => 0.3, 'T' => -0.3, 'C' => -0.5),
]

"""Score a 6bp window against a 6-position PWM."""
function _score_pwm(subseq::AbstractString, pwm::Vector{Dict{Char,Float64}})
    length(subseq) != length(pwm) && return -10.0
    s = 0.0
    for (i, c) in enumerate(subseq)
        s += get(pwm[i], c, -1.0)
    end
    return s
end

"""
    promoter_to_tx_rate(seq) -> Float64

Estimate promoter transcription multiplier based on best -35 and -10 box alignment.
"""
function promoter_to_tx_rate(seq::String; add_noise::Bool=false, rng::AbstractRNG=default_rng())
    L = length(seq)
    L < 30 && return 0.01

    best_score = -100.0
    # Search for -35 (starts at i) and -10 (starts at j) with spacer 15..19 bp
    for i in 1:(L - 25)
        s35 = _score_pwm(seq[i:(i + 5)], MINUS_35_PWM)
        for spacer in 15:19
            j = i + 6 + spacer
            j + 5 > L && break
            s10 = _score_pwm(seq[j:(j + 5)], MINUS_10_PWM)
            spacer_penalty = abs(spacer - 17) * 0.4
            total = s35 + s10 - spacer_penalty
            if total > best_score
                best_score = total
            end
        end
    end

    # Sigmoid mapping of log-odds score to transcription multiplier
    # Reference consensus gives ~12.0 score -> multiplier ~ 1.0
    rate = 1.0 / (1.0 + exp(-0.4 * (best_score - 8.0)))
    if add_noise
        rate *= exp(0.05 * randn(rng))
    end
    return max(rate, 1e-4)
end

"""
    rbs_to_tl_rate(seq) -> Float64

Estimate translation rate multiplier from Shine-Dalgarno motif and start-codon spacing.
"""
function rbs_to_tl_rate(seq::String; add_noise::Bool=false, rng::AbstractRNG=default_rng())
    L = length(seq)
    L < 10 && return 0.01

    best_score = -100.0
    for i in 1:(L - 5)
        s_sd = _score_pwm(seq[i:(i + 5)], SD_PWM)
        if s_sd > best_score
            best_score = s_sd
        end
    end

    rate = 1.0 / (1.0 + exp(-0.6 * (best_score - 4.0)))
    if add_noise
        rate *= exp(0.05 * randn(rng))
    end
    return max(rate, 1e-4)
end

"""Genetic code mapping for CDS analysis."""
const CODON_TABLE = Dict(
    "TTT"=>"F", "TTC"=>"F", "TTA"=>"L", "TTG"=>"L",
    "TCT"=>"S", "TCC"=>"S", "TCA"=>"S", "TCG"=>"S",
    "TAT"=>"Y", "TAC"=>"Y", "TAA"=>"*", "TAG"=>"*",
    "TGT"=>"C", "TGC"=>"C", "TGA"=>"*", "TGG"=>"W",
    "CTT"=>"L", "CTC"=>"L", "CTA"=>"L", "CTG"=>"L",
    "CCT"=>"P", "CCC"=>"P", "CCA"=>"P", "CCG"=>"P",
    "CAT"=>"H", "CAC"=>"H", "CAA"=>"Q", "CAG"=>"Q",
    "CGT"=>"R", "CGC"=>"R", "CGA"=>"R", "CGG"=>"R",
    "ATT"=>"I", "ATC"=>"I", "ATA"=>"I", "ATG"=>"M",
    "ACT"=>"T", "ACC"=>"T", "ACA"=>"T", "ACG"=>"T",
    "AAT"=>"N", "AAC"=>"N", "AAA"=>"K", "AAG"=>"K",
    "AGT"=>"S", "AGC"=>"S", "AGA"=>"R", "AGG"=>"R",
    "GTT"=>"V", "GTC"=>"V", "GTA"=>"V", "GTG"=>"V",
    "GCT"=>"A", "GCC"=>"A", "GCA"=>"A", "GCG"=>"A",
    "GAT"=>"D", "GAC"=>"D", "GAA"=>"E", "GAG"=>"E",
    "GGT"=>"G", "GGC"=>"G", "GGA"=>"G", "GGG"=>"G",
)

"""
    cds_to_protein_effect(mut_seq, orig_seq) -> Float64 multiplier (0.0 to 1.0)
"""
function cds_to_protein_effect(mut_seq::String, orig_seq::String)
    # Frameshift check
    if length(mut_seq) % 3 != 0
        return 0.05 # Severe reduction due to frameshift
    end

    # Translate codons
    translate(dna) = String([get(CODON_TABLE, dna[i:(i+2)], "X")[1] for i in 1:3:(length(dna)-2)])

    wt_aa = translate(orig_seq)
    mut_aa = translate(mut_seq)

    # Check for premature stop codon
    stop_idx = findfirst(==('*'), mut_aa)
    if stop_idx !== nothing && stop_idx < length(mut_aa)
        # Fraction of intact protein remaining
        frac = (stop_idx - 1) / max(length(wt_aa), 1)
        return max(frac * 0.1, 0.0) # Nonsense-mediated decay
    end

    # Count amino acid substitutions
    mismatches = 0
    common_len = min(length(wt_aa), length(mut_aa))
    for i in 1:common_len
        if wt_aa[i] != mut_aa[i]
            mismatches += 1
        end
    end

    # Each missense mutation reduces activity by ~15%
    return max(1.0 - 0.15 * mismatches, 0.1)
end

"""
    operator_to_binding_params(mut_seq, orig_seq) -> (kd_mult::Float64, n_mult::Float64)
"""
function operator_to_binding_params(mut_seq::String, orig_seq::String)
    # Hamming distance on operator sequence
    mismatches = 0
    common_len = min(length(mut_seq), length(orig_seq))
    for i in 1:common_len
        if mut_seq[i] != orig_seq[i]
            mismatches += 1
        end
    end
    mismatches += abs(length(mut_seq) - length(orig_seq))

    # Each mismatch weakens binding (increases Kd) and reduces cooperativity (n)
    kd_mult = 1.0 + 0.8 * mismatches
    n_mult  = max(1.0 - 0.1 * mismatches, 0.5)
    return kd_mult, n_mult
end

"""
    map_mutations_to_parameters(base_p, mutations, mutated_seq, original_seq, regions)
        -> Dict{String, Float64}

Compute perturbed parameter set from DNA sequence mutations.
"""
function map_mutations_to_parameters(
    base_dict::Dict{String,Float64},
    mutations::Vector{Mutation},
    mutated_seq::String,
    original_seq::String,
    regions::Vector{AnnotatedRegion};
    add_noise::Bool=false,
    rng::AbstractRNG=default_rng()
)
    params = copy(base_dict)
    isempty(mutations) && return params

    # Group affected regions
    affected_names = unique([m.region_name for m in mutations if !isempty(m.region_name)])
    region_map = Dict(r.name => r for r in regions)

    for reg_name in affected_names
        !haskey(region_map, reg_name) && continue
        reg = region_map[reg_name]
        gene = reg.gene

        # Extract mutated region snippet
        # Compute coordinate shifts from upstream indels
        start_shift = 0
        end_shift = 0
        for m in mutations
            delta = length(m.replacement) - length(m.original)
            if m.position < reg.start
                start_shift += delta
            end
            if m.position <= reg.stop
                end_shift += delta
            end
        end

        new_start = clamp(reg.start + start_shift, 1, length(mutated_seq))
        new_stop  = clamp(reg.stop + end_shift, new_start, length(mutated_seq))

        reg_seq = mutated_seq[new_start:new_stop]
        orig_seq = original_seq[reg.start:reg.stop]

        if reg.region_type == PROMOTER
            mut_score = promoter_to_tx_rate(reg_seq; add_noise=add_noise, rng=rng)
            wt_score  = promoter_to_tx_rate(orig_seq; add_noise=false, rng=rng)
            mult = mut_score / max(wt_score, 1e-12)
            k = gene == "B" ? "tx_B" : "tx_A"
            params[k] = get(params, k, 1.0) * mult

        elseif reg.region_type == RBS
            mut_score = rbs_to_tl_rate(reg_seq; add_noise=add_noise, rng=rng)
            wt_score  = rbs_to_tl_rate(orig_seq; add_noise=false, rng=rng)
            mult = mut_score / max(wt_score, 1e-12)
            k = gene == "B" ? "tl_B" : "tl_A"
            params[k] = get(params, k, 1.0) * mult

        elseif reg.region_type == CDS
            mult = cds_to_protein_effect(reg_seq, orig_seq)
            k_tx = gene == "B" ? "tx_B" : "tx_A"
            k_tl = gene == "B" ? "tl_B" : "tl_A"
            params[k_tx] = get(params, k_tx, 1.0) * mult
            params[k_tl] = get(params, k_tl, 1.0) * mult

        elseif reg.region_type == OPERATOR
            kd_mult, n_mult = operator_to_binding_params(reg_seq, orig_seq)
            params["Kd"] = get(params, "Kd", 1.0) * kd_mult
            params["n"]  = get(params, "n", 2.0) * n_mult
        end
    end

    # Clamp to biological bounds
    bounds = Dict(
        "tx_A" => (1e-4, 1e2), "tx_B" => (1e-4, 1e2),
        "tl_A" => (1e-4, 1e2), "tl_B" => (1e-4, 1e2),
        "Kd"   => (1e-3, 1e3), "n"    => (1.0, 6.0),
        "deg_mRNA" => (1e-3, 1.0), "deg_protein" => (1e-4, 0.5),
        "leakiness" => (0.0, 1.0),
    )
    for (k, (lo, hi)) in bounds
        if haskey(params, k)
            params[k] = clamp(params[k], lo, hi)
        end
    end

    return params
end

end # module BiophysicalMapping
