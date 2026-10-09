"""
SequenceMutator.jl — Native Julia DNA sequence generation and mutation engine.

Provides:
  - AnnotatedRegion and Mutation structs
  - generate_toggle_switch_sequence
  - mutate_sequence with transition bias, indels, and region boundary checks
"""
module SequenceMutator

using Random: AbstractRNG, default_rng, randstring

export RegionType, AnnotatedRegion, MutationType, Mutation,
       generate_toggle_switch_sequence, mutate_sequence, NUCLEOTIDES

@enum RegionType begin
    OPERATOR
    PROMOTER
    RBS
    CDS
    TERMINATOR
    SPACER
end

struct AnnotatedRegion
    name::String
    start::Int        # 1-based start coordinate (inclusive)
    stop::Int         # 1-based stop coordinate (inclusive)
    region_type::RegionType
    gene::String      # "A", "B", or ""
end

@enum MutationType begin
    SUBSTITUTION
    INSERTION
    DELETION
end

struct Mutation
    position::Int     # 1-based position in original sequence
    original::String
    replacement::String
    mutation_type::MutationType
    region_name::String
end

const NUCLEOTIDES = ['A', 'T', 'G', 'C']

const TRANSITIONS = Dict('A' => 'G', 'G' => 'A', 'T' => 'C', 'C' => 'T')
const TRANSVERSIONS = Dict(
    'A' => ['T', 'C'],
    'G' => ['T', 'C'],
    'T' => ['A', 'G'],
    'C' => ['A', 'G']
)

"""
    generate_toggle_switch_sequence(; seed=nothing) -> (String, Vector{AnnotatedRegion})

Generate a canonical synthetic toggle switch DNA cassette comprising:
Gene A: [Operator][Promoter][-35][spacer][-10][RBS][CDS]
Spacer
Gene B: [Operator][Promoter][-35][spacer][-10][RBS][CDS]
"""
function generate_toggle_switch_sequence(; rng::AbstractRNG=default_rng())
    operator_consensus = "AATTGTGAGCGGATAACAATT"  # lac operator
    promoter_minus35   = "TTGACA"                # -35 box
    promoter_minus10   = "TATAAT"                # -10 box
    rbs_sd             = "AGGAGG"                # Shine-Dalgarno

    fill_random(seq) = String([c == 'N' ? rand(rng, NUCLEOTIDES) : c for c in seq])

    gene_a_op = fill_random(operator_consensus)
    gene_a_prom = fill_random("NNNNNN" * promoter_minus35 * "NNNNNNNNNNNNNNNNN" * promoter_minus10 * "NNNNNN")
    gene_a_rbs = fill_random("NNNNNN" * rbs_sd * "NNNNNNNATG")
    gene_a_cds = "ATGGCTAGCAAAGAATTCGGATCCCTGCAGGAATTCGATATCAAGCTTATCGATACCGTCGACTAA"

    gene_b_op = fill_random(operator_consensus)
    gene_b_prom = fill_random("NNNNNN" * promoter_minus35 * "NNNNNNNNNNNNNNNNN" * promoter_minus10 * "NNNNNN")
    gene_b_rbs = fill_random("NNNNNN" * rbs_sd * "NNNNNNNATG")
    gene_b_cds = "ATGGATCCGAATTCAAGCTTGATATCGAATTCCTGCAGGGATCCGAATTCTTTGCTAGCCATTTAA"

    spacer = fill_random("NNNNNNNNNNNNNNNNNNNN")

    full_seq = gene_a_op * gene_a_prom * gene_a_rbs * gene_a_cds *
               spacer *
               gene_b_op * gene_b_prom * gene_b_rbs * gene_b_cds

    regions = AnnotatedRegion[]
    pos = 1

    # Gene A
    push!(regions, AnnotatedRegion("operator_A", pos, pos + length(gene_a_op) - 1, OPERATOR, "A"))
    pos += length(gene_a_op)
    push!(regions, AnnotatedRegion("promoter_A", pos, pos + length(gene_a_prom) - 1, PROMOTER, "A"))
    pos += length(gene_a_prom)
    push!(regions, AnnotatedRegion("rbs_A", pos, pos + length(gene_a_rbs) - 1, RBS, "A"))
    pos += length(gene_a_rbs)
    push!(regions, AnnotatedRegion("cds_A", pos, pos + length(gene_a_cds) - 1, CDS, "A"))
    pos += length(gene_a_cds)

    # Intergenic spacer
    pos += length(spacer)

    # Gene B
    push!(regions, AnnotatedRegion("operator_B", pos, pos + length(gene_b_op) - 1, OPERATOR, "B"))
    pos += length(gene_b_op)
    push!(regions, AnnotatedRegion("promoter_B", pos, pos + length(gene_b_prom) - 1, PROMOTER, "B"))
    pos += length(gene_b_prom)
    push!(regions, AnnotatedRegion("rbs_B", pos, pos + length(gene_b_rbs) - 1, RBS, "B"))
    pos += length(gene_b_rbs)
    push!(regions, AnnotatedRegion("cds_B", pos, pos + length(gene_b_cds) - 1, CDS, "B"))

    return full_seq, regions
end

"""
    mutate_sequence(seq, regions; n_mut=1, rates=nothing, transition_bias=2.0, rng=default_rng())
        -> (String, Vector{Mutation})

Introduce controlled mutations constrained to annotated regions.
Supports substitutions (with transition bias), insertions, and deletions.
"""
function mutate_sequence(
    seq::String,
    regions::Vector{AnnotatedRegion};
    n_mut::Int=1,
    sub_rate::Float64=0.7,
    ins_rate::Float64=0.15,
    del_rate::Float64=0.15,
    transition_bias::Float64=2.0,
    rng::AbstractRNG=default_rng()
)
    if isempty(seq) || isempty(regions) || n_mut <= 0
        return seq, Mutation[]
    end

    total_rate = sub_rate + ins_rate + del_rate
    p_sub = sub_rate / total_rate
    p_ins = ins_rate / total_rate

    chars = collect(seq)
    mutations = Mutation[]

    for _ in 1:n_mut
        reg = rand(rng, regions)
        reg_len = reg.stop - reg.start + 1
        reg_len <= 0 && continue

        pos = rand(rng, reg.start:reg.stop)
        orig_char = chars[pos]

        r = rand(rng)
        if r < p_sub
            # Substitution with transition bias
            # P(transition) = transition_bias / (transition_bias + 2)
            p_trans = transition_bias / (transition_bias + 2.0)
            rep_char = if rand(rng) < p_trans && haskey(TRANSITIONS, orig_char)
                TRANSITIONS[orig_char]
            else
                rand(rng, TRANSVERSIONS[orig_char])
            end
            chars[pos] = rep_char
            push!(mutations, Mutation(pos, string(orig_char), string(rep_char), SUBSTITUTION, reg.name))

        elseif r < p_sub + p_ins
            # Insertion (1 to 3 nucleotides)
            ins_len = rand(rng, 1:3)
            ins_str = String([rand(rng, NUCLEOTIDES) for _ in 1:ins_len])
            # Insert after pos
            for (offset, ch) in enumerate(ins_str)
                insert!(chars, min(pos + offset, length(chars) + 1), ch)
            end
            push!(mutations, Mutation(pos, "", ins_str, INSERTION, reg.name))

        else
            # Deletion (1 to 3 nucleotides, not exceeding region boundary)
            max_del = min(3, reg.stop - pos + 1)
            del_len = rand(rng, 1:max_del)
            del_chars = chars[pos:(pos + del_len - 1)]
            deleteat!(chars, pos:(pos + del_len - 1))
            push!(mutations, Mutation(pos, String(del_chars), "", DELETION, reg.name))
        end
    end

    return String(chars), mutations
end

end # module SequenceMutator
