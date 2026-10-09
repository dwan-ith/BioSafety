"""
Visualization.jl — Julia-native text/data visualization for toggle switch results.

Provides terminal-ready ASCII plots and structured data exports without requiring
any graphics runtime. For real plots, call the Python `visualization/` layer or use
Plots.jl separately.

Exported API:
  - ascii_bifurcation_plot(branch_x, branch_y; width, height)
  - ascii_heatmap(matrix, row_labels, col_labels)
  - ascii_histogram(values; bins, width)
  - format_sensitivity_table(result::SensitivityResult)
  - format_mc_summary(result::MonteCarloResult)
  - export_tsv(data, headers, path)
"""
module Visualization

using Statistics: mean, std, median
using Printf: @sprintf

export ascii_bifurcation_plot, ascii_heatmap, ascii_histogram,
       format_sensitivity_table, format_mc_summary, export_tsv

# ─── Internal helpers ────────────────────────────────────────────────────────

function _normalize(v::AbstractVector{<:Real}, lo::Real, hi::Real)
    span = hi - lo
    span < 1e-12 && return fill(0.5, length(v))
    clamp.((v .- lo) ./ span, 0.0, 1.0)
end

function _pad(s::AbstractString, n::Int; right::Bool=false)
    ns = ncodeunits(s)
    ns >= n && return s[1:min(ns, n)]
    right ? s * " "^(n - ns) : " "^(n - ns) * s
end

# ─── ASCII bifurcation diagram ───────────────────────────────────────────────

"""
    ascii_bifurcation_plot(branch_x, branch_y; width=70, height=20, xlabel="p", ylabel="SS")

Render a bifurcation branch as an ASCII scatter plot in the terminal.
Returns the plot as a multi-line String.
"""
function ascii_bifurcation_plot(
    branch_x::AbstractVector{<:Real},
    branch_y::AbstractVector{<:Real};
    width::Int  = 70,
    height::Int = 20,
    xlabel::String = "parameter",
    ylabel::String = "steady state",
    fold_x::AbstractVector{<:Real} = Float64[],
    fold_y::AbstractVector{<:Real} = Float64[],
)
    isempty(branch_x) && return "(no data)"

    xlo, xhi = extrema(branch_x)
    ylo, yhi = extrema(branch_y)
    if !isempty(fold_y)
        ylo = min(ylo, minimum(fold_y))
        yhi = max(yhi, maximum(fold_y))
    end

    grid = fill(' ', height, width)

    function plot_point!(xv, yv, ch)
        xi = round(Int, (xv - xlo) / max(xhi - xlo, 1e-12) * (width  - 1)) + 1
        yi = round(Int, (yv - ylo) / max(yhi - ylo, 1e-12) * (height - 1)) + 1
        xi = clamp(xi, 1, width)
        yi = clamp(height - yi + 1, 1, height)
        grid[yi, xi] = ch
    end

    for (x, y) in zip(branch_x, branch_y)
        plot_point!(x, y, '·')
    end
    for (x, y) in zip(fold_x, fold_y)
        plot_point!(x, y, 'F')
    end

    io = IOBuffer()
    # Y-axis label (top)
    println(io, _pad(ylabel, width ÷ 2 + length(ylabel) ÷ 2))
    # Top border
    println(io, "┌" * "─"^width * "┐")
    for row in 1:height
        y_val = yhi - (row - 1) * (yhi - ylo) / max(height - 1, 1)
        label = @sprintf "%7.3g" y_val
        print(io, label, "│")
        print(io, join(grid[row, :]))
        println(io, "│")
    end
    # Bottom border + x-axis
    println(io, " "^8 * "└" * "─"^width * "┘")
    lpad_str = _pad(@sprintf("%.3g", xlo), 9 + 1)
    rpad_str = _pad(@sprintf("%.3g", xhi), width - length(lpad_str))
    println(io, lpad_str * rpad_str)
    println(io, " "^(8 + width ÷ 2 - length(xlabel) ÷ 2) * xlabel)
    return String(take!(io))
end

# ─── ASCII heatmap ───────────────────────────────────────────────────────────

"""
    ascii_heatmap(matrix, row_labels, col_labels; title="")

Render a numeric matrix as an ASCII heatmap using block characters.
Returns a multi-line String.
"""
function ascii_heatmap(
    mat::AbstractMatrix{<:Real},
    row_labels::AbstractVector{<:AbstractString},
    col_labels::AbstractVector{<:AbstractString};
    title::String = "",
)
    nrows, ncols = size(mat)
    blocks = " ░▒▓█"
    lo, hi = minimum(mat), maximum(mat)

    io = IOBuffer()
    isempty(title) || println(io, title)
    # Header row
    max_rl = maximum(length.(row_labels); init=4)
    print(io, " "^(max_rl + 1))
    for cl in col_labels
        print(io, " ", _pad(cl, 5; right=true))
    end
    println(io)

    for (i, rl) in enumerate(row_labels)
        print(io, _pad(rl, max_rl; right=true), " ")
        for j in 1:ncols
            norm_v = (mat[i, j] - lo) / max(hi - lo, 1e-12)
            idx    = clamp(round(Int, norm_v * (length(blocks) - 1)) + 1, 1, length(blocks))
            print(io, " ", blocks[idx]^5)
        end
        println(io)
    end
    return String(take!(io))
end

# ─── ASCII histogram ─────────────────────────────────────────────────────────

"""
    ascii_histogram(values; bins=10, width=50, title="")

Render a 1-D histogram as a horizontal bar chart.
Returns a multi-line String.
"""
function ascii_histogram(
    values::AbstractVector{<:Real};
    bins::Int   = 10,
    width::Int  = 50,
    title::String = "",
)
    isempty(values) && return "(empty)"
    lo, hi = extrema(values)
    lo == hi && (hi = lo + 1.0)
    edges  = range(lo, hi; length=bins + 1)
    counts = zeros(Int, bins)
    for v in values
        idx = clamp(floor(Int, (v - lo) / (hi - lo) * bins) + 1, 1, bins)
        counts[idx] += 1
    end
    maxc = maximum(counts)
    io   = IOBuffer()
    isempty(title) || println(io, title)
    for b in 1:bins
        lo_b = edges[b]
        hi_b = edges[b + 1]
        bar  = "█"^round(Int, counts[b] / max(maxc, 1) * width)
        label = @sprintf "[%6.3g, %6.3g) " lo_b hi_b
        println(io, label, bar, " (", counts[b], ")")
    end
    return String(take!(io))
end

# ─── Sensitivity table ───────────────────────────────────────────────────────

"""
    format_sensitivity_table(names, scores; title="Sensitivity Rankings") -> String

Format a ranked sensitivity table as aligned text.
"""
function format_sensitivity_table(
    names::AbstractVector{<:AbstractString},
    scores::AbstractDict{String, Float64};
    title::String = "Sensitivity Rankings",
)
    io = IOBuffer()
    println(io, title)
    println(io, "─"^42)
    println(io, _pad("Rank", 6; right=true), " ",
                _pad("Parameter", 16; right=true), " ",
                _pad("Score", 10; right=true), " ",
                "Bar")
    println(io, "─"^42)

    ranked = sort(collect(pairs(scores)); by=x->-abs(last(x)))
    max_sc = maximum(abs.(values(scores)); init=1.0)
    for (rank, (name, score)) in enumerate(ranked)
        bar = "█"^round(Int, abs(score) / max_sc * 20)
        neg = score < 0 ? "-" : " "
        println(io,
            _pad(string(rank), 5; right=true), ". ",
            _pad(name, 16; right=true), " ",
            _pad(@sprintf("%s%.4f", neg, abs(score)), 10; right=true), " ",
            bar)
    end
    println(io, "─"^42)
    return String(take!(io))
end

# ─── Monte-Carlo summary ─────────────────────────────────────────────────────

"""
    format_mc_summary(total, bistable_count, mode_counts, robustness_score; title="") -> String

Format a Monte-Carlo run summary for terminal output.
"""
function format_mc_summary(
    total::Int,
    bistable_count::Int,
    mode_counts::Dict{String, Int},
    robustness_score::Float64;
    title::String = "Monte-Carlo Summary",
)
    io = IOBuffer()
    println(io, title)
    println(io, "─"^38)
    println(io, @sprintf "  Total variants  : %d"  total)
    println(io, @sprintf "  Bistable        : %d (%.1f%%)" bistable_count 100*bistable_count/max(total,1))
    println(io, @sprintf "  Robustness score: %.4f" robustness_score)
    println(io, "  Mode breakdown:")
    for (mode, cnt) in sort(collect(pairs(mode_counts)))
        println(io, @sprintf "    %-22s %d" mode cnt)
    end
    println(io, "─"^38)
    return String(take!(io))
end

# ─── TSV export ──────────────────────────────────────────────────────────────

"""
    export_tsv(data::AbstractMatrix, headers::Vector{String}, path::AbstractString)

Write a numeric matrix to a tab-separated file with a header row.
"""
function export_tsv(
    data::AbstractMatrix{<:Real},
    headers::AbstractVector{<:AbstractString},
    path::AbstractString,
)
    open(path, "w") do io
        println(io, join(headers, "\t"))
        for row in eachrow(data)
            println(io, join([@sprintf "%.6g" v for v in row], "\t"))
        end
    end
    return path
end

end # module Visualization
