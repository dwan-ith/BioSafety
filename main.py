#!/usr/bin/env python3
"""
Genetic Circuit Mutation Simulator - Main CLI

This is the main entry point for running Monte Carlo mutation simulations
on the toggle switch genetic circuit.

The pipeline:
1. Generate N mutant sequences from the wild-type toggle switch
2. Map sequence mutations to parameter perturbations
3. Simulate each mutant using deterministic ODE (or optional stochastic)
4. Classify failure modes
5. Output results.csv, failure_heatmap.png, and robustness_summary.json

Usage:
    python main.py --n 1000
    python main.py --n 100 --stochastic --output-dir ./results

Author: Genetic Circuit Mutation Simulator
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import warnings

import numpy as np
import pandas as pd

# Suppress matplotlib backend warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Import package modules
from mutation_engine import mutate_sequence, AnnotatedRegion, MutationType
from mutation_engine.mutation_types import RegionType
from mutation_engine.sequence_mutator import generate_toggle_switch_sequence

from mapping import promoter_to_tx_rate, rbs_to_tl_rate, cds_to_protein_effect
from mapping.cds_mapping import operator_to_binding_params

from simulation.deterministic import (
    simulate_deterministic, 
    get_default_model,
    create_mutant_model
)
from simulation.stochastic import simulate_gillespie

from analysis import classify_failure, FailureMode, compute_robustness
from analysis.robustness_metrics import (
    compute_position_failure_rates,
    compute_region_failure_matrix,
)

from visualization.heatmaps import (
    plot_failure_heatmap,
    plot_region_failure_heatmap,
    plot_failure_mode_pie,
    create_summary_figure
)


# Default parameter values for wild-type toggle switch
DEFAULT_PARAMS = {
    'tx_A': 1.0,
    'tx_B': 1.0,
    'tl_A': 1.0,
    'tl_B': 1.0,
    'Kd': 1.0,
    'n': 2.0,
    'leakiness': 1e-4,
}

# Parameter bounds (biologically plausible ranges)
PARAM_BOUNDS = {
    'tx_A': (1e-4, 1e2),
    'tx_B': (1e-4, 1e2),
    'tl_A': (1e-4, 1e2),
    'tl_B': (1e-4, 1e2),
    'Kd': (1e-3, 1e3),
    'n': (1.0, 6.0),
    'leakiness': (0.0, 1.0),
}


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run Monte Carlo mutation simulation on toggle switch circuit',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --n 1000
    python main.py --n 500 --mutations-per-variant 3
    python main.py --n 100 --stochastic --stochastic-runs 50
    python main.py --n 1000 --output-dir ./my_results --seed 42
        """
    )
    
    parser.add_argument(
        '--n', type=int, default=1000,
        help='Number of mutant variants to generate (default: 1000)'
    )
    
    parser.add_argument(
        '--mutations-per-variant', type=int, default=1,
        help='Number of mutations per variant (default: 1)'
    )
    
    parser.add_argument(
        '--stochastic', action='store_true',
        help='Use stochastic Gillespie simulation instead of deterministic ODE'
    )
    
    parser.add_argument(
        '--stochastic-runs', type=int, default=100,
        help='Number of stochastic runs per initial state and variant (default: 100)'
    )
    
    parser.add_argument(
        '--output-dir', type=str, default='.',
        help='Output directory for results (default: current directory)'
    )
    
    parser.add_argument(
        '--seed', type=int, default=None,
        help='Random seed for reproducibility'
    )
    
    parser.add_argument(
        '--substitution-rate', type=float, default=0.7,
        help='Relative rate of substitution mutations (default: 0.7)'
    )
    
    parser.add_argument(
        '--insertion-rate', type=float, default=0.15,
        help='Relative rate of insertion mutations (default: 0.15)'
    )
    
    parser.add_argument(
        '--deletion-rate', type=float, default=0.15,
        help='Relative rate of deletion mutations (default: 0.15)'
    )
    
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress progress output'
    )

    # Base Parameter Overrides
    parser.add_argument('--base-tx', type=float, default=1.0, help='Base transcription rate')
    parser.add_argument('--base-tl', type=float, default=1.0, help='Base translation rate')
    parser.add_argument('--base-Kd', type=float, default=1.0, help='Base dissociation constant')
    parser.add_argument('--base-n', type=float, default=2.0, help='Base Hill coefficient')
    parser.add_argument(
        '--base-leakiness', type=float, default=1e-4,
        help='Basal transcription while fully repressed (default: 1e-4)'
    )
    
    return parser.parse_args()


def map_mutations_to_parameters(
    mutations: List,
    mutated_seq: str,
    original_seq: str,
    regions: List[AnnotatedRegion],
    base_params: Dict[str, float],
    add_noise: bool = False,
) -> Dict[str, float]:
    """
    Map sequence mutations to parameter perturbations.
    
    For each mutation:
    - Promoter mutations: affect tx_* (transcription)
    - RBS mutations: affect tl_* (translation)
    - CDS mutations: affect protein function (can reduce tx/tl to 0)
    - Operator mutations: affect Kd and n (repressor binding)
    
    Args:
        mutations: List of Mutation objects
        mutated_seq: Full mutated sequence
        original_seq: Original wild-type sequence
        regions: List of AnnotatedRegion objects
        base_params: Base (wild-type) parameter dict
    
    Returns:
        Dict of perturbed parameters
    """
    params = {**DEFAULT_PARAMS, **base_params}

    # Score every affected region once. This matters for multi-hit variants:
    # repeatedly scoring the same final region would compound one combined
    # sequence effect N times.
    affected_regions = {
        mutation.region.name: mutation.region
        for mutation in mutations
        if mutation.region is not None
    }

    for region in affected_regions.values():
        region_type = region.region_type
        gene = region.gene  # 'A' or 'B'

        # Indels upstream of a region shift its coordinates in the final
        # sequence, while indels inside the region also shift its end.
        region_seq = _extract_mutated_region(mutated_seq, region, mutations)
        original_region_seq = original_seq[region.start:region.end]
        
        if region_type == RegionType.PROMOTER:
            # Promoter mutation -> affects transcription rate
            mutant_score = promoter_to_tx_rate(region_seq, add_noise=add_noise)
            wt_score = promoter_to_tx_rate(
                original_region_seq, add_noise=False
            )
            multiplier = mutant_score / max(wt_score, 1e-12)
            
            param_name = f'tx_{gene}' if gene else 'tx_A'
            params[param_name] = params[param_name] * multiplier
            
        elif region_type == RegionType.RBS:
            # RBS mutation -> affects translation rate
            mutant_score = rbs_to_tl_rate(region_seq, add_noise=add_noise)
            wt_score = rbs_to_tl_rate(original_region_seq, add_noise=False)
            multiplier = mutant_score / max(wt_score, 1e-12)
            
            param_name = f'tl_{gene}' if gene else 'tl_A'
            params[param_name] = params[param_name] * multiplier
            
        elif region_type == RegionType.CDS:
            # CDS mutation -> can cause nonsense/frameshift
            effect = cds_to_protein_effect(
                region_seq, 
                original_seq=original_region_seq,
                add_noise=add_noise
            )
            
            effect_mult = effect['effect_multiplier']
            
            # CDS damage reduces both transcription and translation
            # (modeling mRNA decay triggered by premature stop)
            param_tx = f'tx_{gene}' if gene else 'tx_A'
            param_tl = f'tl_{gene}' if gene else 'tl_A'
            
            params[param_tx] = params[param_tx] * effect_mult
            params[param_tl] = params[param_tl] * effect_mult
            
        elif region_type == RegionType.OPERATOR:
            # Operator mutation -> affects repressor binding
            binding = operator_to_binding_params(
                region_seq,
                original_seq=original_region_seq,
                add_noise=add_noise
            )
            
            params['Kd'] = params['Kd'] * binding['kd_multiplier']
            params['n'] = params['n'] * binding['n_multiplier']
    
    # Clamp parameters to biologically plausible bounds
    for param_name, (min_val, max_val) in PARAM_BOUNDS.items():
        if param_name in params:
            params[param_name] = np.clip(params[param_name], min_val, max_val)
    
    return params


def _extract_mutated_region(
    mutated_seq: str,
    region: AnnotatedRegion,
    mutations: List,
) -> str:
    """Extract a region from a final sequence using original coordinates."""
    start_shift = 0
    end_shift = 0

    for mutation in mutations:
        delta = len(mutation.replacement) - len(mutation.original)
        if mutation.position < region.start:
            start_shift += delta
        if mutation.position < region.end:
            end_shift += delta

    start = region.start + start_shift
    end = region.end + end_shift
    return mutated_seq[start:end]


def run_monte_carlo(
    n_variants: int,
    n_mutations: int,
    mutation_rates: Dict[str, float],
    base_params: Dict[str, float],
    use_stochastic: bool,
    stochastic_runs: int,
    seed: Optional[int],
    quiet: bool,
    sim_backend=None,
) -> pd.DataFrame:
    """
    Run Monte Carlo mutation simulation.
    
    Args:
        n_variants: Number of mutant variants to generate
        n_mutations: Mutations per variant
        mutation_rates: Dict with substitution/insertion/deletion rates
        base_params: Base parameter values
        use_stochastic: Whether to use stochastic simulation
        stochastic_runs: Number of runs for stochastic sim
        seed: Random seed
        quiet: Suppress progress output
    
    Returns:
        DataFrame with simulation results
    """
    if n_variants <= 0:
        raise ValueError("n_variants must be greater than zero")
    if n_mutations < 0:
        raise ValueError("n_mutations must be non-negative")
    if stochastic_runs <= 0:
        raise ValueError("stochastic_runs must be greater than zero")
    _validate_base_parameters(base_params)
    rate_values = [
        mutation_rates.get(name, default)
        for name, default in (
            ('substitution_rate', 0.7),
            ('insertion_rate', 0.15),
            ('deletion_rate', 0.15),
        )
    ]
    if any(not np.isfinite(value) or value < 0 for value in rate_values):
        raise ValueError("Mutation weights must be finite and non-negative")
    if sum(rate_values) == 0:
        raise ValueError("At least one mutation weight must be greater than zero")
    
    # Generate wild-type sequence and regions
    wt_sequence, regions = generate_toggle_switch_sequence(seed=seed)
    
    # Get base model
    base_model = get_default_model()
    
    # Storage for results
    results = []
    
    start_time = time.time()
    
    for i in range(n_variants):
        if not quiet and (i + 1) % 100 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (n_variants - i - 1) / rate
            print(f"Progress: {i+1}/{n_variants} ({100*(i+1)/n_variants:.1f}%) "
                  f"- ETA: {eta:.1f}s")
        
        try:
            # Generate mutant
            mutated_seq, mutations = mutate_sequence(
                wt_sequence,
                regions,
                n_mut=n_mutations,
                rates=mutation_rates,
                seed=seed + i if seed is not None else None
            )
            
            # Map to parameters
            perturbed_params = map_mutations_to_parameters(
                mutations,
                mutated_seq,
                wt_sequence,
                regions,
                base_params
            )
            
            # Run simulation
            if use_stochastic:
                variant_seed = seed + i if seed is not None else None
                high_a_ensemble = simulate_gillespie(
                    base_model,
                    n_runs=stochastic_runs,
                    parameters=perturbed_params,
                    seed=variant_seed,
                    initial_conditions={
                        'A': 10.0, 'B': 0.0,
                        'mRNA_A': 1.0, 'mRNA_B': 0.0,
                    },
                )
                high_b_seed = (
                    variant_seed + stochastic_runs
                    if variant_seed is not None else None
                )
                high_b_ensemble = simulate_gillespie(
                    base_model,
                    n_runs=stochastic_runs,
                    parameters=perturbed_params,
                    seed=high_b_seed,
                    initial_conditions={
                        'A': 0.0, 'B': 10.0,
                        'mRNA_A': 0.0, 'mRNA_B': 1.0,
                    },
                )
                sim_result = _combine_stochastic_ensembles(
                    high_a_ensemble, high_b_ensemble
                )
            else:
                sim_result = simulate_deterministic(
                    base_model,
                    parameters=perturbed_params,
                    backend=sim_backend,
                )
            
            # Classify failure mode
            classification = classify_failure(sim_result)
            
            # Build result row
            mutation_strs = [str(m) for m in mutations]
            mutation_positions = [m.position for m in mutations]
            mutation_types = [m.mutation_type.value for m in mutations]
            first_region = mutations[0].region.name if mutations and mutations[0].region else ''
            first_type = mutations[0].mutation_type.value if mutations else ''
            mutation_regions = [
                m.region.name for m in mutations if m.region is not None
            ]
            
            result_row = {
                'variant_id': i,
                'n_mutations': len(mutations),
                'mutations': ';'.join(mutation_strs),
                'mutation_positions': mutation_positions,
                'mutation_type': first_type,
                'region': first_region,
                'mutation_types': mutation_types,
                'mutation_regions': mutation_regions,
                'mutated_sequence': mutated_seq[:100] + '...',  # Truncate for storage
                
                # Parameters
                'param_tx_A': perturbed_params['tx_A'],
                'param_tx_B': perturbed_params['tx_B'],
                'param_tl_A': perturbed_params['tl_A'],
                'param_tl_B': perturbed_params['tl_B'],
                'param_Kd': perturbed_params['Kd'],
                'param_n': perturbed_params['n'],
                'param_leakiness': perturbed_params['leakiness'],
                
                # Steady states
                'ss_A_highA': sim_result.get('steady_state_A_highA', 0),
                'ss_B_highA': sim_result.get('steady_state_B_highA', 0),
                'ss_A_highB': sim_result.get('steady_state_A_highB', 0),
                'ss_B_highB': sim_result.get('steady_state_B_highB', 0),
                
                # Classification
                'failure_label': classification.mode.value,
                'classification_confidence': classification.confidence,
                
                # Simulation status
                'simulation_successful': sim_result.get(
                    'simulation_successful', False
                ),
                'simulation_backend': sim_result.get('backend', 'unknown'),
            }
            
            results.append(result_row)
            
        except Exception as e:
            # Record failed simulation
            results.append({
                'variant_id': i,
                'n_mutations': 0,
                'mutations': '',
                'mutation_positions': [],
                'mutation_type': '',
                'region': '',
                'mutation_types': [],
                'mutation_regions': [],
                'mutated_sequence': '',
                'param_tx_A': np.nan,
                'param_tx_B': np.nan,
                'param_tl_A': np.nan,
                'param_tl_B': np.nan,
                'param_Kd': np.nan,
                'param_n': np.nan,
                'param_leakiness': np.nan,
                'ss_A_highA': 0,
                'ss_B_highA': 0,
                'ss_A_highB': 0,
                'ss_B_highB': 0,
                'failure_label': 'simulation_failed',
                'classification_confidence': 1.0,
                'simulation_successful': False,
                'simulation_backend': 'none',
                'error': str(e)
            })
    
    return pd.DataFrame(results)


def _combine_stochastic_ensembles(
    high_a: Dict[str, Any],
    high_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Adapt two stochastic ensembles to the classifier's two-start schema."""
    successful = bool(
        high_a.get('simulation_successful')
        and high_b.get('simulation_successful')
    )

    def median_final(ensemble, species):
        values = ensemble.get(f'final_{species}_distribution', [])
        return float(np.median(values)) if len(values) else 0.0

    def mean_trajectory(ensemble):
        return {
            'time': ensemble.get('time'),
            'A': ensemble.get('mean_A'),
            'B': ensemble.get('mean_B'),
        }

    return {
        'simulation_successful': successful,
        'error_message': (
            high_a.get('error_message') or high_b.get('error_message')
        ),
        'time': high_a.get('time'),
        'result_highA': mean_trajectory(high_a),
        'result_highB': mean_trajectory(high_b),
        'steady_state_A_highA': median_final(high_a, 'A'),
        'steady_state_B_highA': median_final(high_a, 'B'),
        'steady_state_A_highB': median_final(high_b, 'A'),
        'steady_state_B_highB': median_final(high_b, 'B'),
        'stochastic_ensembles': {'highA': high_a, 'highB': high_b},
        'backend': 'roadrunner_gillespie',
    }


def _validate_base_parameters(base_params: Dict[str, float]) -> None:
    """Reject invalid reference parameters instead of silently clamping them."""
    for name, (lower, upper) in PARAM_BOUNDS.items():
        value = base_params.get(name, DEFAULT_PARAMS[name])
        if not np.isfinite(value) or not lower <= value <= upper:
            raise ValueError(
                f"Base parameter {name!r} must be finite and within "
                f"[{lower}, {upper}], got {value!r}"
            )


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("GENETIC CIRCUIT MUTATION SIMULATOR")
    print("=" * 60)
    print(f"Variants to generate: {args.n}")
    print(f"Mutations per variant: {args.mutations_per_variant}")
    print(f"Simulation mode: {'Stochastic' if args.stochastic else 'Deterministic'}")
    print(f"Output directory: {args.output_dir}")
    if args.seed is not None:
        print(f"Random seed: {args.seed}")
    print("=" * 60)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Mutation rates
    mutation_rates = {
        'substitution_rate': args.substitution_rate,
        'insertion_rate': args.insertion_rate,
        'deletion_rate': args.deletion_rate
    }
    
    # Run Monte Carlo simulation
    print("\nRunning Monte Carlo simulation...")
    start_time = time.time()
    
    # Base parameters
    base_params = {
        'tx_A': args.base_tx,
        'tx_B': args.base_tx,
        'tl_A': args.base_tl,
        'tl_B': args.base_tl,
        'Kd': args.base_Kd,
        'n': args.base_n,
        'leakiness': args.base_leakiness,
    }
    _validate_base_parameters(base_params)

    # Validate the reference phenotype before measuring mutant robustness.
    wt_simulation = simulate_deterministic(
        get_default_model(), parameters=base_params
    )
    wt_classification = classify_failure(wt_simulation)
    print(f"Reference phenotype: {wt_classification.mode.value}")
    if wt_classification.mode != FailureMode.BISTABLE:
        print(
            "WARNING: The reference parameters are not bistable; the reported "
            "score is retention of bistability under this classification, not "
            "robustness of a functional toggle."
        )
    
    results_df = run_monte_carlo(
        n_variants=args.n,
        n_mutations=args.mutations_per_variant,
        mutation_rates=mutation_rates,
        base_params=base_params,
        use_stochastic=args.stochastic,
        stochastic_runs=args.stochastic_runs,
        seed=args.seed,
        quiet=args.quiet
    )
    
    elapsed = time.time() - start_time
    print(f"\nSimulation completed in {elapsed:.2f} seconds")
    print(f"Rate: {args.n / elapsed:.1f} variants/second")
    
    # Save results CSV
    results_path = output_dir / 'results.csv'
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved results to: {results_path}")
    
    # Compute robustness metrics
    print("\nComputing robustness metrics...")
    robustness = compute_robustness(results_df, label_column='failure_label')
    robustness['reference_phenotype'] = wt_classification.mode.value
    robustness['reference_steady_states'] = {
        key: wt_simulation.get(key, 0.0)
        for key in (
            'steady_state_A_highA', 'steady_state_B_highA',
            'steady_state_A_highB', 'steady_state_B_highB',
        )
    }
    
    # Save robustness summary
    robustness_path = output_dir / 'robustness_summary.json'
    
    # Convert numpy types for JSON serialization
    def convert_for_json(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(i) for i in obj]
        return obj
    
    robustness_json = convert_for_json(robustness)
    
    with open(robustness_path, 'w') as f:
        json.dump(robustness_json, f, indent=2)
    
    print(f"Saved robustness summary to: {robustness_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("ROBUSTNESS SUMMARY")
    print("=" * 60)
    print(f"Total variants analyzed: {robustness['total_variants']}")
    print(f"Bistable (functional): {robustness['pct_bistable']:.1f}%")
    print(f"Failed: {robustness['pct_failed']:.1f}%")
    print(f"Robustness score: {robustness['robustness_score']:.3f}")
    ci = robustness['robustness_ci_95']
    print(
        f"95% Wilson interval: [{ci['lower']:.3f}, {ci['upper']:.3f}]"
    )
    print("\nFailure mode distribution:")
    for mode, pct in sorted(robustness['failure_percentages'].items(), 
                            key=lambda x: -x[1]):
        print(f"  {mode}: {pct:.1f}%")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Get regions for visualization
    _, regions = generate_toggle_switch_sequence(seed=args.seed)
    
    # Compute position failure rates
    failure_rates = compute_position_failure_rates(
        results_df,
        position_column='mutation_positions',
        label_column='failure_label'
    )
    
    # Failure heatmap
    heatmap_path = output_dir / 'failure_heatmap.png'
    
    matrix_data = compute_region_failure_matrix(
        results_df, regions, label_column='failure_label'
    )
    matrix = matrix_data['matrix']
    region_names = matrix_data['region_labels']
    failure_modes = matrix_data['mode_labels']
    
    plot_failure_heatmap(
        matrix,
        heatmap_path,
        row_labels=region_names,
        col_labels=[m.replace('_', '\n') for m in failure_modes],
        title='Failure Modes by Genomic Region',
        xlabel='Failure Mode',
        ylabel='Genomic Region',
        annot=True
    )
    
    print(f"Saved failure heatmap to: {heatmap_path}")
    
    # Pie chart
    pie_path = output_dir / 'failure_distribution.png'
    plot_failure_mode_pie(
        robustness['failure_distribution'],
        pie_path,
        title='Failure Mode Distribution'
    )
    print(f"Saved failure distribution to: {pie_path}")
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print(f"\nOutput files:")
    print(f"  - {results_path}")
    print(f"  - {robustness_path}")
    print(f"  - {heatmap_path}")
    print(f"  - {pie_path}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
