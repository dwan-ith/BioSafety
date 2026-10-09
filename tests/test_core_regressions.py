"""Regression tests for scientific and reproducibility invariants."""

import random
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis import classify_failure, compute_robustness
from analysis.robustness_metrics import compute_region_failure_matrix
from main import (
    DEFAULT_PARAMS,
    _combine_stochastic_ensembles,
    _extract_mutated_region,
    map_mutations_to_parameters,
    run_monte_carlo,
)
from mapping import promoter_to_tx_rate
from mutation_engine import MutationType, mutate_sequence
from mutation_engine.mutation_types import Mutation, RegionType
from mutation_engine.sequence_mutator import generate_toggle_switch_sequence
from simulation.deterministic import get_default_model, simulate_deterministic


class TestSequenceMutationRegressions(unittest.TestCase):
    def test_generated_coding_sequences_are_complete_orfs(self):
        sequence, regions = generate_toggle_switch_sequence(seed=7)
        coding_regions = [r for r in regions if r.region_type == RegionType.CDS]

        for region in coding_regions:
            cds = sequence[region.start:region.end]
            self.assertEqual(len(cds) % 3, 0, region.name)
            self.assertTrue(cds.startswith('ATG'), region.name)
            self.assertIn(cds[-3:], {'TAA', 'TAG', 'TGA'}, region.name)

    def test_zero_per_base_rate_produces_no_mutations(self):
        sequence, regions = generate_toggle_switch_sequence(seed=3)
        mutant, mutations = mutate_sequence(
            sequence, regions, per_base_rate=0.0, seed=11
        )
        self.assertEqual(mutant, sequence)
        self.assertEqual(mutations, [])

    def test_seed_does_not_modify_global_python_rng(self):
        sequence, regions = generate_toggle_switch_sequence(seed=3)
        random.seed(123)
        expected = random.random()
        random.seed(123)
        mutate_sequence(sequence, regions, n_mut=2, seed=11)
        observed = random.random()
        self.assertEqual(observed, expected)

    def test_deletion_never_crosses_its_region_boundary(self):
        sequence, regions = generate_toggle_switch_sequence(seed=5)
        first = regions[0]
        rates = {
            'substitution_rate': 0.0,
            'insertion_rate': 0.0,
            'deletion_rate': 1.0,
        }
        for seed in range(100):
            _, mutations = mutate_sequence(
                sequence,
                [first],
                n_mut=first.length,
                rates=rates,
                seed=seed,
            )
            for mutation in mutations:
                self.assertLessEqual(
                    mutation.position + len(mutation.original), first.end
                )


class TestMappingRegressions(unittest.TestCase):
    def setUp(self):
        self.sequence, self.regions = generate_toggle_switch_sequence(seed=19)

    def test_unchanged_affected_region_has_unit_relative_effect(self):
        promoter = next(r for r in self.regions if r.name == 'promoter_A')
        position = promoter.start
        mutation = Mutation(
            position,
            MutationType.SUBSTITUTION,
            self.sequence[position],
            self.sequence[position],
            promoter,
        )
        mapped = map_mutations_to_parameters(
            [mutation], self.sequence, self.sequence, self.regions, DEFAULT_PARAMS
        )
        self.assertAlmostEqual(mapped['tx_A'], DEFAULT_PARAMS['tx_A'])

    def test_multi_hit_promoter_is_scored_once(self):
        promoter = next(r for r in self.regions if r.name == 'promoter_A')
        positions = [promoter.start + 6, promoter.start + 30]
        mutant = list(self.sequence)
        mutations = []
        for position in positions:
            replacement = 'A' if mutant[position] != 'A' else 'C'
            mutations.append(Mutation(
                position,
                MutationType.SUBSTITUTION,
                mutant[position],
                replacement,
                promoter,
            ))
            mutant[position] = replacement
        mutant = ''.join(mutant)

        mapped = map_mutations_to_parameters(
            mutations, mutant, self.sequence, self.regions, DEFAULT_PARAMS
        )
        original_region = self.sequence[promoter.start:promoter.end]
        mutant_region = mutant[promoter.start:promoter.end]
        expected = (
            promoter_to_tx_rate(mutant_region, add_noise=False)
            / promoter_to_tx_rate(original_region, add_noise=False)
        )
        self.assertAlmostEqual(mapped['tx_A'], expected)

    def test_upstream_indel_coordinate_shift_is_recovered(self):
        operator = self.regions[0]
        downstream = self.regions[1]
        position = operator.start + 2
        inserted = 'GG'
        mutant = self.sequence[:position + 1] + inserted + self.sequence[position + 1:]
        mutation = Mutation(
            position,
            MutationType.INSERTION,
            '',
            inserted,
            operator,
        )
        extracted = _extract_mutated_region(mutant, downstream, [mutation])
        self.assertEqual(
            extracted, self.sequence[downstream.start:downstream.end]
        )


class TestSimulationAndMetricsRegressions(unittest.TestCase):
    def test_default_reference_is_bistable(self):
        # Force scipy backend so the test doesn't trigger JuliaBridge init
        # (which runs Pkg.instantiate and is slow/blocking in a fresh process).
        result = simulate_deterministic(
            get_default_model(), parameters=DEFAULT_PARAMS, backend="scipy"
        )
        self.assertTrue(result['reached_steady_state'])
        self.assertEqual(classify_failure(result).mode.value, 'bistable')

    def test_nonconverged_trajectory_is_not_called_a_phenotype(self):
        result = {
            'simulation_successful': True,
            'reached_steady_state': False,
            'steady_state_A_highA': 10.0,
            'steady_state_B_highA': 0.1,
            'steady_state_A_highB': 0.1,
            'steady_state_B_highB': 10.0,
            'result_highA': {'A': np.ones(10), 'B': np.ones(10)},
            'result_highB': {'A': np.ones(10), 'B': np.ones(10)},
        }
        self.assertEqual(
            classify_failure(result).mode.value, 'simulation_failed'
        )

    def test_seed_zero_is_reproducible(self):
        kwargs = dict(
            n_variants=3,
            n_mutations=1,
            mutation_rates={
                'substitution_rate': 0.7,
                'insertion_rate': 0.15,
                'deletion_rate': 0.15,
            },
            base_params=DEFAULT_PARAMS,
            use_stochastic=False,
            stochastic_runs=2,
            seed=0,
            quiet=True,
            sim_backend="scipy",
        )
        first = run_monte_carlo(**kwargs)
        second = run_monte_carlo(**kwargs)
        pd.testing.assert_frame_equal(first, second)

    def test_robustness_reports_wilson_interval_and_all_hits(self):
        results = pd.DataFrame({
            'failure_label': ['bistable', 'loss_of_bistability'],
            'region': ['promoter_A', 'promoter_A'],
            'mutation_type': ['substitution', 'substitution'],
            'mutation_regions': [
                ['promoter_A', 'rbs_A'],
                ['promoter_A'],
            ],
            'mutation_types': [
                ['substitution', 'insertion'],
                ['substitution'],
            ],
        })
        metrics = compute_robustness(results)
        interval = metrics['robustness_ci_95']
        self.assertLess(interval['lower'], 0.5)
        self.assertGreater(interval['upper'], 0.5)
        self.assertEqual(
            metrics['region_vulnerability']['rbs_A']['total_mutations'], 1
        )
        self.assertIn('insertion', metrics['mutation_type_effects'])

        matrix = compute_region_failure_matrix(
            results,
            [
                {'name': 'promoter_A'},
                {'name': 'rbs_A'},
            ],
        )
        rbs_index = matrix['region_labels'].index('rbs_A')
        bistable_index = matrix['mode_labels'].index('bistable')
        self.assertEqual(matrix['matrix'][rbs_index, bistable_index], 1.0)

    def test_stochastic_ensembles_keep_two_initial_states_distinct(self):
        high_a = {
            'simulation_successful': True,
            'final_A_distribution': [9.0, 10.0, 11.0],
            'final_B_distribution': [0.1, 0.2, 0.3],
            'mean_A': np.array([1.0, 10.0]),
            'mean_B': np.array([1.0, 0.2]),
            'time': np.array([0.0, 1.0]),
            'error_message': None,
        }
        high_b = {
            'simulation_successful': True,
            'final_A_distribution': [0.1, 0.2, 0.3],
            'final_B_distribution': [9.0, 10.0, 11.0],
            'mean_A': np.array([1.0, 0.2]),
            'mean_B': np.array([1.0, 10.0]),
            'time': np.array([0.0, 1.0]),
            'error_message': None,
        }
        combined = _combine_stochastic_ensembles(high_a, high_b)
        self.assertEqual(combined['steady_state_A_highA'], 10.0)
        self.assertEqual(combined['steady_state_B_highB'], 10.0)
        self.assertNotEqual(
            combined['steady_state_A_highA'],
            combined['steady_state_A_highB'],
        )


if __name__ == '__main__':
    unittest.main()
