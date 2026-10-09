#!/usr/bin/env python3
"""
toggle_ml.py — Extended CLI with differentiable-simulation integration.

Subcommands:
  monte-carlo     Run Monte Carlo mutation simulation (with DifferentialEquations.jl or scipy)
  ude-train       Train Universal Differential Equation (UDE) on mutant time-course data
  estimate-params Recover circuit parameters from observed trajectory (inverse problem)
  bifurcation     Map bistability boundaries using continuation analysis
  full-pipeline   Run end-to-end Monte Carlo + UDE + Parameter Estimation + Bifurcation
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

# Ensure root directory is on python path
sys.path.insert(0, str(Path(__file__).parent))

from diffsim import (
    JuliaBridge,
    julia_available,
    UDETrainer,
    ParameterEstimator,
    BifurcationAnalyzer,
)
from simulation.deterministic import simulate_deterministic
from simulation.stochastic import simulate_sde_cle
from analysis.ml_analysis import run_ml_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("toggle_ml")


def cmd_monte_carlo(args):
    """Run Monte Carlo simulation."""
    import main as base_main
    logger.info("Executing Monte Carlo simulation (n=%d, backend=%s)...", args.n, args.backend)
    # Forward to base_main runner
    sys.argv = ["main.py", "--n", str(args.n), "--seed", str(args.seed), "--output-dir", str(args.output_dir)]
    if args.stochastic:
        sys.argv.append("--stochastic")
    base_main.main()


def cmd_ude_train(args):
    """Train UDE on time-course trajectories."""
    logger.info("Starting UDE training (epochs=%d, hidden=%d)...", args.epochs, args.hidden)
    trainer = UDETrainer(hidden_units=args.hidden, learning_rate=args.lr, seed=args.seed)

    # Generate or load training trajectory
    sim_res = simulate_deterministic(
        "", parameters={"tx_A": 1.0, "Kd": 1.0, "n": 2.0}, sim_time=args.sim_time, num_points=101
    )
    t = sim_res["time"].tolist()
    traj = {
        "time": t,
        "A": sim_res["result_highA"]["A"].tolist(),
        "B": sim_res["result_highA"]["B"].tolist(),
        "mRNA_A0": 1.0,
        "mRNA_B0": 0.0,
    }

    res = trainer.train(
        trajectories=[traj],
        n_epochs_adam=int(args.epochs * 0.6),
        n_epochs_bfgs=int(args.epochs * 0.4),
        sim_time=args.sim_time,
    )
    logger.info("UDE Training Complete! Final Loss: %.6f, Backend: %s", res.final_loss, res.backend)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "ude_summary.json"
    with open(summary_path, "w") as f:
        json.dump(res.summary(), f, indent=2)
    logger.info("Saved UDE summary to %s", summary_path)


def cmd_estimate_params(args):
    """Run inverse parameter estimation."""
    logger.info("Starting parameter estimation (starts=%d)...", args.starts)
    estimator = ParameterEstimator()

    # Generate reference trajectory with known ground-truth
    true_params = {"tx_A": 1.5, "tx_B": 1.0, "Kd": 1.2, "n": 2.2}
    sim = simulate_deterministic("", parameters=true_params, sim_time=300.0, num_points=61)
    obs = {
        "time": sim["time"].tolist(),
        "A": sim["result_highA"]["A"].tolist(),
        "B": sim["result_highA"]["B"].tolist(),
    }

    res = estimator.estimate(obs, n_starts=args.starts, seed=args.seed)
    logger.info("Parameter Estimation Complete! Backend: %s", res.backend)
    logger.info("Estimated: %s", res.params_mean)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "param_estimation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(res.summary(), f, indent=2)
    logger.info("Saved parameter estimation to %s", summary_path)


def cmd_bifurcation(args):
    """Run bifurcation continuation analysis."""
    logger.info("Running bifurcation scan for %s in [%.2f, %.2f]...", args.param_x, args.start, args.end)
    analyzer = BifurcationAnalyzer()
    res1d = analyzer.scan_1d(sweep_param=args.param_x, p_start=args.start, p_end=args.end, n_steps=args.steps)
    logger.info("Bifurcation scan complete! Found %d fold bifurcations. Backend: %s", len(res1d.fold_points), res1d.backend)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "bifurcation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(res1d.summary(), f, indent=2)
    logger.info("Saved bifurcation summary to %s", summary_path)


def cmd_full_pipeline(args):
    """Run end-to-end differentiable-simulation pipeline."""
    logger.info("Running complete differentiable-simulation pipeline (N=%d)...", args.n)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Simulate representative trajectories
    sim1 = simulate_deterministic("", parameters={"tx_A": 1.0, "Kd": 1.0}, sim_time=400.0, num_points=81)
    sim2 = simulate_deterministic("", parameters={"tx_A": 1.8, "Kd": 1.2}, sim_time=400.0, num_points=81)
    trajectories = [
        {"time": sim1["time"].tolist(), "A": sim1["result_highA"]["A"].tolist(), "B": sim1["result_highA"]["B"].tolist()},
        {"time": sim2["time"].tolist(), "A": sim2["result_highA"]["A"].tolist(), "B": sim2["result_highA"]["B"].tolist()},
    ]

    report = run_ml_pipeline(
        trajectories=trajectories,
        n_epochs_ude=args.epochs,
        n_starts_estimation=4,
        bifurcation_param="tx_A",
    )

    report_path = out_dir / "ml_pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2)
    logger.info("Full differentiable-simulation pipeline report written to %s", report_path)


def cmd_sensitivity(args):
    """Run global sensitivity analysis and save ranked table."""
    from diffsim.sensitivity import (
        sensitivity_scan, sobol_scan, elementary_effects,
        bistability_margin_metric,
    )
    logger.info("Running sensitivity analysis (method=%s, n=%d)...", args.method, args.n)
    if args.method == "sobol":
        res = sobol_scan(bistability_margin_metric, n=args.n, seed=args.seed)
    elif args.method == "morris":
        res = {"backend": "morris",
               "effects": elementary_effects(bistability_margin_metric, seed=args.seed)}
    else:
        res = sensitivity_scan(bistability_margin_metric, n=args.n, seed=args.seed)
        res["backend"] = "lhs_prcc"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sensitivity_summary.json"
    with open(path, "w") as f:
        json.dump(res, f, indent=2, default=float)
    logger.info("Saved sensitivity summary to %s (ranked=%s)", path, res.get("ranked"))


def cmd_sbml_export(args):
    """Export the toggle model to SBML Level 3."""
    from diffsim.sbml import toggle_to_sbml
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = toggle_to_sbml({"tx_A": args.tx_A, "Kd": args.Kd})
    path = out_dir / "toggle_switch.xml"
    path.write_text(doc)
    logger.info("Saved SBML model to %s", path)


def main():
    parser = argparse.ArgumentParser(description="Toggle Switch Mutation Simulator (differentiable-simulation CLI)")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # monte-carlo
    mc = subparsers.add_parser("monte-carlo", help="Run Monte Carlo simulation")
    mc.add_argument("--n", type=int, default=100)
    mc.add_argument("--seed", type=int, default=42)
    mc.add_argument("--stochastic", action="store_true")
    mc.add_argument("--backend", type=str, default="auto")
    mc.add_argument("--output-dir", type=str, default="./results")
    mc.set_defaults(func=cmd_monte_carlo)

    # ude-train
    ude = subparsers.add_parser("ude-train", help="Train Universal Differential Equation")
    ude.add_argument("--epochs", type=int, default=150)
    ude.add_argument("--hidden", type=int, default=16)
    ude.add_argument("--lr", type=float, default=1e-3)
    ude.add_argument("--sim-time", type=float, default=500.0)
    ude.add_argument("--seed", type=int, default=42)
    ude.add_argument("--output-dir", type=str, default="./results")
    ude.set_defaults(func=cmd_ude_train)

    # estimate-params
    est = subparsers.add_parser("estimate-params", help="Inverse problem parameter estimation")
    est.add_argument("--starts", type=int, default=4)
    est.add_argument("--seed", type=int, default=42)
    est.add_argument("--output-dir", type=str, default="./results")
    est.set_defaults(func=cmd_estimate_params)

    # bifurcation
    bif = subparsers.add_parser("bifurcation", help="Continuation-based bifurcation analysis")
    bif.add_argument("--param-x", type=str, default="tx_A")
    bif.add_argument("--start", type=float, default=0.1)
    bif.add_argument("--end", type=float, default=8.0)
    bif.add_argument("--steps", type=int, default=40)
    bif.add_argument("--output-dir", type=str, default="./results")
    bif.set_defaults(func=cmd_bifurcation)

    # full-pipeline
    full = subparsers.add_parser("full-pipeline", help="Run end-to-end differentiable-simulation pipeline")
    full.add_argument("--n", type=int, default=100)
    full.add_argument("--epochs", type=int, default=100)
    full.add_argument("--seed", type=int, default=42)
    full.add_argument("--output-dir", type=str, default="./results")
    full.set_defaults(func=cmd_full_pipeline)

    # sensitivity
    sens = subparsers.add_parser("sensitivity", help="Global sensitivity analysis (LHS/PRCC)")
    sens.add_argument("--n", type=int, default=128)
    sens.add_argument("--seed", type=int, default=42)
    sens.add_argument("--method", type=str, default="prcc", choices=["prcc", "sobol", "morris"])
    sens.add_argument("--output-dir", type=str, default="./results")
    sens.set_defaults(func=cmd_sensitivity)

    # sbml-export
    sbml = subparsers.add_parser("sbml-export", help="Export toggle model to SBML Level 3")
    sbml.add_argument("--output-dir", type=str, default="./results")
    sbml.add_argument("--tx-A", type=float, default=1.0, dest="tx_A")
    sbml.add_argument("--Kd", type=float, default=1.0)
    sbml.set_defaults(func=cmd_sbml_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
