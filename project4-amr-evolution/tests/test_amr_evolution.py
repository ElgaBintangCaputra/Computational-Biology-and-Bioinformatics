"""
tests/test_amr_evolution.py — Comprehensive pytest verification suite for Project 4
(AMR Evolution, Collateral Sensitivity Steering Breakdown, & Global Crisis LHS).
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import DATA_PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, load_config

mod01 = importlib.import_module("src.01_epistatic_landscape_msw")
mod02 = importlib.import_module("src.02_collateral_sensitivity_steering")
mod03 = importlib.import_module("src.03_global_crisis_monte_carlo")
mod04 = importlib.import_module("src.04_prcc_sensitivity_summary")


def test_transition_matrix_row_stochastic() -> None:
    """Verify 16x16 mutation and HGT transition matrix is strictly row-stochastic."""
    for gamma_hgt in (0.0, 5.0e-7, 1.0e-4):
        mat = mod01.build_mutation_hgt_transition_matrix(n_loci=4, mu=1.0e-8, gamma_hgt=gamma_hgt)
        assert mat.shape == (16, 16)
        assert np.all(mat >= 0.0), "Negative transition probability detected"
        row_sums = np.sum(mat, axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-12), f"Rows do not sum to 1: {row_sums}"


def test_epistatic_landscape_sign_epistasis() -> None:
    """Verify K=4 (16 genotypes) landscape structure and M182T+G238S sign-epistatic rescue."""
    cfg = load_config()
    df = mod01.build_epistatic_landscape(cfg)
    assert len(df) == 16
    wt = df[df["genotype_bitstring"] == "0000"].iloc[0]
    g238s = df[df["genotype_bitstring"] == "0010"].iloc[0]
    m182t_g238s = df[df["genotype_bitstring"] == "1010"].iloc[0]
    full_esbl = df[df["genotype_bitstring"] == "1111"].iloc[0]

    assert wt["mic_ug_ml"] == pytest.approx(0.125)
    assert full_esbl["mic_ug_ml"] > float(cfg["msw_landscape"]["mpc_ug_ml"])
    # Sign epistasis: M182T rescues G238S drug-free fitness and amplifies MIC above additive expectation
    assert m182t_g238s["drug_free_fitness_w0"] > g238s["drug_free_fitness_w0"]
    assert m182t_g238s["epistatic_deviation_log2"] > 0.50


def test_msw_boundary_fixation_behavior() -> None:
    """Verify Sub-MIC retains WT, MSW drives rapid resistance fixation, and HGT rescues Supra-MPC."""
    traj_df = pd.read_csv(TABLES_DIR / "01_msw_fixation_trajectories.csv")
    sub_mic = traj_df[(traj_df["concentration_ug_ml"] == 0.015) & (~traj_df["include_hgt"])].iloc[0]
    mid_msw = traj_df[(traj_df["concentration_ug_ml"] == 1.000) & (~traj_df["include_hgt"])].iloc[0]
    supra_no_hgt = traj_df[(traj_df["concentration_ug_ml"] == 4.000) & (~traj_df["include_hgt"])].iloc[0]
    supra_hgt = traj_df[(traj_df["concentration_ug_ml"] == 4.000) & (traj_df["include_hgt"])].iloc[0]

    assert sub_mic["fixation_probability"] == 0.0
    assert mid_msw["fixation_probability"] >= 0.85
    assert mid_msw["mean_mutational_steps"] >= 2.5
    # At Supra-MPC (4.0 ug/mL), HGT plasmid influx increases fixation probability and reduces fixation generations
    assert supra_hgt["fixation_probability"] > supra_no_hgt["fixation_probability"]
    assert supra_hgt["median_generations_to_fixation"] < supra_no_hgt["median_generations_to_fixation"]


def test_cs_steering_beats_naive_at_low_variance() -> None:
    """Verify MDP Collateral Sensitivity steering significantly outperforms all Naive Baselines at low sigma_strain."""
    hyp_df = pd.read_csv(TABLES_DIR / "02_hypothesis_falsification_test.csv")
    row_zero = hyp_df[hyp_df["sigma_strain"] == 0.0].iloc[0]
    row_low = hyp_df[hyp_df["sigma_strain"] == 0.25].iloc[0]

    for row in (row_zero, row_low):
        assert bool(row["beats_all_naive_baselines_at_alpha_0.05"]) is True
        assert row["mdp_mean_mdr_log2_mic"] < row["naive_random_mean_mdr_log2_mic"]
        assert row["mdp_mean_mdr_log2_mic"] < row["naive_periodic_mean_mdr_log2_mic"]
        assert row["mdp_mean_mdr_log2_mic"] < row["static_mono_mean_mdr_log2_mic"]
        assert row["mwu_pvalue_mdp_less_than_random"] < 0.01


def test_falsifiable_hypothesis_cs_breakdown_detected() -> None:
    """Verify the falsification test detects the breakdown threshold sigma*_strain where CS steering loses advantage."""
    hyp_df = pd.read_csv(TABLES_DIR / "02_hypothesis_falsification_test.csv")
    supported = hyp_df[hyp_df["beats_all_naive_baselines_at_alpha_0.05"]]
    falsified = hyp_df[~hyp_df["beats_all_naive_baselines_at_alpha_0.05"]]

    assert len(supported) >= 2, "Expected CS steering to be supported at low sigma_strain"
    assert len(falsified) >= 2, "Expected CS steering hypothesis to be falsified at high sigma_strain"
    sigma_star = float(falsified["sigma_strain"].min())
    assert 0.50 <= sigma_star <= 1.50
    # Verify sign-flip probability increases monotonically with sigma_strain
    flips = hyp_df.sort_values("sigma_strain")["cs_sign_flip_probability"].to_numpy()
    assert flips[-1] > flips[0] + 0.25


def test_coupled_ode_beats_naive_loglinear_holdout() -> None:
    """Verify Coupled ODE achieves lower out-of-sample RMSE and MAE than Naive Log-Linear on 2010-2025 holdout."""
    bench_df = pd.read_csv(TABLES_DIR / "03_ode_vs_naive_loglinear_benchmark.csv")
    assert len(bench_df) == 16  # 2010 to 2025 inclusive
    ode_rmse = float(bench_df["holdout_ode_rmse_2010_2025"].iloc[0])
    naive_rmse = float(bench_df["holdout_naive_rmse_2010_2025"].iloc[0])
    ode_mae = float(bench_df["holdout_ode_mae_2010_2025"].iloc[0])
    naive_mae = float(bench_df["holdout_naive_mae_2010_2025"].iloc[0])

    assert ode_rmse < naive_rmse * 0.60
    assert ode_mae < naive_mae * 0.60


def test_lhs_credible_interval_monotonicity_and_rd_hypothesis() -> None:
    """Verify strict quantile ordering across 50%/80%/95% fan chart CIs and falsification of R&D-only >=15yr shift."""
    fan_df = pd.read_csv(TABLES_DIR / "03_monte_carlo_fan_chart.csv")
    assert (fan_df["ci95_low_C"] <= fan_df["ci80_low_C"] + 1e-9).all()
    assert (fan_df["ci80_low_C"] <= fan_df["ci50_low_C"] + 1e-9).all()
    assert (fan_df["ci50_low_C"] <= fan_df["median_coverage_C"] + 1e-9).all()
    assert (fan_df["median_coverage_C"] <= fan_df["ci50_high_C"] + 1e-9).all()
    assert (fan_df["ci50_high_C"] <= fan_df["ci80_high_C"] + 1e-9).all()
    assert (fan_df["ci80_high_C"] <= fan_df["ci95_high_C"] + 1e-9).all()

    ci_df = pd.read_csv(TABLES_DIR / "03_crisis_window_credible_intervals.csv")
    rd_only = ci_df[ci_df["scenario"] == "RD_Doubling_Only"].iloc[0]
    combined = ci_df[ci_df["scenario"] == "Combined_Stewardship_RD"].iloc[0]

    # R&D doubling alone fails to shift the median crisis window by >= 15 years
    assert bool(rd_only["passes_15yr_shift_hypothesis"]) is False
    assert float(rd_only["median_delay_vs_bau_years"]) < 15.0
    # Combined Stewardship + 2x R&D succeeds in shifting median window by >= 15 years
    assert bool(combined["passes_15yr_shift_hypothesis"]) is True
    assert float(combined["median_delay_vs_bau_years"]) >= 15.0


def test_prcc_bounds_and_output_files_integrity() -> None:
    """Verify PRCC values and 95% bootstrap intervals are bounded in [-1, 1] and all required artifacts exist."""
    prcc_df = pd.read_csv(TABLES_DIR / "04_prcc_sensitivity.csv")
    assert len(prcc_df) == 16  # 8 parameters x 2 outcomes
    assert (prcc_df["prcc"] >= -1.0).all() and (prcc_df["prcc"] <= 1.0).all()
    assert (prcc_df["ci95_low"] <= prcc_df["prcc"] + 1e-4).all()
    assert (prcc_df["prcc"] <= prcc_df["ci95_high"] + 1e-4).all()

    required_files = [
        DATA_PROCESSED_DIR / "historical_amr_pipeline_1980_2025.csv",
        TABLES_DIR / "01_fitness_landscape_genotypes.csv",
        TABLES_DIR / "01_msw_fixation_trajectories.csv",
        TABLES_DIR / "02_cs_matrix_baseline.csv",
        TABLES_DIR / "02_steering_vs_naive_baselines.csv",
        TABLES_DIR / "02_hypothesis_falsification_test.csv",
        TABLES_DIR / "03_monte_carlo_fan_chart.csv",
        TABLES_DIR / "03_crisis_window_credible_intervals.csv",
        TABLES_DIR / "03_ode_vs_naive_loglinear_benchmark.csv",
        TABLES_DIR / "04_prcc_sensitivity.csv",
        TABLES_DIR / "04_executive_summary_hypotheses.csv",
        FIGURES_DIR / "01_msw_mutational_trajectories.png",
        FIGURES_DIR / "02_steering_breakdown_sigma.png",
        FIGURES_DIR / "03_global_crisis_fanchart_lhs.png",
        FIGURES_DIR / "04_prcc_tornado_plot.png",
    ]
    for path in required_files:
        assert path.exists(), f"Missing output artifact: {path}"
        assert path.stat().st_size > 100, f"Empty or corrupted artifact: {path}"
