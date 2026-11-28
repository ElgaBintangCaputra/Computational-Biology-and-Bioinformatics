"""
Comprehensive pytest unit and invariant test suite for Project 6 (AMR Quartet #3): OMNILYSE.
Verifies mathematical bounds, exact recovery of the 10^-27 naive limit when rho=0 & gamma_HGT=0,
strict monotonicity with (rho, gamma_HGT, N0), hypothesis falsification boundary detection,
PK/PD ODE non-negativity, and strict adherence to the mathematical-only safety boundary.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from common import (
    compute_naive_independent_escape,
    compute_naive_independent_multitarget_rate,
    compute_naive_single_target_escape,
    compute_realistic_escape_components,
    compute_realistic_escape_probability,
    load_config,
)


def _load_step_module(script_name: str):
    script_path = SRC_DIR / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_01_probability_bounds_across_extremes() -> None:
    """Verify escape probabilities strictly obey [0.0, 1.0] across extreme inputs."""
    mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]
    for n_cum in [0.0, 1.0, 1.0e6, 1.0e9, 1.0e14, 1.0e20]:
        p1 = compute_naive_single_target_escape(n_cum, 1.0e-9)
        p2 = compute_naive_independent_escape(n_cum, mu_loci)
        assert 0.0 <= p1 <= 1.0
        assert 0.0 <= p2 <= 1.0

        for rho in [0.0, 0.01, 0.25, 0.50, 1.0]:
            for gamma in [0.0, 1.0e-10, 1.0e-6, 1.0e-2]:
                p_real = compute_realistic_escape_probability(
                    n_cum=n_cum,
                    mu_loci=mu_loci,
                    rho=rho,
                    mu_pleio_base=2.0e-8,
                    gamma_hgt=gamma,
                    i_reservoir=1.0,
                    fitness_cost=0.15,
                )
                assert 0.0 <= p_real <= 1.0


def test_02_exact_recovery_of_naive_10e27_limit_at_zero_rho_and_hgt() -> None:
    """
    When rho = 0 and gamma_HGT = 0, the realistic correlated + HGT escape model
    must recover the exact 10^-27 per-division rate and probability of Naive Baseline 2.
    """
    mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]
    naive_rate = compute_naive_independent_multitarget_rate(mu_loci)
    assert np.isclose(naive_rate, 1.0e-27, rtol=1e-12)

    comps = compute_realistic_escape_components(
        mu_loci=mu_loci,
        rho=0.0,
        mu_pleio_base=2.0e-8,
        gamma_hgt=0.0,
        i_reservoir=1.0,
        fitness_cost=0.0,
    )
    assert comps["mu_pleiotropic"] == 0.0
    assert comps["gamma_hgt_effective"] == 0.0
    assert np.isclose(comps["total_effective_rate"], 1.0e-27, rtol=1e-12)

    n_cum = 3.5e9
    p_naive = compute_naive_independent_escape(n_cum, mu_loci)
    p_real_zero = compute_realistic_escape_probability(
        n_cum=n_cum,
        mu_loci=mu_loci,
        rho=0.0,
        mu_pleio_base=2.0e-8,
        gamma_hgt=0.0,
        i_reservoir=1.0,
        fitness_cost=0.0,
    )
    assert np.isclose(p_real_zero, p_naive, rtol=1e-12)
    assert np.isclose(p_real_zero, 3.5e-18, rtol=1e-9)


def test_03_strict_monotonic_increase_with_pleiotropic_rho() -> None:
    """Escape probability must increase monotonically with pleiotropic envelope correlation rho."""
    mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]
    rho_vals = [0.0, 0.01, 0.05, 0.10, 0.20, 0.35, 0.50]
    probs = [
        compute_realistic_escape_probability(
            n_cum=1.0e9,
            mu_loci=mu_loci,
            rho=r,
            mu_pleio_base=2.0e-8,
            gamma_hgt=0.0,
            i_reservoir=0.0,
            fitness_cost=0.20,
        )
        for r in rho_vals
    ]
    for i in range(len(probs) - 1):
        assert probs[i + 1] > probs[i], f"Non-monotonic wrt rho at index {i}: {probs}"


def test_04_strict_monotonic_increase_with_gamma_hgt() -> None:
    """Escape probability must increase monotonically with HGT rate gamma_HGT when reservoir is present."""
    mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]
    gamma_vals = [0.0, 1.0e-11, 1.0e-10, 1.0e-9, 1.0e-8, 1.0e-7]
    probs = [
        compute_realistic_escape_probability(
            n_cum=5.0e8,
            mu_loci=mu_loci,
            rho=0.02,
            mu_pleio_base=2.0e-8,
            gamma_hgt=g,
            i_reservoir=1.0,
            fitness_cost=0.10,
        )
        for g in gamma_vals
    ]
    for i in range(len(probs) - 1):
        assert probs[i + 1] > probs[i], f"Non-monotonic wrt gamma_HGT at index {i}: {probs}"


def test_05_strict_monotonic_increase_with_inoculum_n0() -> None:
    """Escape probability must increase monotonically with cumulative divisions N_cum."""
    mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]
    n0_vals = [1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10]
    probs = [
        compute_realistic_escape_probability(
            n_cum=3.5 * n0,
            mu_loci=mu_loci,
            rho=0.05,
            mu_pleio_base=2.0e-8,
            gamma_hgt=1.0e-10,
            i_reservoir=1.0,
            fitness_cost=0.25,
        )
        for n0 in n0_vals
    ]
    for i in range(len(probs) - 1):
        assert probs[i + 1] > probs[i], f"Non-monotonic wrt N0 at index {i}: {probs}"


def test_06_monotonic_decrease_with_metabolic_fitness_cost() -> None:
    """Higher metabolic fitness cost c_mut must suppress effective pleiotropic escape probability."""
    mu_loci = [1.0e-9, 1.0e-9, 1.0e-9]
    costs = [0.02, 0.10, 0.20, 0.34, 0.45]
    probs = [
        compute_realistic_escape_probability(
            n_cum=1.0e9,
            mu_loci=mu_loci,
            rho=0.10,
            mu_pleio_base=2.0e-8,
            gamma_hgt=0.0,
            i_reservoir=0.0,
            fitness_cost=c,
        )
        for c in costs
    ]
    for i in range(len(probs) - 1):
        assert probs[i + 1] < probs[i], f"Expected lower escape with higher cost: {probs}"


def test_07_falsification_boundary_detection() -> None:
    """
    Verify that Step 03 falsifiable hypothesis test accurately detects both:
    - H1_SUPPORTED regime at low pleiotropic correlation (rho=0.02, c=0.34, N0=10^8)
    - H1_FALSIFIED failure regime when pleiotropic correlation crosses rho* (rho=0.30, c=0.12, N0=10^10)
    """
    mod03 = _load_step_module("03_falsifiable_hypothesis_regime_test.py")

    res_supported = mod03.evaluate_hypothesis_point(
        n0_cfu=1.0e8,
        turnover_factor=3.5,
        rho_dual=0.02,
        gamma_hgt=0.0,
        fitness_cost_dual=0.34,
    )
    assert res_supported["h1_supported"] is True
    assert res_supported["fold_suppression_ratio"] >= 100.0
    assert res_supported["hypothesis_verdict"] == "H1_SUPPORTED"

    res_falsified = mod03.evaluate_hypothesis_point(
        n0_cfu=1.0e10,
        turnover_factor=3.5,
        rho_dual=0.30,
        gamma_hgt=1.0e-8,
        fitness_cost_dual=0.12,
    )
    assert res_falsified["h1_supported"] is False
    assert res_falsified["hypothesis_verdict"] == "H1_FALSIFIED"
    assert "FALSIFIED" in res_falsified["failure_mode"]


def test_08_pkpd_immune_ode_non_negativity_and_mutant_suppression() -> None:
    """
    Verify coupled PK/PD + immune saturation ODE solver preserves non-negativity
    and demonstrates mutant eradication under dual synergy vs outgrowth under monotherapy.
    """
    mod04 = _load_step_module("04_pkpd_immune_synergy_ode.py")
    cfg = load_config()
    p = cfg["pkpd_ode_params"]

    sim_mono = mod04.simulate_pkpd_immune_ode(
        t_max_h=96.0,
        dt_h=0.1,
        n0_wt=5.0e8,
        n0_mut=25.0,
        c_max=float(p["C_max_mg_L"]),
        half_life_h=float(p["half_life_hours"]),
        interval_h=float(p["dosing_interval_hours"]),
        ec50_wt=float(p["EC50_wt_mg_L"]),
        ec50_mut=float(p["EC50_mut_monotherapy_mg_L"]),
        kappa=float(p["hill_kappa"]),
        e_max=float(p["Emax_kill_per_hour"]),
        r_wt=float(p["growth_rate_wt_per_hour"]),
        fitness_cost_mut=float(p["fitness_cost_mut_mono"]),
        carrying_capacity=float(p["carrying_capacity_cfu"]),
        mu_eff=2.0e-8,
        immune_kill_max=float(p["immune_kill_max_per_hour"]),
        immune_n_sat=float(p["immune_N_sat_cfu"]),
    )

    sim_dual = mod04.simulate_pkpd_immune_ode(
        t_max_h=96.0,
        dt_h=0.1,
        n0_wt=5.0e8,
        n0_mut=25.0,
        c_max=float(p["C_max_mg_L"]),
        half_life_h=float(p["half_life_hours"]),
        interval_h=float(p["dosing_interval_hours"]),
        ec50_wt=float(p["EC50_wt_mg_L"]),
        ec50_mut=float(p["EC50_mut_dual_regimen_mg_L"]),
        kappa=float(p["hill_kappa"]),
        e_max=float(p["Emax_kill_per_hour"]),
        r_wt=float(p["growth_rate_wt_per_hour"]),
        fitness_cost_mut=float(p["fitness_cost_mut_dual"]),
        carrying_capacity=float(p["carrying_capacity_cfu"]),
        mu_eff=1.2e-10,
        immune_kill_max=float(p["immune_kill_max_per_hour"]),
        immune_n_sat=float(p["immune_N_sat_cfu"]),
    )

    assert np.all(sim_mono["susceptible_cfu"] >= 0.0)
    assert np.all(sim_mono["resistant_cfu"] >= 0.0)
    assert np.all(sim_dual["susceptible_cfu"] >= 0.0)
    assert np.all(sim_dual["resistant_cfu"] >= 0.0)

    # Monotherapy allows mutant outgrowth, while dual regimen suppresses mutant to 0
    assert sim_mono["resistant_cfu"][-1] > 1.0e6
    assert sim_dual["resistant_cfu"][-1] == 0.0


def test_09_strict_safety_boundary_no_molecular_synthesis_code() -> None:
    """
    Verify that no source script imports RDKit or performs de novo SMILES/sequence generation
    or chemical synthesis protocol design.
    """
    forbidden_tokens = [
        "from rdkit",
        "import rdkit",
        "Chem.MolFromSmiles",
        "Chem.MolToSmiles",
        "synthesis_recipe",
        "de_novo_peptide_generator",
    ]
    py_files = list(SRC_DIR.glob("*.py")) + [PROJECT_ROOT / "run_all.py"]
    for fpath in py_files:
        text = fpath.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in text, f"Forbidden token '{tok}' found in {fpath.name}"
