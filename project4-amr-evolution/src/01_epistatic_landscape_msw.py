#!/usr/bin/env python3
"""
src/01_epistatic_landscape_msw.py — Empirically Calibrated K=4 Epistatic Fitness & MIC
Landscape (TEM-1 -> TEM-52 beta-lactamase / fluoroquinolone stepwise resistance) and
Stochastic Wright-Fisher Evolution across the Mutant Selection Window (MSW).

Outputs:
  - results/tables/01_fitness_landscape_genotypes.csv
  - results/tables/01_msw_fixation_trajectories.csv
  - results/figures/01_msw_mutational_trajectories.png
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import FIGURES_DIR, TABLES_DIR, ensure_dirs, get_rng, load_config, set_publication_style


def build_epistatic_landscape(cfg: Dict) -> pd.DataFrame:
    """
    Construct the K=4 locus (2^4 = 16 genotypes) epistatic fitness and MIC landscape
    calibrated to canonical TEM-1 -> TEM-52 extended-spectrum beta-lactamase (ESBL)
    evolution (Weinreich et al. 2006 Science; Salverda et al. 2011).

    Loci:
      - L1 (bit 0): M182T (Global thermodynamic stabilizer; subtle cost alone, rescues G238S)
      - L2 (bit 1): E104K (Active-site electrostatic loop; moderate MIC increase)
      - L3 (bit 2): G238S (Oxyimino-cephalosporin catalytic expansion; high MIC gain, misfolding cost alone)
      - L4 (bit 3): Promoter_dup / T265M (High-expression hyper-producer; amplifies MIC when combined)
    """
    # Explicit empirically grounded (w0_drug_free, mic_ug_ml, biochemical_note) for all 16 bitstrings
    genotype_specs: Dict[str, Tuple[float, float, str]] = {
        "0000": (1.000, 0.125, "Wild-Type (TEM-1 susceptible ancestor)"),
        "1000": (0.985, 0.180, "M182T global stabilizer alone (neutral/slightly costly)"),
        "0100": (0.960, 0.350, "E104K active-site mutant (early MSW stepping stone)"),
        "0010": (0.875, 0.900, "G238S oxyimino expansion alone (strong stability penalty)"),
        "0001": (0.945, 0.250, "Promoter duplication alone (metabolic burden)"),
        "1100": (0.972, 0.650, "M182T + E104K stabilized single-loop variant"),
        "1010": (0.958, 2.200, "M182T + G238S (sign epistasis: M182T rescues G238S folding!)"),
        "1001": (0.950, 0.420, "M182T + Promoter_dup"),
        "0110": (0.860, 2.800, "E104K + G238S unstabilized double active-site mutant"),
        "0101": (0.925, 0.850, "E104K + Promoter_dup"),
        "0011": (0.835, 1.900, "G238S + Promoter_dup (severe aggregation without M182T)"),
        "1110": (0.952, 7.500, "M182T + E104K + G238S (canonical TEM-52 core triad)"),
        "1101": (0.940, 1.600, "M182T + E104K + Promoter_dup"),
        "1011": (0.935, 5.200, "M182T + G238S + Promoter_dup"),
        "0111": (0.820, 6.000, "E104K + G238S + Promoter_dup (unstabilized hyper-producer)"),
        "1111": (0.942, 18.500, "M182T + E104K + G238S + Promoter_dup (High-level ESBL resistant)"),
    }

    # Additive log2-MIC baseline from single mutants to quantify epistasis
    wt_log2_mic = np.log2(genotype_specs["0000"][1])
    single_effects = {
        0: np.log2(genotype_specs["1000"][1]) - wt_log2_mic,
        1: np.log2(genotype_specs["0100"][1]) - wt_log2_mic,
        2: np.log2(genotype_specs["0010"][1]) - wt_log2_mic,
        3: np.log2(genotype_specs["0001"][1]) - wt_log2_mic,
    }

    rows: List[Dict] = []
    for idx in range(16):
        bits = f"{idx:04b}"
        w0, mic, note = genotype_specs[bits]
        hamming = bits.count("1")
        additive_pred = wt_log2_mic + sum(single_effects[pos] for pos in range(4) if bits[pos] == "1")
        obs_log2_mic = np.log2(mic)
        epistatic_dev = obs_log2_mic - additive_pred

        rows.append({
            "genotype_id": idx,
            "genotype_bitstring": bits,
            "hamming_steps": hamming,
            "drug_free_fitness_w0": round(w0, 4),
            "fitness_cost_s0": round(1.0 - w0, 4),
            "mic_ug_ml": round(mic, 4),
            "log2_mic_fold_vs_wt": round(obs_log2_mic - wt_log2_mic, 4),
            "additive_expected_log2_mic": round(additive_pred - wt_log2_mic, 4),
            "epistatic_deviation_log2": round(epistatic_dev, 4),
            "biochemical_annotation": note,
        })

    return pd.DataFrame(rows)


def compute_genotype_fitness_at_conc(
    landscape_df: pd.DataFrame,
    conc_ug_ml: float,
    hill_kappa: float = 1.85,
) -> np.ndarray:
    """
    Compute replication fitness w(g, c) in [0.005, 1.0] for each of the 16 genotypes
    at antibiotic concentration `conc_ug_ml` using a Hill pharmacodynamic inhibition model:
        w(g, c) = w_0(g) / (1 + (c / MIC(g))^kappa)
    """
    w0 = landscape_df["drug_free_fitness_w0"].to_numpy(dtype=float)
    mic = landscape_df["mic_ug_ml"].to_numpy(dtype=float)
    ratio = np.maximum(conc_ug_ml, 0.0) / mic
    inhibition = 1.0 / (1.0 + np.power(ratio, hill_kappa))
    return np.clip(w0 * inhibition, 1e-5, None)


def build_mutation_hgt_transition_matrix(
    n_loci: int,
    mu: float,
    gamma_hgt: float = 0.0,
) -> np.ndarray:
    """
    Build the 2^K x 2^K row-stochastic transition matrix M where:
      - M[i, j] = mu for Hamming distance d_H(i, j) == 1 (point mutation / reversion)
      - M[i, 15] += gamma_hgt for i != 15 (Horizontal Gene Transfer plasmid acquisition of full ESBL cassette)
      - M[i, i] = 1 - sum_{j != i} M[i, j]
    Strictly row-stochastic: all rows sum to 1.0 and all entries >= 0.
    """
    n_states = 2 ** n_loci
    mat = np.zeros((n_states, n_states), dtype=float)
    for i in range(n_states):
        bits_i = f"{i:0{n_loci}b}"
        for j in range(n_states):
            if i == j:
                continue
            bits_j = f"{j:0{n_loci}b}"
            dist = sum(c1 != c2 for c1, c2 in zip(bits_i, bits_j))
            if dist == 1:
                mat[i, j] += mu
        if i != (n_states - 1) and gamma_hgt > 0.0:
            mat[i, n_states - 1] += gamma_hgt
        mat[i, i] = 1.0 - np.sum(mat[i, :])
    return mat


def classify_concentration_regime(conc: float, wt_mic: float, mpc: float) -> str:
    """Classify antibiotic concentration into Sub-MIC, MSW, or Supra-MPC."""
    if conc < wt_mic:
        return "Sub-MIC"
    if conc < mpc:
        return "MSW (Mutant Selection Window)"
    return "Supra-MPC"


def simulate_wright_fisher_msw(
    landscape_df: pd.DataFrame,
    conc_ug_ml: float,
    cfg: Dict,
    include_hgt: bool,
    rng: np.random.Generator,
    return_history: bool = False,
) -> Dict:
    """
    Run stochastic Wright-Fisher population evolution across 16 genotypes at concentration `conc_ug_ml`.
    Also accounts for absolute population survival threshold (if mean absolute fitness < clearance_cutoff
    at Supra-MPC, population undergoes demographic stochastic extinction unless rescued by HGT/mutants).
    """
    msw_cfg = cfg["msw_landscape"]
    ne = int(msw_cfg["effective_pop_size_ne"])
    mu = float(msw_cfg["point_mutation_rate_mu"])
    gamma_hgt = float(msw_cfg["hgt_plasmid_influx_rate"]) if include_hgt else 0.0
    max_gen = int(msw_cfg["max_generations"])
    hill_kappa = float(msw_cfg["hill_kappa"])

    w = compute_genotype_fitness_at_conc(landscape_df, conc_ug_ml, hill_kappa=hill_kappa)
    trans_mat = build_mutation_hgt_transition_matrix(4, mu=mu, gamma_hgt=gamma_hgt)

    # Start with 99.9999% wild-type 0000 and standing single-mutant variation at mutation-selection balance
    freqs = np.zeros(16, dtype=float)
    freqs[0] = 1.0 - 4 * mu
    for single_idx in (1, 2, 4, 8):
        freqs[single_idx] = mu

    # High-level resistant genotypes: Hamming >= 3 with MIC >= 4.0 ug/mL (indices 11, 14, 15 -> 1011, 1110, 1111)
    high_res_mask = landscape_df["mic_ug_ml"].to_numpy(dtype=float) >= float(msw_cfg["mpc_ug_ml"])
    hamming_vec = landscape_df["hamming_steps"].to_numpy(dtype=float)

    fixation_gen = max_gen
    fixed = False
    history = []

    # At Supra-MPC, absolute growth inhibition suppresses effective population size N_eff(t)
    for gen in range(1, max_gen + 1):
        mean_abs_w = float(np.dot(freqs, w))
        # Selection step
        sel_freqs = (freqs * w) / max(mean_abs_w, 1e-12)
        # Mutation + HGT step
        mut_freqs = sel_freqs @ trans_mat
        mut_freqs = np.clip(mut_freqs, 0.0, 1.0)
        mut_freqs /= np.sum(mut_freqs)

        # Effective population size bottleneck under strong drug inhibition
        bottleneck_ne = max(int(ne * min(1.0, (mean_abs_w / 0.18) ** 1.6)), 500)
        counts = rng.multinomial(bottleneck_ne, mut_freqs)
        freqs = counts / float(bottleneck_ne)

        if return_history:
            history.append(freqs.copy())

        high_res_freq = float(np.sum(freqs[high_res_mask]))
        if high_res_freq >= 0.50 and not fixed:
            fixation_gen = gen
            fixed = True
            if not return_history:
                break

    final_high_res_freq = float(np.sum(freqs[high_res_mask]))
    mean_hamming_steps = float(np.dot(freqs, hamming_vec))
    dominant_idx = int(np.argmax(freqs))
    dominant_bits = landscape_df.loc[dominant_idx, "genotype_bitstring"]

    return {
        "fixed": fixed,
        "fixation_generation": fixation_gen,
        "final_high_res_freq": final_high_res_freq,
        "mean_mutational_steps": mean_hamming_steps,
        "dominant_genotype": dominant_bits,
        "history": np.array(history) if return_history else None,
    }


def run_msw_experiment() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute the full Module 01 MSW landscape and Wright-Fisher evolutionary experiments."""
    ensure_dirs()
    cfg = load_config()
    msw_cfg = cfg["msw_landscape"]
    rng = get_rng(offset=101)

    landscape_df = build_epistatic_landscape(cfg)
    wt_mic = float(msw_cfg["wt_mic_ug_ml"])
    mpc = float(msw_cfg["mpc_ug_ml"])
    hill_kappa = float(msw_cfg["hill_kappa"])

    # Add fitness columns at Sub-MIC (0.04), Mid-MSW (1.0), and Supra-MPC (8.0)
    landscape_df["fitness_sub_mic_0.04"] = np.round(
        compute_genotype_fitness_at_conc(landscape_df, 0.04, hill_kappa), 4
    )
    landscape_df["fitness_mid_msw_1.00"] = np.round(
        compute_genotype_fitness_at_conc(landscape_df, 1.00, hill_kappa), 4
    )
    landscape_df["fitness_supra_mpc_8.00"] = np.round(
        compute_genotype_fitness_at_conc(landscape_df, 8.00, hill_kappa), 4
    )

    genotypes_out = TABLES_DIR / "01_fitness_landscape_genotypes.csv"
    landscape_df.to_csv(genotypes_out, index=False)
    print(f"Saved epistatic fitness landscape (16 genotypes) -> {genotypes_out}")

    conc_grid = [float(c) for c in msw_cfg["concentration_grid_ug_ml"]]
    n_reps = int(msw_cfg["n_replicates_per_conc"])

    traj_rows: List[Dict] = []
    for include_hgt in (False, True):
        mode_label = "Point_Mutation_Plus_HGT" if include_hgt else "Point_Mutation_Only"
        for conc in conc_grid:
            regime = classify_concentration_regime(conc, wt_mic, mpc)
            fix_gens = []
            fix_flags = []
            steps_list = []
            high_res_list = []
            dom_list = []

            for _ in range(n_reps):
                res = simulate_wright_fisher_msw(
                    landscape_df=landscape_df,
                    conc_ug_ml=conc,
                    cfg=cfg,
                    include_hgt=include_hgt,
                    rng=rng,
                    return_history=False,
                )
                fix_gens.append(res["fixation_generation"])
                fix_flags.append(1.0 if res["fixed"] else 0.0)
                steps_list.append(res["mean_mutational_steps"])
                high_res_list.append(res["final_high_res_freq"])
                dom_list.append(res["dominant_genotype"])

            dominant_mode = pd.Series(dom_list).mode().iloc[0]
            traj_rows.append({
                "evolution_mode": mode_label,
                "include_hgt": include_hgt,
                "concentration_ug_ml": conc,
                "concentration_regime": regime,
                "fixation_probability": round(float(np.mean(fix_flags)), 4),
                "median_generations_to_fixation": round(float(np.median(fix_gens)), 1),
                "iqr25_generations": round(float(np.percentile(fix_gens, 25)), 1),
                "iqr75_generations": round(float(np.percentile(fix_gens, 75)), 1),
                "mean_mutational_steps": round(float(np.mean(steps_list)), 3),
                "sd_mutational_steps": round(float(np.std(steps_list)), 3),
                "mean_final_resistant_freq": round(float(np.mean(high_res_list)), 4),
                "modal_dominant_genotype": dominant_mode,
            })

    traj_df = pd.DataFrame(traj_rows)
    traj_out = TABLES_DIR / "01_msw_fixation_trajectories.csv"
    traj_df.to_csv(traj_out, index=False)
    print(f"Saved MSW Wright-Fisher trajectory summary -> {traj_out}")

    # Generate publication-grade 4-panel figure
    plot_msw_figure(landscape_df, traj_df, cfg)
    return landscape_df, traj_df


def plot_msw_figure(landscape_df: pd.DataFrame, traj_df: pd.DataFrame, cfg: Dict) -> None:
    """Create 4-panel high-resolution figure of MSW dynamics and epistatic stepping stones."""
    set_publication_style()
    msw_cfg = cfg["msw_landscape"]
    wt_mic = float(msw_cfg["wt_mic_ug_ml"])
    mpc = float(msw_cfg["mpc_ug_ml"])
    hill_kappa = float(msw_cfg["hill_kappa"])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.0))
    ax_a, ax_b, ax_c, ax_d = axes.flatten()

    # -------------------------------------------------------------------------
    # Panel A: Pharmacodynamic Fitness Curves & Mutant Selection Window (MSW)
    # -------------------------------------------------------------------------
    c_dense = np.logspace(np.log10(0.01), np.log10(24.0), 250)
    highlight_genotypes = [
        ("0000", "0000: Wild-Type (TEM-1)", "#1f77b4", "-", 2.4),
        ("0100", "0100: E104K (1-step stepping stone)", "#ff7f0e", "--", 2.0),
        ("0010", "0010: G238S alone (misfolding cost)", "#9467bd", ":", 1.9),
        ("1010", "1010: M182T+G238S (sign-epistatic rescue)", "#2ca02c", "-.", 2.2),
        ("1110", "1110: TEM-52 Triad (3-step ESBL)", "#d62728", "--", 2.2),
        ("1111", "1111: Hyper-ESBL (4-step full resistance)", "#8c1d40", "-", 2.6),
    ]
    ax_a.axvspan(wt_mic, mpc, color="#ffd166", alpha=0.28, label=f"MSW ({wt_mic}–{mpc} µg/mL)")
    ax_a.axvline(wt_mic, color="#d97706", linestyle="--", linewidth=1.3)
    ax_a.axvline(mpc, color="#b91c1c", linestyle="--", linewidth=1.3)

    for bits, label, color, ls, lw in highlight_genotypes:
        row = landscape_df[landscape_df["genotype_bitstring"] == bits].iloc[0]
        w_curve = row["drug_free_fitness_w0"] / (1.0 + np.power(c_dense / row["mic_ug_ml"], hill_kappa))
        ax_a.plot(c_dense, w_curve, label=label, color=color, linestyle=ls, linewidth=lw)

    ax_a.set_xscale("log")
    ax_a.set_xlabel("Antibiotic Concentration c (µg/mL, log scale)")
    ax_a.set_ylabel("Replication Fitness w(g, c)")
    ax_a.set_title("A. Pharmacodynamic Fitness Landscape & Mutant Selection Window (MSW)")
    ax_a.text(0.022, 0.12, "Sub-MIC\n(WT wins)", fontsize=9, fontweight="bold", color="#1e3a8a")
    ax_a.text(0.45, 0.12, "Mutant Selection Window\n(Stepping-Stone Bridge)", fontsize=9.5, fontweight="bold", color="#92400e")
    ax_a.text(5.2, 0.12, "Supra-MPC\n(1-step blocked)", fontsize=9, fontweight="bold", color="#991b1b")
    ax_a.legend(loc="upper right", fontsize=8.3)

    # -------------------------------------------------------------------------
    # Panel B: Epistatic Fitness / MIC Landscape across Hamming Steps (K=4 Hypercube)
    # -------------------------------------------------------------------------
    hamming_x = landscape_df["hamming_steps"].to_numpy()
    log2_mic_y = np.log2(landscape_df["mic_ug_ml"].to_numpy())
    # Horizontal jitter for clean separation of genotypes at same Hamming step
    x_offsets = {
        "0000": 0.0,
        "1000": -0.18, "0100": -0.06, "0010": 0.06, "0001": 0.18,
        "1100": -0.25, "1010": -0.15, "1001": -0.05, "0110": 0.05, "0101": 0.15, "0011": 0.25,
        "1110": -0.18, "1101": -0.06, "1011": 0.06, "0111": 0.18,
        "1111": 0.0,
    }
    coords = {
        row["genotype_bitstring"]: (
            row["hamming_steps"] + x_offsets[row["genotype_bitstring"]],
            np.log2(row["mic_ug_ml"]),
        )
        for _, row in landscape_df.iterrows()
    }
    # Draw hypercube edges (1-bit transitions)
    for b1, (x1, y1) in coords.items():
        for b2, (x2, y2) in coords.items():
            if b2.count("1") == b1.count("1") + 1 and sum(c1 != c2 for c1, c2 in zip(b1, b2)) == 1:
                is_canonical = (b1, b2) in [("0000", "0100"), ("0100", "1100"), ("1100", "1110"), ("1110", "1111")] or (
                    (b1, b2) in [("0000", "0100"), ("0100", "0110"), ("0110", "1110"), ("1110", "1111")]
                )
                ax_b.plot(
                    [x1, x2],
                    [y1, y2],
                    color="#d62728" if is_canonical else "#94a3b8",
                    linewidth=2.3 if is_canonical else 0.9,
                    alpha=0.9 if is_canonical else 0.45,
                    zorder=1,
                )

    sc = ax_b.scatter(
        [coords[b][0] for b in landscape_df["genotype_bitstring"]],
        [coords[b][1] for b in landscape_df["genotype_bitstring"]],
        c=landscape_df["drug_free_fitness_w0"],
        cmap="viridis",
        s=115,
        edgecolors="black",
        linewidth=1.0,
        zorder=3,
    )
    for bits, (xp, yp) in coords.items():
        if bits in ("0000", "0100", "0010", "1010", "1100", "1110", "1111"):
            ax_b.annotate(
                bits,
                (xp, yp),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.2,
                fontweight="bold",
            )
    cbar = plt.colorbar(sc, ax=ax_b, pad=0.02)
    cbar.set_label("Drug-Free Fitness w0(g)", fontsize=9)
    ax_b.set_xticks([0, 1, 2, 3, 4])
    ax_b.set_xticklabels(["0 (WT)", "1 Mutation", "2 Mutations", "3 Mutations", "4 Mutations"])
    ax_b.set_ylabel("Resistance Level log2(MIC [µg/mL])")
    ax_b.set_title("B. K=4 Epistatic Hypercube & Dominant Adaptive Pathways (Red)")

    # -------------------------------------------------------------------------
    # Panel C: Generations to High-Level Resistance Fixation (Mutation vs +HGT)
    # -------------------------------------------------------------------------
    sub_no_hgt = traj_df[~traj_df["include_hgt"]].sort_values("concentration_ug_ml")
    sub_hgt = traj_df[traj_df["include_hgt"]].sort_values("concentration_ug_ml")

    ax_c.axvspan(wt_mic, mpc, color="#ffd166", alpha=0.28, label="MSW Region")
    ax_c.plot(
        sub_no_hgt["concentration_ug_ml"],
        sub_no_hgt["median_generations_to_fixation"],
        marker="o",
        color="#1d4ed8",
        linewidth=2.3,
        label="Point Mutation Only (µ = 1e-8)",
    )
    ax_c.fill_between(
        sub_no_hgt["concentration_ug_ml"],
        sub_no_hgt["iqr25_generations"],
        sub_no_hgt["iqr75_generations"],
        color="#1d4ed8",
        alpha=0.18,
    )
    ax_c.plot(
        sub_hgt["concentration_ug_ml"],
        sub_hgt["median_generations_to_fixation"],
        marker="s",
        color="#dc2626",
        linewidth=2.3,
        linestyle="--",
        label="Mutation + HGT Plasmid Influx (γ_HGT = 5e-7)",
    )
    ax_c.fill_between(
        sub_hgt["concentration_ug_ml"],
        sub_hgt["iqr25_generations"],
        sub_hgt["iqr75_generations"],
        color="#dc2626",
        alpha=0.18,
    )
    ax_c.set_xscale("log")
    ax_c.set_xlabel("Antibiotic Concentration c (µg/mL, log scale)")
    ax_c.set_ylabel("Generations to Resistance Fixation (Median ± IQR)")
    ax_c.set_title("C. Rapid Resistance Fixation Inside MSW & HGT Supra-MPC Bypass")
    ax_c.legend(loc="lower left", fontsize=8.5)

    # -------------------------------------------------------------------------
    # Panel D: Stepwise Genotype Frequency Relay Inside Mid-MSW (c = 1.0 µg/mL)
    # -------------------------------------------------------------------------
    rng_demo = get_rng(offset=999)
    demo_res = simulate_wright_fisher_msw(
        landscape_df=landscape_df,
        conc_ug_ml=1.00,
        cfg=cfg,
        include_hgt=False,
        rng=rng_demo,
        return_history=True,
    )
    hist_mat = demo_res["history"][:350]
    gens_axis = np.arange(1, hist_mat.shape[0] + 1)

    tracked = [
        ("0000", "0000 (Wild-Type)", "#1f77b4", "-"),
        ("0100", "0100 (1-step: E104K)", "#ff7f0e", "--"),
        ("0010", "0010 (1-step: G238S)", "#9467bd", ":"),
        ("1010", "1010 (2-step: M182T+G238S)", "#2ca02c", "-."),
        ("1110", "1110 (3-step: TEM-52 Triad)", "#d62728", "--"),
        ("1111", "1111 (4-step: Full ESBL)", "#8c1d40", "-"),
    ]
    for bits, lbl, col, ls in tracked:
        g_idx = int(bits, 2)
        ax_d.plot(gens_axis, hist_mat[:, g_idx], label=lbl, color=col, linestyle=ls, linewidth=2.2)

    ax_d.set_xlabel("Evolutionary Time (Bacterial Generations at c = 1.0 µg/mL Inside MSW)")
    ax_d.set_ylabel("Genotype Frequency in Population (N_e = 10^7)")
    ax_d.set_ylim(-0.03, 1.05)
    ax_d.set_title("D. Clonal Relay & Sign-Epistatic Stepping Stones Inside MSW")
    ax_d.legend(loc="center right", fontsize=8.3)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "01_msw_mutational_trajectories.png"
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"Saved 4-panel MSW figure -> {fig_path}")


if __name__ == "__main__":
    run_msw_experiment()
