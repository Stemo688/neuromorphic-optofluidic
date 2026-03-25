"""
η_seed sensitivity test: run Hebbian feedback with η_seed = 0.001, 0.01, 0.1
to verify pathway formation is robust to this parameter.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

# Import everything from the main module
from hebbian_feedback import (
    get_hole_positions, build_geometry, make_sources,
    extract_field_energy, compute_absorbed_power, compute_delta_T,
    update_fill_fractions, plot_fill_map,
    NX, NY, FEEDBACK_GAIN, DRAIN_RATE, DEFAULT_EPS_IMAG,
    RESOLUTION, CW_RUNTIME, CONVERGENCE_THRESH, THERMAL_DIFFUSION,
    FLUID_EPS_REAL
)
from config.params import *
import meep as mp

# Override ETA_SEED for each run
ETA_SEED_VALUES = [0.001, 0.01, 0.1]
N_ITERATIONS = 40


def run_with_seed(eta_seed_val, scenario="single_A"):
    """Run Hebbian loop with a specific η_seed value."""
    import hebbian_feedback as hf
    # Monkey-patch ETA_SEED
    original_seed = hf.ETA_SEED
    hf.ETA_SEED = eta_seed_val

    hole_positions = get_hole_positions(NX, NY)
    n_holes = len(hole_positions)
    fill_fractions = {key: 0.0 for key in hole_positions}

    history = {"eta": [], "max_change": [], "total_eta": []}

    print(f"\n{'='*60}")
    print(f"η_seed sensitivity: η_seed={eta_seed_val}, scenario={scenario}")
    print(f"{'='*60}")

    t_start = time.time()

    for iteration in range(N_ITERATIONS):
        geometry, sx, sy = build_geometry(
            hole_positions, fill_fractions, DEFAULT_EPS_IMAG, NX, NY)
        sources = make_sources(scenario, sx, sy)

        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, 0),
            geometry=geometry, sources=sources,
            resolution=RESOLUTION,
            boundary_layers=[mp.PML(PML_THICKNESS)],
        )
        sim.run(until=CW_RUNTIME)

        energies = extract_field_energy(sim, hole_positions)
        absorbed = compute_absorbed_power(energies, fill_fractions, DEFAULT_EPS_IMAG)
        delta_T = compute_delta_T(absorbed, hole_positions)
        fill_fractions, max_change = update_fill_fractions(
            fill_fractions, delta_T, FEEDBACK_GAIN, DRAIN_RATE)

        total_eta = sum(fill_fractions.values())
        n_active = sum(1 for e in fill_fractions.values() if e > 0.1)
        history["eta"].append(dict(fill_fractions))
        history["max_change"].append(max_change)
        history["total_eta"].append(total_eta)

        elapsed = time.time() - t_start
        print(f"  iter {iteration+1:2d}/{N_ITERATIONS}: "
              f"total_η={total_eta:6.2f}/{n_holes}, "
              f"active={n_active}, "
              f"max_Δη={max_change:.4f}, "
              f"t={elapsed:.0f}s")

        sim.reset_meep()

        if iteration > 3 and max_change < CONVERGENCE_THRESH:
            print(f"  Converged at iteration {iteration+1}")
            break

    history["final_eta"] = fill_fractions
    history["hole_positions"] = hole_positions

    # Restore
    hf.ETA_SEED = original_seed
    return history


if __name__ == "__main__":
    out_dir = "../../results/figures"
    data_dir = "../../results/data"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    results = {}
    for eta_seed_val in ETA_SEED_VALUES:
        history = run_with_seed(eta_seed_val)
        results[eta_seed_val] = history

    # Plot comparison
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    for col, eta_seed_val in enumerate(ETA_SEED_VALUES):
        history = results[eta_seed_val]
        ax = axes[col]

        n_iter = len(history["total_eta"])
        iters = range(1, n_iter + 1)
        ax.plot(iters, history["total_eta"], "b-o", markersize=3)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Total fill fraction (Ση)")

        n_filled = sum(1 for e in history["final_eta"].values() if e > 0.5)
        n_active = sum(1 for e in history["final_eta"].values() if e > 0.1)
        final_eta = sum(history["final_eta"].values())
        ax.set_title(f"η_seed = {eta_seed_val}\n"
                     f"{n_active} active, {n_filled} >50%, Ση={final_eta:.1f}")

    plt.suptitle("η_seed Sensitivity Test", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "hebbian_eta_seed_sensitivity.png"), dpi=200)
    plt.savefig(os.path.join(out_dir, "hebbian_eta_seed_sensitivity.pdf"))
    plt.close()

    # Save data
    save_data = {}
    for eta_seed_val in ETA_SEED_VALUES:
        h = results[eta_seed_val]
        key = f"seed_{eta_seed_val}"
        save_data[f"{key}_total_eta"] = np.array(h["total_eta"])
        save_data[f"{key}_max_change"] = np.array(h["max_change"])
        n_active = sum(1 for e in h["final_eta"].values() if e > 0.1)
        n_filled = sum(1 for e in h["final_eta"].values() if e > 0.5)
        save_data[f"{key}_n_active"] = n_active
        save_data[f"{key}_n_filled"] = n_filled
        save_data[f"{key}_final_total"] = sum(h["final_eta"].values())
    save_data["eta_seed_values"] = np.array(ETA_SEED_VALUES)
    np.savez(os.path.join(data_dir, "hebbian_eta_seed_sensitivity.npz"), **save_data)

    # Print summary
    print("\n\n=== η_seed SENSITIVITY SUMMARY ===")
    for eta_seed_val in ETA_SEED_VALUES:
        h = results[eta_seed_val]
        n_active = sum(1 for e in h["final_eta"].values() if e > 0.1)
        n_filled = sum(1 for e in h["final_eta"].values() if e > 0.5)
        total = sum(h["final_eta"].values())
        print(f"  η_seed={eta_seed_val:5.3f}: "
              f"active={n_active:2d}, >50%={n_filled:2d}, Ση={total:.2f}")

    print("\nη_seed sensitivity test complete.")
