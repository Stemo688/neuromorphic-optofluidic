"""
Amplitude Competition Plasticity

Starting from the converged Hebbian single_A pathway (concentrated on the
left), two counter-propagating CW sources with varying amplitude ratio A:B
test whether the relative activity level steers pathway extension.

This models rate-coded heterosynaptic competition: the stronger input
captures the pathway. Constant total power (amp_A² + amp_B² = 1) ensures
that differences arise from the ratio, not the total drive.

Expected: COM_x shifts monotonically from left (A-dominated) to right
(B-dominated) as the power fraction moves from A to B.
"""
import meep as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import matplotlib.gridspec as gridspec
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from hebbian_feedback import (
    get_hole_positions, build_geometry, extract_field_energy,
    compute_absorbed_power, compute_delta_T, update_fill_fractions,
    NX, NY, DEFAULT_EPS_IMAG, DRAIN_RATE, CONVERGENCE_THRESH,
    CW_RUNTIME, RESOLUTION
)

# ── Parameters ───────────────────────────────────────────────────
# Power fractions for source A (left); source B gets the rest
# Amplitudes: amp_A = sqrt(f_A), amp_B = sqrt(1 - f_A)
POWER_FRACTIONS_A = [1.0, 0.75, 0.5, 0.25, 0.0]
RATIO_LABELS = ["A only", "3:1", "1:1", "1:3", "B only"]
AMP_GAIN = 0.4         # refinement gain
N_ITERATIONS = 20


def make_amplitude_sources(power_frac_A, sx, sy):
    """Two CW sources with controlled amplitude ratio, constant total power."""
    src_x_left = -sx / 2 + PML_THICKNESS + 0.5
    src_x_right = sx / 2 - PML_THICKNESS - 0.5

    amp_A = np.sqrt(power_frac_A)
    amp_B = np.sqrt(1.0 - power_frac_A)

    freq_src = mp.ContinuousSource(frequency=FCEN)

    sources = []
    if amp_A > 1e-10:
        sources.append(mp.Source(
            freq_src, component=mp.Hz,
            center=mp.Vector3(src_x_left, 0, 0),
            size=mp.Vector3(0, 1, 0),
            amplitude=amp_A))
    if amp_B > 1e-10:
        sources.append(mp.Source(
            freq_src, component=mp.Hz,
            center=mp.Vector3(src_x_right, 0, 0),
            size=mp.Vector3(0, 1, 0),
            amplitude=amp_B))

    return sources


def compute_pathway_com(fill_fractions, hole_positions):
    """Fill-fraction-weighted center-of-mass along x."""
    total_eta = 0.0
    weighted_x = 0.0
    for key, eta in fill_fractions.items():
        if eta > 0.1:
            x, y = hole_positions[key]
            weighted_x += x * eta
            total_eta += eta
    return weighted_x / total_eta if total_eta > 0 else 0.0


def run_amplitude_case(initial_ff, power_frac_A, hole_positions):
    """Run N iterations with a given amplitude ratio."""
    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    fill_fractions = dict(initial_ff)
    initial_com = compute_pathway_com(fill_fractions, hole_positions)

    amp_A = np.sqrt(power_frac_A)
    amp_B = np.sqrt(1.0 - power_frac_A)

    print(f"\n{'='*60}")
    print(f"Amplitude competition: f_A = {power_frac_A:.2f} "
          f"(amp_A={amp_A:.3f}, amp_B={amp_B:.3f})")
    print(f"Initial COM_x = {initial_com:.3f}")
    print(f"{'='*60}")

    history = {"eta": [], "max_change": [], "total_eta": [], "com_x": []}
    t_start = time.time()

    for iteration in range(N_ITERATIONS):
        geometry, _, _ = build_geometry(
            hole_positions, fill_fractions, DEFAULT_EPS_IMAG, NX, NY)
        sources = make_amplitude_sources(power_frac_A, sx, sy)

        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, 0),
            geometry=geometry, sources=sources,
            resolution=RESOLUTION,
            boundary_layers=[mp.PML(PML_THICKNESS)]
        )
        sim.run(until=CW_RUNTIME)

        energies = extract_field_energy(sim, hole_positions)
        absorbed = compute_absorbed_power(energies, fill_fractions, DEFAULT_EPS_IMAG)
        delta_T = compute_delta_T(absorbed, hole_positions)
        fill_fractions, max_change = update_fill_fractions(
            fill_fractions, delta_T, AMP_GAIN, DRAIN_RATE)

        total_eta = sum(fill_fractions.values())
        com_x = compute_pathway_com(fill_fractions, hole_positions)
        n_active = sum(1 for e in fill_fractions.values() if e > 0.1)

        history["eta"].append(dict(fill_fractions))
        history["max_change"].append(max_change)
        history["total_eta"].append(total_eta)
        history["com_x"].append(com_x)

        elapsed = time.time() - t_start
        print(f"  iter {iteration+1:2d}/{N_ITERATIONS}: "
              f"total_eta={total_eta:6.2f}, "
              f"active={n_active}, "
              f"COM_x={com_x:+.3f}, "
              f"max_deta={max_change:.4f}, "
              f"t={elapsed:.0f}s")

        sim.reset_meep()

        if iteration > 3 and max_change < CONVERGENCE_THRESH:
            print(f"  Converged at iteration {iteration+1}")
            break

    history["initial_com"] = initial_com
    history["final_eta"] = fill_fractions
    history["final_com"] = com_x
    history["delta_com"] = com_x - initial_com
    return history


def plot_results(all_results, initial_ff, hole_positions, out_dir):
    """Figure: Δη maps + amplitude competition curve + COM evolution."""
    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 4, hspace=0.35, wspace=0.3,
                           height_ratios=[1, 0.9])

    # Top row: initial + 3 Δη maps (A:B = 3:1, 1:1, 1:3)
    norm_abs = Normalize(vmin=0, vmax=1)
    cmap_abs = plt.cm.YlOrRd

    # (a) Initial
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#e8e8e8")
    for (ix, iy), (x, y) in hole_positions.items():
        eta = initial_ff.get((ix, iy), 0.0)
        circle = plt.Circle((x, y), HOLE_RADIUS, color=cmap_abs(norm_abs(eta)),
                             ec="black", linewidth=0.2)
        ax.add_patch(circle)
    ax.set_xlim(-sx/2 + PML_THICKNESS, sx/2 - PML_THICKNESS)
    ax.set_ylim(-sy/2 + PML_THICKNESS, sy/2 - PML_THICKNESS)
    ax.set_aspect("equal")
    ax.set_title("(a) Initial Hebbian\npathway", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    # (b)-(d) Δη maps for 3:1, 1:1, 1:3
    frac_show = [0.75, 0.5, 0.25]
    frac_labels = ["3:1", "1:1", "1:3"]
    panel_labels = ["(b)", "(c)", "(d)"]

    max_delta = 0.0
    for fA in frac_show:
        for key in hole_positions:
            deta = all_results[fA]["final_eta"].get(key, 0.0) - initial_ff.get(key, 0.0)
            max_delta = max(max_delta, abs(deta))
    max_delta = max(max_delta, 0.01)

    norm_diff = TwoSlopeNorm(vmin=-max_delta, vcenter=0, vmax=max_delta)
    cmap_diff = plt.cm.RdBu_r

    for col, (fA, fA_label, plabel) in enumerate(
            zip(frac_show, frac_labels, panel_labels)):
        ax = fig.add_subplot(gs[0, col + 1])
        ax.set_facecolor("#f0f0f0")
        for (ix, iy), (x, y) in hole_positions.items():
            deta = (all_results[fA]["final_eta"].get((ix, iy), 0.0)
                    - initial_ff.get((ix, iy), 0.0))
            circle = plt.Circle((x, y), HOLE_RADIUS,
                                color=cmap_diff(norm_diff(deta)),
                                ec="black", linewidth=0.2)
            ax.add_patch(circle)
        ax.set_xlim(-sx/2 + PML_THICKNESS, sx/2 - PML_THICKNESS)
        ax.set_ylim(-sy/2 + PML_THICKNESS, sy/2 - PML_THICKNESS)
        ax.set_aspect("equal")
        ax.set_title(f"{plabel} $\\Delta\\eta$, A:B = {fA_label}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    # Colorbars
    sm_abs = ScalarMappable(cmap=cmap_abs, norm=norm_abs)
    sm_abs.set_array([])
    fig.colorbar(sm_abs, ax=fig.axes[0], shrink=0.7, pad=0.02, label="$\\eta$")

    sm_diff = ScalarMappable(cmap=cmap_diff, norm=norm_diff)
    sm_diff.set_array([])
    fig.colorbar(sm_diff, ax=fig.axes[1:4], shrink=0.7, pad=0.02,
                 label="$\\Delta\\eta$")

    # Bottom left: ΔCOM vs power fraction
    ax = fig.add_subplot(gs[1, :2])
    delta_coms = [all_results[fA]["delta_com"] for fA in POWER_FRACTIONS_A]

    ax.plot(POWER_FRACTIONS_A, delta_coms, "bo-", markersize=8, linewidth=2)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Power fraction to source A (left)", fontsize=11)
    ax.set_ylabel("$\\Delta$COM$_x$ (a)", fontsize=11)
    ax.set_title("(e) Amplitude-dependent pathway steering", fontsize=11)
    ax.set_xticks(POWER_FRACTIONS_A)
    ax.set_xticklabels(RATIO_LABELS, fontsize=9)
    ax.invert_xaxis()  # A-only on right, B-only on left

    # Bottom right: COM evolution
    ax = fig.add_subplot(gs[1, 2:])
    cmap_amp = plt.cm.coolwarm
    colors_a = cmap_amp(np.linspace(0, 1, len(POWER_FRACTIONS_A)))

    for i, fA in enumerate(POWER_FRACTIONS_A):
        h = all_results[fA]
        iters = range(1, len(h["com_x"]) + 1)
        ax.plot(iters, h["com_x"], "o-", color=colors_a[i],
                markersize=3, linewidth=1.5,
                label=RATIO_LABELS[i])

    ax.axhline(all_results[1.0]["initial_com"], color="gray",
               linestyle=":", alpha=0.5, label="Initial COM")
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("Pathway COM$_x$ (a)", fontsize=11)
    ax.set_title("(f) Center-of-mass evolution", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="best")

    plt.suptitle("Amplitude Competition: Rate-Coded Pathway Steering",
                 fontsize=13, fontweight="bold")
    plt.savefig(os.path.join(out_dir, "amplitude_competition.png"), dpi=300)
    plt.savefig(os.path.join(out_dir, "amplitude_competition.pdf"))
    plt.close()


if __name__ == "__main__":
    out_dir = "../../results/figures"
    data_dir = "../../results/data"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    hole_positions = get_hole_positions(NX, NY)
    hole_keys = sorted(hole_positions.keys())

    # Load pre-formed Hebbian pathway
    hdata = np.load(os.path.join(data_dir, "hebbian_feedback.npz"),
                    allow_pickle=True)
    eta_arr = hdata["single_A_final_eta"]
    initial_ff = {}
    for i, key in enumerate(hole_keys):
        initial_ff[key] = float(eta_arr[i])

    n_active = sum(1 for e in initial_ff.values() if e > 0.1)
    print(f"Loaded Hebbian single_A: {n_active} active, "
          f"sum_eta = {sum(initial_ff.values()):.2f}")

    print(f"\n{'='*60}")
    print("AMPLITUDE COMPETITION PLASTICITY")
    print(f"{'='*60}")
    print(f"  Power fractions A: {POWER_FRACTIONS_A}")
    print(f"  Ratios: {RATIO_LABELS}")
    print(f"  Iterations: {N_ITERATIONS}")
    print(f"  Gain: {AMP_GAIN}")

    all_results = {}
    for fA in POWER_FRACTIONS_A:
        history = run_amplitude_case(initial_ff, fA, hole_positions)
        all_results[fA] = history

    # Plot
    plot_results(all_results, initial_ff, hole_positions, out_dir)

    # Save data
    save_data = {
        "power_fractions_A": np.array(POWER_FRACTIONS_A),
        "amp_gain": AMP_GAIN,
        "n_iterations": N_ITERATIONS,
        "initial_eta": np.array([initial_ff.get(k, 0.0) for k in hole_keys]),
    }

    for fA in POWER_FRACTIONS_A:
        h = all_results[fA]
        tag = f"fA_{fA:.2f}".replace(".", "p")
        save_data[f"{tag}_com_x"] = np.array(h["com_x"])
        save_data[f"{tag}_total_eta"] = np.array(h["total_eta"])
        save_data[f"{tag}_max_change"] = np.array(h["max_change"])
        save_data[f"{tag}_delta_com"] = h["delta_com"]
        save_data[f"{tag}_final_eta"] = np.array([
            h["final_eta"].get(k, 0.0) for k in hole_keys])

    save_data["amplitude_delta_coms"] = np.array([
        all_results[fA]["delta_com"] for fA in POWER_FRACTIONS_A])

    np.savez(os.path.join(data_dir, "amplitude_competition.npz"), **save_data)

    # Summary
    print(f"\n\n{'='*60}")
    print("AMPLITUDE COMPETITION SUMMARY")
    print(f"{'='*60}")
    init_com = all_results[1.0]["initial_com"]
    print(f"  Initial COM_x = {init_com:.3f}")
    for fA, label in zip(POWER_FRACTIONS_A, RATIO_LABELS):
        h = all_results[fA]
        n_act = sum(1 for e in h["final_eta"].values() if e > 0.1)
        print(f"  {label:>7s} (f_A={fA:.2f}): delta_COM = {h['delta_com']:+.4f}, "
              f"sum_eta = {sum(h['final_eta'].values()):.2f}, "
              f"active = {n_act}")
    print("\nAmplitude competition simulation complete.")
