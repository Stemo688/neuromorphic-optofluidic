"""
Generate all publication-quality figures for the paper.
Requires all simulations to have been run first.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *

matplotlib.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

A_NM = 400  # Lattice constant in nm


def freq_to_wavelength_nm(f):
    """Convert normalized frequency (c/a) to wavelength in nm."""
    return A_NM / np.where(f > 0, f, 0.001)


def generate_figure_1():
    """Figure 1: Band Structure."""
    try:
        data = np.load("../results/data/bandstructure.npz")
    except FileNotFoundError:
        print("Skipping Figure 1: bandstructure.npz not found")
        return

    te_freqs = data["te_freqs"]
    tm_freqs = data["tm_freqs"]
    te_gaps = data["te_gaps"]
    inf_te_freqs = data["inf_te_freqs"]
    inf_te_gaps = data["inf_te_gaps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    k_dist = np.arange(len(te_freqs))
    for band_idx in range(te_freqs.shape[1]):
        ax1.plot(k_dist, te_freqs[:, band_idx], "b-", linewidth=1.2)
    for band_idx in range(tm_freqs.shape[1]):
        ax1.plot(k_dist, tm_freqs[:, band_idx], "r--", linewidth=0.7, alpha=0.5)
    for gap in te_gaps:
        gap_pct, gap_min, gap_max = gap
        if gap_pct > 0:
            ax1.axhspan(gap_min, gap_max, alpha=0.15, color="blue",
                       label=f"TE gap ({gap_pct:.1f}%)")

    n_interp = 25
    labels = ["\u0393", "M", "K", "\u0393"]
    positions = [0, n_interp - 1, 2 * (n_interp - 1), 3 * (n_interp - 1)]
    for ax in [ax1, ax2]:
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        for p in positions:
            ax.axvline(p, color="gray", linestyle="--", alpha=0.3)
        ax.set_ylim(0, 0.5)
        ax.set_xlabel("Wavevector")
        ax.set_ylabel("Frequency (c/a)")

    ax1.set_title("(a) Air Holes")
    ax1.legend()

    k_dist2 = np.arange(len(inf_te_freqs))
    for band_idx in range(inf_te_freqs.shape[1]):
        ax2.plot(k_dist2, inf_te_freqs[:, band_idx], "b-", linewidth=1.2)
    for gap in inf_te_gaps:
        gap_pct, gap_min, gap_max = gap
        if gap_pct > 0:
            ax2.axhspan(gap_min, gap_max, alpha=0.15, color="orange",
                       label=f"TE gap ({gap_pct:.1f}%)")

    ax2.set_title("(b) Fluid-Infiltrated Holes")
    ax2.legend()

    plt.suptitle("Figure 1: Photonic Band Structure", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../results/figures/paper_fig1_bandstructure.png", dpi=300)
    plt.savefig("../results/figures/paper_fig1_bandstructure.pdf")
    print("Figure 1 saved.")


def generate_figure_2():
    """Figure 2: Core Result - Waveguide Creation."""
    try:
        data = np.load("../results/data/infiltration_sweep.npz")
    except FileNotFoundError:
        print("Skipping Figure 2: infiltration_sweep.npz not found")
        return

    freqs = data["freqs"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    keys = ["empty", "line_x_5", "line_x_9", "line_x_13", "line_x_17"]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(keys)))
    labels_list = ["Intact", "5-hole", "9-hole", "13-hole", "17-hole"]
    for key, color, label in zip(keys, colors, labels_list):
        if key in data:
            ax.plot(freqs, data[key], color=color, linewidth=1.5, label=label)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("(a) Transmission vs Line Length")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()

    ax = axes[1]
    mask = (freqs > 0.22) & (freqs < 0.28)
    line_keys = ["line_x_1", "line_x_3", "line_x_5", "line_x_7", "line_x_9",
                 "line_x_11", "line_x_13", "line_x_15", "line_x_17"]
    n_holes = [1, 3, 5, 7, 9, 11, 13, 15, 17]
    integrated = []
    for key in line_keys:
        if key in data:
            integrated.append(np.sum(data[key][mask]))
        else:
            integrated.append(0)
    ax.plot(n_holes, integrated, "bo-", linewidth=2, markersize=8)
    ax.set_xlabel("Number of Infiltrated Holes")
    ax.set_ylabel("Integrated Bandgap Transmission")
    ax.set_title("(b) Transmission Scaling")

    plt.suptitle("Figure 2: Waveguide Creation via Fluid Infiltration",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../results/figures/paper_fig2_creation.png", dpi=300)
    plt.savefig("../results/figures/paper_fig2_creation.pdf")
    print("Figure 2 saved.")


def generate_figure_3():
    """Figure 3: Fluid Sensitivity."""
    try:
        data = np.load("../results/data/infiltration_sweep.npz")
    except FileNotFoundError:
        print("Skipping Figure 3: data not found")
        return

    freqs = data["freqs"]
    mask = (freqs > 0.22) & (freqs < 0.28)

    fig, ax = plt.subplots(figsize=(8, 5))

    n_values = []
    integrated_values = []
    for n_fluid in FLUID_INDEX_SWEEP:
        key = f"fluid_n{n_fluid:.2f}"
        if key in data:
            n_values.append(n_fluid)
            integrated_values.append(np.sum(data[key][mask]))

    if n_values:
        ax.plot(n_values, integrated_values, "ro-", linewidth=2, markersize=8)
        ax.set_xlabel("Fluid Refractive Index")
        ax.set_ylabel("Integrated Bandgap Transmission")
        ax.set_title("Figure 3: Transmission vs Fluid Refractive Index")
        ax.axvline(np.sqrt(SI_EPSILON), color="gray", linestyle="--", alpha=0.5,
                   label=f"n_Si = {np.sqrt(SI_EPSILON):.2f}")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No fluid sweep data found", transform=ax.transAxes,
                ha="center")

    plt.tight_layout()
    plt.savefig("../results/figures/paper_fig3_fluid.png", dpi=300)
    plt.savefig("../results/figures/paper_fig3_fluid.pdf")
    print("Figure 3 saved.")


def generate_all():
    """Generate all paper figures."""
    print("Generating publication figures...")
    generate_figure_1()
    generate_figure_2()
    generate_figure_3()
    print("\nAll available figures generated.")


if __name__ == "__main__":
    generate_all()
