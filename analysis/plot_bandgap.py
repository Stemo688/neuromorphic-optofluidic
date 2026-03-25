"""Plot band structure from saved data."""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def plot_bandgap():
    data = np.load("../results/data/bandstructure.npz")
    te_freqs = data["te_freqs"]
    tm_freqs = data["tm_freqs"]
    te_gaps = data["te_gaps"]
    inf_te_freqs = data["inf_te_freqs"]
    inf_te_gaps = data["inf_te_gaps"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    k_dist = np.arange(len(te_freqs))

    # Left: standard band structure
    for band_idx in range(te_freqs.shape[1]):
        ax1.plot(k_dist, te_freqs[:, band_idx], "b-", linewidth=1.0)
    for band_idx in range(tm_freqs.shape[1]):
        ax1.plot(k_dist, tm_freqs[:, band_idx], "r--", linewidth=0.6, alpha=0.5)

    for gap in te_gaps:
        gap_pct, gap_min, gap_max = gap
        if gap_pct > 0:
            ax1.axhspan(gap_min, gap_max, alpha=0.15, color="blue",
                       label=f"TE gap: {gap_min:.4f}–{gap_max:.4f} ({gap_pct:.1f}%)")

    n_interp = 25
    labels = ["Γ", "M", "K", "Γ"]
    positions = [0, n_interp - 1, 2 * (n_interp - 1), 3 * (n_interp - 1)]
    ax1.set_xticks(positions)
    ax1.set_xticklabels(labels)
    for p in positions:
        ax1.axvline(p, color="gray", linestyle="--", alpha=0.5)

    ax1.set_xlabel("Wavevector")
    ax1.set_ylabel("Frequency (c/a)")
    ax1.set_title("Air Holes — Standard PhC")
    ax1.set_ylim(0, 0.5)
    ax1.legend(fontsize=9)

    # Right: infiltrated band structure
    k_dist2 = np.arange(len(inf_te_freqs))
    for band_idx in range(inf_te_freqs.shape[1]):
        ax2.plot(k_dist2, inf_te_freqs[:, band_idx], "b-", linewidth=1.0)

    for gap in inf_te_gaps:
        gap_pct, gap_min, gap_max = gap
        if gap_pct > 0:
            ax2.axhspan(gap_min, gap_max, alpha=0.15, color="orange",
                       label=f"TE gap: {gap_min:.4f}–{gap_max:.4f} ({gap_pct:.1f}%)")

    ax2.set_xticks(positions)
    ax2.set_xticklabels(labels)
    for p in positions:
        ax2.axvline(p, color="gray", linestyle="--", alpha=0.5)

    ax2.set_xlabel("Wavevector")
    ax2.set_ylabel("Frequency (c/a)")
    ax2.set_title("Fluid-Infiltrated Holes — Reduced Contrast")
    ax2.set_ylim(0, 0.5)
    ax2.legend(fontsize=9)

    plt.suptitle(f"Photonic Band Structure Comparison — r/a={HOLE_RADIUS}, ε_Si={SI_EPSILON}",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig("../results/figures/bandstructure_comparison.png", dpi=300)
    plt.savefig("../results/figures/bandstructure_comparison.pdf")
    print("Band structure comparison plot saved.")


if __name__ == "__main__":
    plot_bandgap()
