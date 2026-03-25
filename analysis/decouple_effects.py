"""
Decouple bandgap narrowing from defect weakening.
Plot bandgap width and transmission on the same x-axis (fluid index).
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


if __name__ == "__main__":
    # Load bandgap vs fluid data (from MPB)
    bg = np.load("../results/data/bandgap_vs_fluid.npz")
    n_bg = bg["n_values"]
    gap_width = bg["gap_width"]
    gap_min = bg["gap_min"]
    gap_max = bg["gap_max"]

    # Load transmission vs fluid data (from FDTD)
    tx = np.load("../results/data/infiltration_sweep.npz")
    freqs = tx["freqs"]
    mask = (freqs > 0.22) & (freqs < 0.28)

    n_tx = []
    integrated_tx = []
    for n_fluid in FLUID_INDEX_SWEEP:
        key = f"fluid_n{n_fluid:.2f}"
        if key in tx:
            n_tx.append(n_fluid)
            integrated_tx.append(np.sum(tx[key][mask]))
    n_tx = np.array(n_tx)
    integrated_tx = np.array(integrated_tx)

    # Normalize both to [0, 1] for comparison
    gap_norm = gap_width / gap_width[0]  # relative to air (n=1.0)
    tx_norm = integrated_tx / integrated_tx[0] if integrated_tx[0] > 0 else integrated_tx

    # Compute derivatives (central differences)
    dn = np.diff(n_bg)
    d_gap = np.diff(gap_width) / dn  # d(gap_width)/d(n)
    n_mid_bg = (n_bg[:-1] + n_bg[1:]) / 2

    dn_tx = np.diff(n_tx)
    d_tx = np.diff(integrated_tx) / dn_tx
    n_mid_tx = (n_tx[:-1] + n_tx[1:]) / 2

    print("=== DECOUPLING ANALYSIS ===")
    print(f"\nBandgap width at n=1.0: {gap_width[0]:.4f}")
    print(f"Bandgap width at n=1.52: {gap_width[np.argmin(np.abs(n_bg - 1.52))]:.4f}")
    print(f"Bandgap width at n=3.0: {gap_width[-1]:.4f}")
    print(f"\nBandgap narrows by {(1 - gap_width[-1]/gap_width[0])*100:.1f}% "
          f"from n=1.0 to n=3.0")
    print(f"Transmission drops by {(1 - integrated_tx[-1]/integrated_tx[0])*100:.1f}% "
          f"over same range")

    # The key insight: does the transmission track the bandgap width?
    # If defect weakening dominates, transmission should drop FASTER than bandgap narrows
    print(f"\nRate comparison (normalized):")
    print(f"  Bandgap retention at n=1.52: {gap_norm[np.argmin(np.abs(n_bg - 1.52))]:.3f}")
    # Find closest n_tx to 1.52
    idx_152 = np.argmin(np.abs(n_tx - 1.52))
    print(f"  Transmission retention at n=1.52: {tx_norm[idx_152]:.3f}")
    print(f"  → Transmission drops {'faster' if tx_norm[idx_152] < gap_norm[np.argmin(np.abs(n_bg - 1.52))] else 'slower'} "
          f"than bandgap narrows → {'defect weakening' if tx_norm[idx_152] < gap_norm[np.argmin(np.abs(n_bg - 1.52))] else 'bandgap narrowing'} dominates")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel a: Bandgap edges and transmission
    ax = axes[0]
    ax.fill_between(n_bg, gap_min, gap_max, alpha=0.2, color="blue", label="TE bandgap")
    ax.plot(n_bg, gap_min, "b-", linewidth=1)
    ax.plot(n_bg, gap_max, "b-", linewidth=1)
    ax2 = ax.twinx()
    ax2.plot(n_tx, integrated_tx, "ro-", markersize=5, linewidth=1.5, label="Transmission")
    ax.set_xlabel("Fluid Refractive Index")
    ax.set_ylabel("Frequency (c/a)", color="blue")
    ax2.set_ylabel("Integrated Transmission", color="red")
    ax.set_title("(a) Bandgap and Transmission vs Fluid Index")
    ax.tick_params(axis="y", labelcolor="blue")
    ax2.tick_params(axis="y", labelcolor="red")

    # Panel b: Normalized comparison
    ax = axes[1]
    ax.plot(n_bg, gap_norm, "b^-", linewidth=2, markersize=6,
            label="Bandgap width (normalized)")
    ax.plot(n_tx, tx_norm, "ro-", linewidth=2, markersize=6,
            label="Transmission (normalized)")
    ax.set_xlabel("Fluid Refractive Index")
    ax.set_ylabel("Fraction of n=1.0 value")
    ax.set_title("(b) Normalized: Bandgap vs Transmission")
    ax.legend(fontsize=9)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.3)
    ax.set_ylim(-0.1, 1.3)

    # Panel c: Derivatives
    ax = axes[2]
    ax.plot(n_mid_bg, d_gap, "b^-", linewidth=2, markersize=5,
            label="d(bandgap)/d(n)")
    ax2 = ax.twinx()
    ax2.plot(n_mid_tx, d_tx, "ro-", linewidth=2, markersize=5,
             label="d(transmission)/d(n)")
    ax.set_xlabel("Fluid Refractive Index")
    ax.set_ylabel("d(bandgap width)/d(n)", color="blue")
    ax2.set_ylabel("d(transmission)/d(n)", color="red")
    ax.set_title("(c) Rate of Change")
    ax.tick_params(axis="y", labelcolor="blue")
    ax2.tick_params(axis="y", labelcolor="red")

    plt.suptitle("Decoupling Bandgap Narrowing from Defect Weakening",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../results/figures/decouple_effects.png", dpi=300)
    plt.savefig("../results/figures/decouple_effects.pdf")
    print("\nDecoupling analysis complete.")
