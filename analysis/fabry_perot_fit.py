"""
Fabry-Pérot / coupled-cavity model for the non-monotonic line-length
dependence of infiltration transmission.

The oscillatory behavior (peak at 9 holes, decline at 11-17) is consistent
with resonant interference in a finite defect chain.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def fabry_perot_model(L, T_max, alpha, L_eff, phi_0):
    """
    Simplified Fabry-Pérot model for a finite defect channel.

    T(L) = T_max * exp(-alpha*L) * cos^2(pi*L/L_eff + phi_0)

    Parameters:
    - T_max: maximum coupling transmission
    - alpha: propagation loss per unit length
    - L_eff: effective resonance length (related to defect mode wavelength)
    - phi_0: phase offset
    """
    return T_max * np.exp(-alpha * L) * np.cos(np.pi * L / L_eff + phi_0)**2


def coupled_cavity_envelope(L, A, alpha, L0):
    """
    Simpler envelope model: transmission builds up to a maximum at
    optimal coupling length, then decays due to propagation loss.

    T(L) = A * L * exp(-alpha * (L - L0))  for L > 0
    """
    return A * L * np.exp(-alpha * np.abs(L - L0))


if __name__ == "__main__":
    # Load infiltration sweep data
    data = np.load("../results/data/infiltration_sweep.npz")
    freqs = data["freqs"]
    mask = (freqs > 0.22) & (freqs < 0.28)

    # Extract integrated transmission for each line length
    line_keys = ["line_x_1", "line_x_3", "line_x_5", "line_x_7", "line_x_9",
                 "line_x_11", "line_x_13", "line_x_15", "line_x_17"]
    n_holes = np.array([1, 3, 5, 7, 9, 11, 13, 15, 17])
    integrated = np.array([
        np.sum(data[key][mask]) if key in data else 0
        for key in line_keys
    ])

    print("Line length vs integrated transmission:")
    for n, t in zip(n_holes, integrated):
        print(f"  {n:2d} holes: {t:.6f}")

    # Try to fit the coupled-cavity envelope model
    try:
        popt, pcov = curve_fit(coupled_cavity_envelope, n_holes, integrated,
                               p0=[0.02, 0.1, 7.0], maxfev=5000)
        A_fit, alpha_fit, L0_fit = popt
        perr = np.sqrt(np.diag(pcov))
        print(f"\nCoupled-cavity fit:")
        print(f"  A = {A_fit:.4f} ± {perr[0]:.4f}")
        print(f"  alpha = {alpha_fit:.4f} ± {perr[1]:.4f} per hole")
        print(f"  L0 (optimal length) = {L0_fit:.1f} ± {perr[2]:.1f} holes")
        fit_success = True
    except Exception as e:
        print(f"\nCoupled-cavity fit failed: {e}")
        fit_success = False

    # Also try Fabry-Pérot
    try:
        popt_fp, pcov_fp = curve_fit(
            fabry_perot_model, n_holes, integrated,
            p0=[0.25, 0.05, 15.0, 0.0],
            maxfev=10000,
            bounds=([0, 0, 2, -np.pi], [1, 1, 50, np.pi])
        )
        T_max, alpha_fp, L_eff, phi_0 = popt_fp
        perr_fp = np.sqrt(np.diag(pcov_fp))
        print(f"\nFabry-Pérot fit:")
        print(f"  T_max = {T_max:.4f} ± {perr_fp[0]:.4f}")
        print(f"  alpha = {alpha_fp:.4f} ± {perr_fp[1]:.4f}")
        print(f"  L_eff = {L_eff:.1f} ± {perr_fp[2]:.1f} holes")
        print(f"  phi_0 = {phi_0:.3f} ± {perr_fp[3]:.3f}")
        fp_success = True
    except Exception as e:
        print(f"\nFabry-Pérot fit failed: {e}")
        fp_success = False

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_holes, integrated, "ko", markersize=8, label="FDTD data", zorder=5)

    L_fine = np.linspace(1, 17, 200)
    if fit_success:
        ax.plot(L_fine, coupled_cavity_envelope(L_fine, *popt),
                "b-", linewidth=2, alpha=0.7,
                label=f"Coupled-cavity fit (L$_0$ = {L0_fit:.1f})")
    if fp_success:
        ax.plot(L_fine, fabry_perot_model(L_fine, *popt_fp),
                "r--", linewidth=2, alpha=0.7,
                label=f"Fabry-Pérot fit (L$_{{eff}}$ = {L_eff:.1f})")

    ax.set_xlabel("Number of Infiltrated Holes")
    ax.set_ylabel("Integrated Bandgap Transmission")
    ax.set_title("Line-Length Dependence: Data and Analytical Models")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../results/figures/fabry_perot_fit.png", dpi=300)
    plt.savefig("../results/figures/fabry_perot_fit.pdf")
    print("\nFabry-Pérot analysis complete.")
