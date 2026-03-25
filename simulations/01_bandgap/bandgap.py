"""
Compute photonic crystal band structure using MPB.
Finds the TE bandgap for triangular lattice of air holes in silicon.

MPB is the standard tool for this — every published PhC paper uses it.
Results must match literature values for r/a=0.3 Si triangular lattice.
Reference: Joannopoulos et al., "Photonic Crystals: Molding the Flow of Light"
  Chapter 5 — TE bandgap for this geometry is approximately 0.20–0.28 c/a.
"""
import meep as mp
from meep import mpb
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *


def compute_bandstructure():
    num_bands = 10
    resolution = 64  # High resolution for eigenvalue convergence

    geometry = [
        mp.Cylinder(
            radius=HOLE_RADIUS,
            material=mp.air,
        )
    ]

    geometry_lattice = mp.Lattice(
        size=mp.Vector3(1, 1),
        basis1=mp.Vector3(np.sqrt(3) / 2, 0.5),
        basis2=mp.Vector3(np.sqrt(3) / 2, -0.5),
    )

    # High-symmetry path: Gamma -> M -> K -> Gamma
    k_points = [
        mp.Vector3(),                          # Gamma
        mp.Vector3(0, 0.5),                    # M
        mp.Vector3(1 / 3, 1 / 3),             # K
        mp.Vector3(),                          # Gamma
    ]
    k_points = mp.interpolate(24, k_points)

    ms = mpb.ModeSolver(
        geometry=geometry,
        geometry_lattice=geometry_lattice,
        k_points=k_points,
        resolution=resolution,
        num_bands=num_bands,
        default_material=mp.Medium(epsilon=SI_EPSILON),
    )

    # Run TE modes (electric field in-plane for 2D)
    ms.run_te()

    te_freqs = ms.all_freqs
    te_gaps = ms.gap_list

    # Run TM modes for completeness
    ms.run_tm()
    tm_freqs = ms.all_freqs

    return k_points, te_freqs, tm_freqs, te_gaps


def compute_infiltrated_bandstructure(fluid_eps=FLUID_EPSILON):
    """
    Also compute band structure with ALL holes infiltrated.
    This shows how infiltration shifts/closes the bandgap — important context.
    """
    num_bands = 10
    resolution = 64

    geometry = [
        mp.Cylinder(
            radius=HOLE_RADIUS,
            material=mp.Medium(epsilon=fluid_eps),
        )
    ]

    geometry_lattice = mp.Lattice(
        size=mp.Vector3(1, 1),
        basis1=mp.Vector3(np.sqrt(3) / 2, 0.5),
        basis2=mp.Vector3(np.sqrt(3) / 2, -0.5),
    )

    k_points = [
        mp.Vector3(),
        mp.Vector3(0, 0.5),
        mp.Vector3(1 / 3, 1 / 3),
        mp.Vector3(),
    ]
    k_points = mp.interpolate(24, k_points)

    ms = mpb.ModeSolver(
        geometry=geometry,
        geometry_lattice=geometry_lattice,
        k_points=k_points,
        resolution=resolution,
        num_bands=num_bands,
        default_material=mp.Medium(epsilon=SI_EPSILON),
    )

    ms.run_te()
    return ms.all_freqs, ms.gap_list


def plot_bandstructure(k_points, te_freqs, tm_freqs, te_gaps):
    fig, ax = plt.subplots(figsize=(8, 6))

    k_dist = np.arange(len(te_freqs))

    for band_idx in range(te_freqs.shape[1]):
        ax.plot(k_dist, te_freqs[:, band_idx], "b-", linewidth=1.0)
    for band_idx in range(tm_freqs.shape[1]):
        ax.plot(k_dist, tm_freqs[:, band_idx], "r--", linewidth=0.6, alpha=0.5)

    # Shade TE bandgaps
    for gap in te_gaps:
        gap_pct, gap_min, gap_max = gap
        if gap_pct > 0:
            ax.axhspan(gap_min, gap_max, alpha=0.15, color="blue",
                       label=f"TE gap: {gap_min:.4f}–{gap_max:.4f} "
                             f"({gap_pct:.1f}%)")

    # Mark high-symmetry points
    n_interp = 25  # 24 interpolated + 1 endpoint per segment
    labels = ["Γ", "M", "K", "Γ"]
    positions = [0, n_interp - 1, 2 * (n_interp - 1), 3 * (n_interp - 1)]
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    for p in positions:
        ax.axvline(p, color="gray", linestyle="--", alpha=0.5)

    ax.set_xlabel("Wavevector")
    ax.set_ylabel("Frequency (c/a)")
    ax.set_title(
        f"Photonic Band Structure — Triangular Lattice Si PhC\n"
        f"r/a={HOLE_RADIUS}, ε_Si={SI_EPSILON} | "
        f"Blue: TE, Red dashed: TM"
    )
    ax.set_ylim(0, 0.5)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig("../../results/figures/bandstructure.png", dpi=300)
    plt.savefig("../../results/figures/bandstructure.pdf")
    print("Band structure saved.")

    # Print gap info for validation
    print("\n--- TE BANDGAP VALIDATION ---")
    for gap in te_gaps:
        gap_pct, gap_min, gap_max = gap
        if gap_pct > 0:
            midgap = (gap_min + gap_max) / 2
            print(f"  Gap: {gap_min:.4f} – {gap_max:.4f} c/a "
                  f"(midgap={midgap:.4f}, Δ/midgap={gap_pct:.1f}%)")
            print(f"  Literature reference: ~0.20–0.28 c/a for r/a=0.3 Si")
            if 0.18 < gap_min < 0.24 and 0.25 < gap_max < 0.32:
                print(f"  ✓ MATCHES literature expectation")
            else:
                print(f"  ✗ WARNING: Does not match expected range!")
                print(f"    Check r/a and epsilon values.")


if __name__ == "__main__":
    print("Computing band structure with MPB...")
    k_pts, te_freqs, tm_freqs, te_gaps = compute_bandstructure()
    plot_bandstructure(k_pts, te_freqs, tm_freqs, te_gaps)

    print("\nComputing infiltrated band structure...")
    inf_freqs, inf_gaps = compute_infiltrated_bandstructure()
    print(f"Infiltrated crystal TE gaps: {inf_gaps}")
    print("(Expect gap to shrink or close — weaker index contrast)")

    # Save data
    np.savez(
        "../../results/data/bandstructure.npz",
        te_freqs=te_freqs, tm_freqs=tm_freqs,
        te_gaps=np.array([(g[0], g[1], g[2]) for g in te_gaps]),
        inf_te_freqs=inf_freqs,
        inf_te_gaps=np.array([(g[0], g[1], g[2]) for g in inf_gaps]),
    )
