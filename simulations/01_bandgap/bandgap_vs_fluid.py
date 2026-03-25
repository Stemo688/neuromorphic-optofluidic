"""
MPB bandgap sweep as a function of fluid refractive index.
Decouples bandgap narrowing from defect weakening.
"""
import meep as mp
from meep import mpb
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *


def compute_te_bandgap(fluid_eps):
    """Compute TE bandgap for given hole dielectric constant."""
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

    # Extract primary TE bandgap (largest)
    gaps = ms.gap_list
    if gaps:
        primary = max(gaps, key=lambda g: g[0])
        return primary[0], primary[1], primary[2]  # pct, min, max
    return 0.0, 0.0, 0.0


if __name__ == "__main__":
    n_values = FLUID_INDEX_SWEEP
    results = []

    for n_fluid in n_values:
        eps = n_fluid ** 2
        print(f"n = {n_fluid:.2f} (eps = {eps:.2f})...", end=" ")
        gap_pct, gap_min, gap_max = compute_te_bandgap(eps)
        gap_width = gap_max - gap_min
        midgap = (gap_max + gap_min) / 2
        print(f"gap = {gap_min:.4f}-{gap_max:.4f} ({gap_pct:.1f}%)")
        results.append({
            "n": n_fluid,
            "eps": eps,
            "gap_pct": gap_pct,
            "gap_min": gap_min,
            "gap_max": gap_max,
            "gap_width": gap_width,
            "midgap": midgap,
        })

    # Save data
    np.savez(
        "../../results/data/bandgap_vs_fluid.npz",
        n_values=np.array([r["n"] for r in results]),
        gap_pct=np.array([r["gap_pct"] for r in results]),
        gap_min=np.array([r["gap_min"] for r in results]),
        gap_max=np.array([r["gap_max"] for r in results]),
        gap_width=np.array([r["gap_width"] for r in results]),
        midgap=np.array([r["midgap"] for r in results]),
    )

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ns = [r["n"] for r in results]
    widths = [r["gap_width"] for r in results]
    mins = [r["gap_min"] for r in results]
    maxs = [r["gap_max"] for r in results]

    ax1.fill_between(ns, mins, maxs, alpha=0.3, color="blue", label="TE bandgap")
    ax1.plot(ns, mins, "b-", linewidth=1.5)
    ax1.plot(ns, maxs, "b-", linewidth=1.5)
    ax1.set_xlabel("Fluid Refractive Index")
    ax1.set_ylabel("Frequency (c/a)")
    ax1.set_title("(a) Bandgap Edges vs Fluid Index")
    ax1.legend()
    ax1.axvline(np.sqrt(SI_EPSILON), color="gray", linestyle="--", alpha=0.5,
                label=f"n_Si = {np.sqrt(SI_EPSILON):.2f}")

    ax2.plot(ns, widths, "ro-", linewidth=2, markersize=6)
    ax2.set_xlabel("Fluid Refractive Index")
    ax2.set_ylabel("Bandgap Width (c/a)")
    ax2.set_title("(b) Bandgap Width vs Fluid Index")

    plt.suptitle("TE Bandgap Dependence on Hole Refractive Index (MPB)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../../results/figures/bandgap_vs_fluid.png", dpi=300)
    plt.savefig("../../results/figures/bandgap_vs_fluid.pdf")
    print("\nBandgap vs fluid index sweep complete.")
