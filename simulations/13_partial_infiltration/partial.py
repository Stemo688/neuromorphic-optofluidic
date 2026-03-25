"""
PARTIAL INFILTRATION ANALYSIS

Model incomplete hole filling:
1. Hole filled to fraction f of its volume (0.0 to 1.0)
   → modeled as effective medium: eps_eff = f * eps_fluid + (1-f) * eps_air
2. Sweep f from 0 to 1 to show how transmission varies with fill fraction

This addresses the reviewers' question: "what if the holes aren't fully filled?"
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


FILL_FRACTIONS = np.arange(0.0, 1.05, 0.1)  # 0%, 10%, ..., 100%


def run_partial_fill(fill_fraction):
    """Simulate with partially filled holes using effective medium."""
    # Effective epsilon: linear mixing (Bruggeman or Maxwell-Garnett would
    # be more accurate, but linear mixing is standard first approximation)
    eps_eff = fill_fraction * FLUID_EPSILON + (1 - fill_fraction) * AIR_EPSILON

    nx, ny = NX_PERIODS, NY_PERIODS
    holes = INFILTRATION_CONFIGS["line_x_11"]

    geometry, sx, sy = make_photonic_crystal_2d(
        nx=nx, ny=ny,
        infiltrated_holes=holes,
        fluid_eps=eps_eff,
    )

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [mp.Source(mp.GaussianSource(frequency=FCEN, fwidth=DF),
                         component=mp.Hz,
                         center=mp.Vector3(src_x, 0, 0),
                         size=mp.Vector3(0, 1, 0))]

    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim = mp.Simulation(cell_size=cell, geometry=geometry, sources=sources,
                        resolution=RESOLUTION_2D_FAST, boundary_layers=pml)

    flux_mon = sim.add_flux(FCEN, DF, NFREQ,
                            mp.FluxRegion(center=mp.Vector3(flux_x, 0, 0),
                                          size=mp.Vector3(0, 2, 0)))

    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0), FIELD_DECAY_THRESHOLD))

    freqs = np.array(mp.get_flux_freqs(flux_mon))
    flux = np.array(mp.get_fluxes(flux_mon))

    sim.reset_meep()
    return freqs, flux


if __name__ == "__main__":
    results = {}
    for ff in FILL_FRACTIONS:
        print(f"Fill fraction: {ff:.1f}...")
        freqs, flux = run_partial_fill(ff)
        results[ff] = {"freqs": freqs, "flux": flux}

    # Plot: transmission spectra for each fill fraction
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(FILL_FRACTIONS)))
    for ff, color in zip(FILL_FRACTIONS, colors):
        ax.plot(results[ff]["freqs"], results[ff]["flux"],
                color=color, linewidth=1.2, label=f"f={ff:.0%}")
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Flux (arb.)")
    ax.set_title("Effect of Partial Hole Filling on Guided Transmission")
    ax.set_xlim(FMIN, FMAX)
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig("../../results/figures/partial_fill_spectra.png", dpi=300)
    plt.savefig("../../results/figures/partial_fill_spectra.pdf")

    # Plot: integrated bandgap transmission vs fill fraction
    fig, ax = plt.subplots(figsize=(8, 5))
    mask = (freqs > 0.22) & (freqs < 0.28)
    integrated = [np.sum(results[ff]["flux"][mask]) for ff in FILL_FRACTIONS]
    ax.plot(FILL_FRACTIONS * 100, integrated, "bo-", linewidth=2, markersize=8)
    ax.set_xlabel("Fill Fraction (%)")
    ax.set_ylabel("Integrated Flux in Bandgap (arb.)")
    ax.set_title("Guided Power vs Infiltration Completeness")
    ax.axhline(integrated[0], color="gray", linestyle="--", alpha=0.5,
               label="Uninfiltrated baseline")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../../results/figures/partial_fill_curve.png", dpi=300)
    plt.savefig("../../results/figures/partial_fill_curve.pdf")

    print("\nPartial infiltration analysis complete.")
