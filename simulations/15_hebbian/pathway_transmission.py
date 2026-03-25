"""
Measure broadband transmission through self-organized Hebbian pathways
and compare to empty crystal and best externally-commanded configuration.

Uses the final fill-fraction map from the Hebbian simulation and runs
a GaussianSource broadband FDTD simulation (same methodology as Sec 4.2).
"""
import meep as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from hebbian_feedback import (
    get_hole_positions, NX, NY, DEFAULT_EPS_IMAG, FLUID_EPS_REAL
)

RESOLUTION = RESOLUTION_2D_FAST  # 20 px/a, same as Hebbian runs


def build_geometry_from_eta(hole_positions, fill_fractions, eps_imag):
    """Build MEEP geometry from a fill-fraction map."""
    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    geometry = [
        mp.Block(size=mp.Vector3(sx, sy, mp.inf),
                 center=mp.Vector3(0, 0),
                 material=mp.Medium(epsilon=SI_EPSILON))
    ]

    omega = 2 * np.pi * FCEN

    for (ix, iy), (x, y) in hole_positions.items():
        eta = fill_fractions.get((ix, iy), 0.0)
        eps_eff = (1.0 - eta) * AIR_EPSILON + eta * FLUID_EPS_REAL

        if eta > 0.001 and eps_imag > 0:
            sigma_D = eta * eps_imag * omega
            mat = mp.Medium(epsilon=eps_eff, D_conductivity=sigma_D)
        else:
            mat = mp.Medium(epsilon=eps_eff)

        geometry.append(
            mp.Cylinder(radius=HOLE_RADIUS, height=mp.inf,
                        center=mp.Vector3(x, y, 0), material=mat)
        )

    return geometry, sx, sy


def run_broadband(hole_positions, fill_fractions, eps_imag, label):
    """Run broadband FDTD and return (freqs, flux)."""
    geometry, sx, sy = build_geometry_from_eta(
        hole_positions, fill_fractions, eps_imag)

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [mp.Source(
        mp.GaussianSource(frequency=FCEN, fwidth=DF),
        component=mp.Hz,
        center=mp.Vector3(src_x, 0, 0),
        size=mp.Vector3(0, 1, 0)
    )]

    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim = mp.Simulation(
        cell_size=cell, geometry=geometry, sources=sources,
        resolution=RESOLUTION, boundary_layers=pml
    )

    flux_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(center=mp.Vector3(flux_x, 0, 0),
                      size=mp.Vector3(0, 2, 0))
    )

    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0), FIELD_DECAY_THRESHOLD))

    freqs = np.array(mp.get_flux_freqs(flux_mon))
    flux = np.array(mp.get_fluxes(flux_mon))

    mask = (freqs > 0.22) & (freqs < 0.28)
    integrated = np.sum(flux[mask])

    print(f"  {label}: integrated bandgap flux = {integrated:.6f}")

    sim.reset_meep()
    return freqs, flux, integrated


if __name__ == "__main__":
    out_dir = "../../results/figures"
    data_dir = "../../results/data"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    hole_positions = get_hole_positions(NX, NY)

    # Load Hebbian results
    hdata = np.load(os.path.join(data_dir, "hebbian_feedback.npz"),
                    allow_pickle=True)
    hole_keys = sorted(hole_positions.keys())

    # Reconstruct fill-fraction maps for each scenario
    scenarios = {}
    for scenario in ["single_A", "dual_AB", "competing"]:
        eta_arr = hdata[f"{scenario}_final_eta"]
        ff = {}
        for i, key in enumerate(hole_keys):
            ff[key] = float(eta_arr[i])
        scenarios[scenario] = ff

    # Also create comparison configs
    # 1. Empty crystal (all air holes)
    empty_ff = {key: 0.0 for key in hole_positions}

    # 2. Best externally-commanded: line of 11 holes along x through center
    line_ff = {key: 0.0 for key in hole_positions}
    for key in hole_positions:
        ix, iy = key
        if iy == 0 and -5 <= ix <= 5:  # 11 holes along y=0
            line_ff[key] = 1.0

    print("=" * 60)
    print("TRANSMISSION MEASUREMENT OF SELF-ORGANIZED PATHWAYS")
    print("=" * 60)

    all_results = {}

    # Run empty crystal (no absorption)
    print("\n--- Empty crystal ---")
    f, fl, integ = run_broadband(hole_positions, empty_ff, 0.0, "Empty crystal")
    all_results["empty"] = {"freqs": f, "flux": fl, "integrated": integ}

    # Run line-infiltrated (no absorption dye)
    print("\n--- Line-infiltrated (11 holes, no dye) ---")
    f, fl, integ = run_broadband(hole_positions, line_ff, 0.0,
                                  "Line-infiltrated (no dye)")
    all_results["line_no_dye"] = {"freqs": f, "flux": fl, "integrated": integ}

    # Run line-infiltrated (with absorption dye)
    print("\n--- Line-infiltrated (11 holes, with dye) ---")
    f, fl, integ = run_broadband(hole_positions, line_ff, DEFAULT_EPS_IMAG,
                                  "Line-infiltrated (dye)")
    all_results["line_dye"] = {"freqs": f, "flux": fl, "integrated": integ}

    # Run each Hebbian scenario (with absorption dye, as self-organized)
    for scenario in ["single_A", "dual_AB", "competing"]:
        print(f"\n--- Hebbian {scenario} (with dye) ---")
        f, fl, integ = run_broadband(
            hole_positions, scenarios[scenario], DEFAULT_EPS_IMAG,
            f"Hebbian {scenario}")
        all_results[f"hebbian_{scenario}"] = {
            "freqs": f, "flux": fl, "integrated": integ
        }

    # Also run single_A without dye (to isolate absorption loss)
    print("\n--- Hebbian single_A (no dye) ---")
    f, fl, integ = run_broadband(
        hole_positions, scenarios["single_A"], 0.0,
        "Hebbian single_A (no dye)")
    all_results["hebbian_single_A_no_dye"] = {
        "freqs": f, "flux": fl, "integrated": integ
    }

    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel a: spectra
    ax = axes[0]
    freqs = all_results["empty"]["freqs"]
    ax.plot(freqs, all_results["empty"]["flux"], "k-",
            linewidth=1.5, label="Empty crystal", alpha=0.7)
    ax.plot(freqs, all_results["line_no_dye"]["flux"], "b--",
            linewidth=1.5, label="Line-infiltrated (no dye)")
    ax.plot(freqs, all_results["hebbian_single_A_no_dye"]["flux"], "r-",
            linewidth=2, label="Hebbian single_A (no dye)")
    ax.plot(freqs, all_results["hebbian_single_A"]["flux"], "r--",
            linewidth=1.5, label="Hebbian single_A (with dye)", alpha=0.7)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Flux (arb.)")
    ax.set_xlim(FMIN, FMAX)
    ax.legend(fontsize=8)
    ax.set_title("(a) Transmission spectra")

    # Panel b: bar chart of integrated bandgap flux
    ax = axes[1]
    configs = ["empty", "line_no_dye", "line_dye",
               "hebbian_single_A_no_dye", "hebbian_single_A",
               "hebbian_dual_AB", "hebbian_competing"]
    labels = ["Empty\ncrystal", "Line\n(no dye)", "Line\n(dye)",
              "Hebbian\n(no dye)", "Hebbian\nsingle_A", "Hebbian\ndual_AB",
              "Hebbian\ncompeting"]
    colors = ["gray", "steelblue", "lightblue",
              "salmon", "red", "darkred", "orange"]
    integ_vals = [all_results[c]["integrated"] for c in configs]

    bars = ax.bar(range(len(configs)), integ_vals, color=colors,
                  edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Integrated bandgap flux")
    ax.set_title("(b) Bandgap transmission comparison")

    for i, v in enumerate(integ_vals):
        ax.text(i, v + max(integ_vals) * 0.02, f"{v:.4f}",
                ha="center", fontsize=7)

    plt.suptitle("Functional Assessment of Self-Organized Pathways",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "hebbian_transmission.png"), dpi=200)
    plt.savefig(os.path.join(out_dir, "hebbian_transmission.pdf"))
    plt.close()

    # Save data
    save_data = {}
    for key, res in all_results.items():
        save_data[f"{key}_freqs"] = res["freqs"]
        save_data[f"{key}_flux"] = res["flux"]
        save_data[f"{key}_integrated"] = res["integrated"]
    np.savez(os.path.join(data_dir, "hebbian_transmission.npz"), **save_data)

    # Print summary table
    print("\n\n" + "=" * 60)
    print("TRANSMISSION COMPARISON SUMMARY")
    print("=" * 60)
    empty_int = all_results["empty"]["integrated"]
    for key in configs:
        val = all_results[key]["integrated"]
        ratio = val / empty_int if empty_int > 0 else 0
        print(f"  {key:30s}: {val:.6f}  ({ratio:.2f}x empty)")

    print("\nPathway transmission measurement complete.")
