"""
KEY SIMULATION: Create optical waveguides by selectively infiltrating
photonic crystal holes with fluid.

Compare transmission through:
1. Intact crystal (no waveguide) — should show bandgap blocking
2. Line of infiltrated holes — should show guided transmission
3. W1 waveguide (holes removed) — reference

This demonstrates the core concept: fluid infiltration creates
functional optical pathways analogous to synaptogenesis.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


def run_infiltration_sweep():
    """
    Run transmission simulations for multiple infiltration configurations.
    """
    configs_to_test = [
        ("empty", "Intact crystal (no infiltration)"),
        ("line_x_1", "1-hole infiltrated"),
        ("line_x_3", "3-hole line infiltrated"),
        ("line_x_5", "5-hole line infiltrated"),
        ("line_x_7", "7-hole line infiltrated"),
        ("line_x_9", "9-hole line infiltrated"),
        ("line_x_11", "11-hole line infiltrated"),
        ("line_x_13", "13-hole line infiltrated"),
        ("line_x_15", "15-hole line infiltrated"),
        ("line_x_17", "17-hole line infiltrated (full span)"),
    ]

    # Fine fluid refractive index sweep (from params.py)
    fluid_epsilons = {f"n{n:.2f}": n**2 for n in FLUID_INDEX_SWEEP}

    results = {}

    # First: reference (no crystal, just silicon slab)
    print("Running reference (bulk Si) simulation...")
    ref_freqs, ref_flux = _run_single(
        infiltrated_holes=[], has_crystal=False
    )

    for config_name, description in configs_to_test:
        print(f"\nRunning: {description} ({config_name})...")
        holes = INFILTRATION_CONFIGS[config_name]
        freqs, flux = _run_single(
            infiltrated_holes=holes,
            has_crystal=True,
            fluid_eps=FLUID_EPSILON,
        )
        transmission = flux / np.where(ref_flux > 0, ref_flux, 1e-20)
        results[config_name] = {
            "freqs": freqs,
            "flux": flux,
            "transmission": transmission,
            "description": description,
        }

    # Fluid sensitivity sweep (using line_x_11 configuration)
    for fluid_name, eps in fluid_epsilons.items():
        print(f"\nRunning fluid sweep: {fluid_name} (eps={eps:.2f})...")
        holes = INFILTRATION_CONFIGS["line_x_11"]
        freqs, flux = _run_single(
            infiltrated_holes=holes,
            has_crystal=True,
            fluid_eps=eps,
        )
        transmission = flux / np.where(ref_flux > 0, ref_flux, 1e-20)
        results[f"fluid_{fluid_name}"] = {
            "freqs": freqs,
            "flux": flux,
            "transmission": transmission,
            "description": f"11-hole line, fluid={fluid_name} (n={np.sqrt(eps):.2f})",
        }

    return results, ref_freqs, ref_flux


def _run_single(infiltrated_holes, has_crystal=True,
                fluid_eps=FLUID_EPSILON, resolution=RESOLUTION_2D):
    """Run a single transmission simulation."""
    nx, ny = NX_PERIODS, NY_PERIODS
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    if has_crystal:
        geometry, _, _ = make_photonic_crystal_2d(
            nx=nx, ny=ny,
            infiltrated_holes=infiltrated_holes,
            fluid_eps=fluid_eps,
        )
    else:
        geometry = [
            mp.Block(
                size=mp.Vector3(sx, sy, mp.inf),
                center=mp.Vector3(0, 0),
                material=mp.Medium(epsilon=SI_EPSILON),
            )
        ]

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=DF),
            component=mp.Hz,
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 1, 0),
        )
    ]

    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        boundary_layers=pml,
    )

    flux_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(center=mp.Vector3(flux_x, 0, 0), size=mp.Vector3(0, 2, 0)),
    )

    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0), FIELD_DECAY_THRESHOLD
        ),
    )

    freqs = np.array(mp.get_flux_freqs(flux_mon))
    flux = np.array(mp.get_fluxes(flux_mon))

    sim.reset_meep()
    return freqs, flux


def _snapshot_fields(config_name, infiltrated_holes, fluid_eps=FLUID_EPSILON):
    """
    Run a CW (continuous wave) simulation and capture field snapshot
    for visualization.
    """
    nx, ny = NX_PERIODS, NY_PERIODS
    geometry, sx, sy = make_photonic_crystal_2d(
        nx=nx, ny=ny,
        infiltrated_holes=infiltrated_holes,
        fluid_eps=fluid_eps,
    )

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    # Use CW source at a frequency within the bandgap
    sources = [
        mp.Source(
            mp.ContinuousSource(frequency=FCEN),
            component=mp.Hz,
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 1, 0),
        )
    ]

    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=RESOLUTION_2D,
        boundary_layers=pml,
    )

    # Run long enough for steady state
    sim.run(until=400)

    # Get field data
    hz_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Hz)
    eps_data = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Dielectric)

    sim.reset_meep()
    return hz_data, eps_data


if __name__ == "__main__":
    # Run main transmission sweep
    results, ref_freqs, ref_flux = run_infiltration_sweep()

    # --- Plot 1: Transmission comparison ---
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, 4))

    for i, key in enumerate(["empty", "line_x_5", "line_x_11", "line_x_17"]):
        r = results[key]
        ax.plot(r["freqs"], r["transmission"], label=r["description"],
                color=colors[i], linewidth=1.5)

    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("Waveguide Creation via Fluid Infiltration")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()
    ax.axhspan(0.20, 0.28, alpha=0.08, color="yellow", label="Bandgap")
    plt.tight_layout()
    plt.savefig("../../results/figures/infiltration_transmission.png", dpi=300)
    plt.savefig("../../results/figures/infiltration_transmission.pdf")

    # --- Plot 2: Fluid sensitivity ---
    fig, ax = plt.subplots(figsize=(10, 6))
    for key in sorted(results.keys()):
        if key.startswith("fluid_"):
            r = results[key]
            ax.plot(r["freqs"], r["transmission"], label=r["description"],
                    linewidth=1.5)

    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("Effect of Infiltration Fluid Refractive Index")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()
    plt.tight_layout()
    plt.savefig("../../results/figures/fluid_sensitivity.png", dpi=300)
    plt.savefig("../../results/figures/fluid_sensitivity.pdf")

    # --- Plot 3: Field maps ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, (config_name, title) in zip(axes.flat, [
        ("empty", "Intact Crystal"),
        ("line_x_5", "5-Hole Infiltration"),
        ("line_x_11", "11-Hole Infiltration"),
        ("line_x_17", "Full-Span Infiltration"),
    ]):
        print(f"Computing field snapshot: {config_name}...")
        hz, eps = _snapshot_fields(
            config_name,
            INFILTRATION_CONFIGS[config_name],
        )
        # Overlay field on structure
        ax.imshow(eps.T, cmap="binary", alpha=0.3, origin="lower",
                  extent=[-10, 10, -6, 6])
        ax.imshow(hz.T, cmap="RdBu", alpha=0.7, origin="lower",
                  extent=[-10, 10, -6, 6], vmin=-1, vmax=1)
        ax.set_title(title)
        ax.set_xlabel("x (a)")
        ax.set_ylabel("y (a)")

    plt.suptitle("Field Distribution (Hz) — Waveguide Creation via Infiltration",
                 fontsize=14)
    plt.tight_layout()
    plt.savefig("../../results/figures/field_maps_creation.png", dpi=300)
    plt.savefig("../../results/figures/field_maps_creation.pdf")

    # Save all data
    np.savez(
        "../../results/data/infiltration_sweep.npz",
        **{k: v["transmission"] for k, v in results.items()},
        freqs=ref_freqs,
    )
    print("\nAll pathway creation simulations complete.")
