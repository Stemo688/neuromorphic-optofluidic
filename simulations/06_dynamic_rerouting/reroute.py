"""
NEUROMORPHIC REROUTING DEMONSTRATION

A source sends light into the crystal. Two output monitors (Port A, Port B)
are placed at different locations. By changing the infiltration pattern,
we route light to Port A, Port B, or split between both.

This directly demonstrates activity-dependent structural plasticity:
the "network topology" (which output receives the signal) is determined
by the infiltration state.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


# Rerouting configurations
ROUTE_CONFIGS = {
    "route_A": {
        "description": "Route to Port A (straight path)",
        "holes": [(i, 0) for i in range(-7, 8)],
    },
    "route_B": {
        "description": "Route to Port B (bent path via L-junction)",
        "holes": [(i, 0) for i in range(-7, 1)] +
                 [(0, i) for i in range(1, 7)],
    },
    "split_AB": {
        "description": "Split to both ports (Y-junction)",
        "holes": [(i, 0) for i in range(-7, 1)] +
                 [(i, i) for i in range(1, 5)] +         # Branch to B
                 [(i, 0) for i in range(1, 8)],           # Continue to A
    },
    "blocked": {
        "description": "No infiltration — signal blocked by bandgap",
        "holes": [],
    },
}


def run_rerouting_demo():
    nx, ny = NX_PERIODS, NY_PERIODS
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    results = {}

    for config_name, config in ROUTE_CONFIGS.items():
        print(f"\nRunning rerouting config: {config_name}")
        print(f"  {config['description']}")

        geometry, _, _ = make_photonic_crystal_2d(
            nx=nx, ny=ny,
            infiltrated_holes=config["holes"],
        )

        cell = mp.Vector3(sx, sy, 0)
        pml = [mp.PML(PML_THICKNESS)]

        # Source at left
        src_x = -sx / 2 + PML_THICKNESS + 0.5
        sources = [
            mp.Source(
                mp.GaussianSource(frequency=FCEN, fwidth=DF),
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

        # Port A: right side, y=0 (straight through)
        port_a_x = sx / 2 - PML_THICKNESS - 0.5
        flux_a = sim.add_flux(
            FCEN, DF, NFREQ,
            mp.FluxRegion(
                center=mp.Vector3(port_a_x, 0, 0),
                size=mp.Vector3(0, 2, 0),
            ),
        )

        # Port B: top side, x=0 (perpendicular)
        port_b_y = sy / 2 - PML_THICKNESS - 0.5
        flux_b = sim.add_flux(
            FCEN, DF, NFREQ,
            mp.FluxRegion(
                center=mp.Vector3(0, port_b_y, 0),
                size=mp.Vector3(2, 0, 0),
            ),
        )

        sim.run(
            until_after_sources=mp.stop_when_fields_decayed(
                DECAY_DT, mp.Hz, mp.Vector3(port_a_x, 0, 0),
                FIELD_DECAY_THRESHOLD
            ),
        )

        freqs = np.array(mp.get_flux_freqs(flux_a))
        flux_a_data = np.array(mp.get_fluxes(flux_a))
        flux_b_data = np.array(mp.get_fluxes(flux_b))

        results[config_name] = {
            "freqs": freqs,
            "port_a": flux_a_data,
            "port_b": flux_b_data,
            "description": config["description"],
        }

        sim.reset_meep()

    return results


if __name__ == "__main__":
    results = run_rerouting_demo()

    # Plot: bar chart of integrated power at each port for each config
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: transmission spectra at Port A
    ax = axes[0]
    for name, r in results.items():
        ax.plot(r["freqs"], r["port_a"], label=f"{name}", linewidth=1.5)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Flux (arb. units)")
    ax.set_title("Port A (Straight-Through)")
    ax.set_xlim(FMIN, FMAX)
    ax.legend(fontsize=8)

    # Right: transmission spectra at Port B
    ax = axes[1]
    for name, r in results.items():
        ax.plot(r["freqs"], r["port_b"], label=f"{name}", linewidth=1.5)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Flux (arb. units)")
    ax.set_title("Port B (Perpendicular)")
    ax.set_xlim(FMIN, FMAX)
    ax.legend(fontsize=8)

    plt.suptitle(
        "Optical Signal Rerouting via Infiltration Pattern — "
        "Structural Plasticity Demonstration",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig("../../results/figures/rerouting_demo.png", dpi=300)
    plt.savefig("../../results/figures/rerouting_demo.pdf")

    # Summary bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    names = list(results.keys())
    # Integrate flux in bandgap region
    mask = (results[names[0]]["freqs"] > 0.22) & (results[names[0]]["freqs"] < 0.28)
    port_a_power = [np.sum(results[n]["port_a"][mask]) for n in names]
    port_b_power = [np.sum(results[n]["port_b"][mask]) for n in names]

    x = np.arange(len(names))
    width = 0.35
    ax.bar(x - width / 2, port_a_power, width, label="Port A", color="#2196F3")
    ax.bar(x + width / 2, port_b_power, width, label="Port B", color="#FF9800")
    ax.set_xticks(x)
    ax.set_xticklabels([results[n]["description"] for n in names],
                       rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Integrated Flux in Bandgap (arb. units)")
    ax.set_title("Signal Routing via Optofluidic Structural Plasticity")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../../results/figures/rerouting_summary.png", dpi=300)
    plt.savefig("../../results/figures/rerouting_summary.pdf")

    np.savez("../../results/data/rerouting.npz",
             **{f"{k}_a": v["port_a"] for k, v in results.items()},
             **{f"{k}_b": v["port_b"] for k, v in results.items()},
             freqs=results[names[0]]["freqs"])

    print("\nRerouting demonstration complete.")
