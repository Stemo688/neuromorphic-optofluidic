"""
PROPAGATION LOSS MEASUREMENT

Place flux monitors at multiple positions along the waveguide
to measure how guided power decays with distance.

Report loss in dB per lattice constant for:
- W1 waveguide (reference)
- Infiltrated waveguide (various fluid indices)
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


def measure_propagation_loss(infiltrated_holes, label, is_w1=False,
                              fluid_eps=FLUID_EPSILON):
    nx, ny = NX_PERIODS, NY_PERIODS

    if is_w1:
        # Build W1
        sx = nx + 2 * PML_THICKNESS + 2
        sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
        geometry = [mp.Block(size=mp.Vector3(sx, sy, mp.inf),
                             center=mp.Vector3(0, 0),
                             material=mp.Medium(epsilon=SI_EPSILON))]
        for ix in range(-nx // 2, nx // 2 + 1):
            for iy in range(-ny // 2, ny // 2 + 1):
                if iy == 0:
                    continue
                x = ix * LATTICE_CONSTANT
                y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
                if iy % 2 != 0:
                    x += 0.5 * LATTICE_CONSTANT
                geometry.append(mp.Cylinder(radius=HOLE_RADIUS, height=mp.inf,
                                            center=mp.Vector3(x, y, 0),
                                            material=mp.air))
    else:
        geometry, sx, sy = make_photonic_crystal_2d(
            nx=nx, ny=ny,
            infiltrated_holes=infiltrated_holes,
            fluid_eps=fluid_eps,
        )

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

    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=RESOLUTION_2D,
        boundary_layers=pml,
    )

    # Place flux monitors every 2 lattice constants along the waveguide
    monitor_positions = np.arange(-6, 9, 2.0)  # x positions in units of a
    flux_monitors = []
    for x_pos in monitor_positions:
        fm = sim.add_flux(
            FCEN, DF, NFREQ,
            mp.FluxRegion(
                center=mp.Vector3(x_pos, 0, 0),
                size=mp.Vector3(0, 2, 0),
            ),
        )
        flux_monitors.append(fm)

    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz,
            mp.Vector3(monitor_positions[-1], 0, 0),
            FIELD_DECAY_THRESHOLD
        ),
    )

    # Extract integrated flux at each monitor position
    freqs = np.array(mp.get_flux_freqs(flux_monitors[0]))
    all_fluxes = [np.array(mp.get_fluxes(fm)) for fm in flux_monitors]

    sim.reset_meep()

    return {
        "positions": monitor_positions,
        "freqs": freqs,
        "fluxes": all_fluxes,
        "label": label,
    }


if __name__ == "__main__":
    cases = [
        (None, "W1 waveguide", True, SI_EPSILON),
        (INFILTRATION_CONFIGS["line_x_17"], "Infiltrated (n=1.52)", False,
         FLUID_EPSILON),
    ]

    # Add a couple more fluid indices for comparison
    for n_fluid in [1.33, 1.70]:
        eps = n_fluid ** 2
        holes = INFILTRATION_CONFIGS["line_x_17"]
        cases.append((holes, f"Infiltrated (n={n_fluid})", False, eps))

    results = []
    for holes, label, is_w1, eps in cases:
        print(f"\nMeasuring propagation loss: {label}...")
        r = measure_propagation_loss(holes or [], label, is_w1=is_w1,
                                      fluid_eps=eps)
        results.append(r)

    # Compute loss: integrate flux in bandgap, fit exponential decay
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for r in results:
        # Integrate flux in bandgap frequency range
        mask = (r["freqs"] > 0.22) & (r["freqs"] < 0.28)
        integrated = [np.sum(f[mask]) for f in r["fluxes"]]
        integrated = np.array(integrated)
        # Normalize to first monitor
        if integrated[0] > 0:
            integrated_norm = integrated / integrated[0]
        else:
            integrated_norm = integrated

        ax1.plot(r["positions"], integrated_norm, "o-", label=r["label"])

        # Compute loss in dB
        with np.errstate(divide="ignore", invalid="ignore"):
            loss_db = 10 * np.log10(np.where(integrated_norm > 0,
                                              integrated_norm, 1e-20))
        ax2.plot(r["positions"], loss_db, "o-", label=r["label"])

    ax1.set_xlabel("Position along waveguide (a)")
    ax1.set_ylabel("Normalized guided power")
    ax1.set_title("Power Decay Along Waveguide")
    ax1.legend(fontsize=8)
    ax1.set_ylim(0, 1.1)

    ax2.set_xlabel("Position along waveguide (a)")
    ax2.set_ylabel("Guided power (dB)")
    ax2.set_title("Propagation Loss")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("../../results/figures/propagation_loss.png", dpi=300)
    plt.savefig("../../results/figures/propagation_loss.pdf")
    print("\nPropagation loss analysis complete.")
