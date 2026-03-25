"""
Simulate transmission through a W1 photonic crystal waveguide.
The W1 is created by removing one row of holes (iy=0) from the crystal.
This serves as the baseline for comparison with infiltration-created waveguides.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


def simulate_w1_transmission(resolution=RESOLUTION_2D):
    """Run transmission simulation for W1 waveguide."""

    # Build crystal with center row removed (W1 waveguide)
    # We'll build the crystal manually to remove the iy=0 row
    nx, ny = NX_PERIODS, NY_PERIODS
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    geometry = [
        mp.Block(
            size=mp.Vector3(sx, sy, mp.inf),
            center=mp.Vector3(0, 0),
            material=mp.Medium(epsilon=SI_EPSILON),
        )
    ]

    # Add all holes EXCEPT the center row (iy=0)
    for ix in range(-nx // 2, nx // 2 + 1):
        for iy in range(-ny // 2, ny // 2 + 1):
            if iy == 0:
                continue  # Skip center row — this creates the W1 waveguide

            x = ix * LATTICE_CONSTANT
            y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
            if iy % 2 != 0:
                x += 0.5 * LATTICE_CONSTANT

            geometry.append(
                mp.Cylinder(
                    radius=HOLE_RADIUS,
                    height=mp.inf,
                    center=mp.Vector3(x, y, 0),
                    material=mp.air,
                )
            )

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    # Source at left end of waveguide
    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=DF),
            component=mp.Hz,  # TE polarization
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 1, 0),
        )
    ]

    # Flux monitor at right end
    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        boundary_layers=pml,
        symmetries=[mp.Mirror(mp.Y, phase=-1)] if SYMMETRY_Z else [],
    )

    flux_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(center=mp.Vector3(flux_x, 0, 0), size=mp.Vector3(0, 2, 0)),
    )

    # Run until fields decay
    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0), FIELD_DECAY_THRESHOLD
        ),
    )

    # Get flux spectrum
    flux_freqs = mp.get_flux_freqs(flux_mon)
    flux_data = mp.get_fluxes(flux_mon)

    return np.array(flux_freqs), np.array(flux_data), sim


def simulate_bulk_transmission(resolution=RESOLUTION_2D):
    """
    Reference simulation: same source through homogeneous silicon slab
    (no photonic crystal). Used for normalization.
    """
    nx, ny = NX_PERIODS, NY_PERIODS
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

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
        symmetries=[mp.Mirror(mp.Y, phase=-1)] if SYMMETRY_Z else [],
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

    flux_freqs = mp.get_flux_freqs(flux_mon)
    flux_data = mp.get_fluxes(flux_mon)

    return np.array(flux_freqs), np.array(flux_data)


if __name__ == "__main__":
    print("Running bulk reference simulation...")
    ref_freqs, ref_flux = simulate_bulk_transmission()

    print("Running W1 waveguide simulation...")
    w1_freqs, w1_flux, sim = simulate_w1_transmission()

    # Normalized transmission
    transmission = w1_flux / np.where(ref_flux > 0, ref_flux, 1e-20)

    # Convert frequency to wavelength (λ = a/f, in units of a)
    wavelengths = 1.0 / w1_freqs  # in units of a

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(w1_freqs, transmission)
    ax1.set_xlabel("Frequency (c/a)")
    ax1.set_ylabel("Transmission")
    ax1.set_title("W1 Waveguide Transmission (Normalized)")
    ax1.set_xlim(FMIN, FMAX)
    ax1.axhspan(0, 0, alpha=0.1)

    ax2.plot(wavelengths, transmission)
    ax2.set_xlabel("Wavelength (a)")
    ax2.set_ylabel("Transmission")
    ax2.set_title("W1 Waveguide Transmission vs Wavelength")
    ax2.set_xlim(1 / FMAX, 1 / FMIN)

    plt.tight_layout()
    plt.savefig("../../results/figures/w1_transmission.png", dpi=300)
    plt.savefig("../../results/figures/w1_transmission.pdf")

    # Save data
    np.savez(
        "../../results/data/w1_transmission.npz",
        freqs=w1_freqs, flux=w1_flux,
        ref_flux=ref_flux, transmission=transmission,
    )
    print("W1 baseline complete.")
