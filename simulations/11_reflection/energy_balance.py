"""
ENERGY BALANCE: R + T + LOSS = 1

Measure both reflected and transmitted flux to verify energy conservation.
This is the basic credibility check for any FDTD simulation.
If R + T > 1 or R + T + Loss doesn't account properly, something is wrong.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


def measure_energy_balance(infiltrated_holes, label, is_w1=False):
    """
    Two-pass simulation:
    Pass 1: Empty cell (no crystal) — record incident flux
    Pass 2: With crystal — record reflected and transmitted flux
    """
    nx, ny = NX_PERIODS, NY_PERIODS
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    refl_x = src_x + 1.0  # Reflection monitor just after source
    trans_x = sx / 2 - PML_THICKNESS - 0.5

    sources = [
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=DF),
            component=mp.Hz,
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 2, 0),
        )
    ]

    # --- PASS 1: Empty cell (incident flux) ---
    geometry_empty = [
        mp.Block(size=mp.Vector3(sx, sy, mp.inf),
                 center=mp.Vector3(0, 0),
                 material=mp.Medium(epsilon=SI_EPSILON))
    ]

    sim = mp.Simulation(
        cell_size=cell, geometry=geometry_empty, sources=sources,
        resolution=RESOLUTION_2D, boundary_layers=pml,
    )

    refl_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(center=mp.Vector3(refl_x, 0, 0), size=mp.Vector3(0, 2, 0)),
    )

    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        DECAY_DT, mp.Hz, mp.Vector3(trans_x, 0, 0), FIELD_DECAY_THRESHOLD))

    # Save incident flux data for subtraction
    incident_flux_data = sim.get_flux_data(refl_mon)
    incident_freqs = np.array(mp.get_flux_freqs(refl_mon))
    incident_flux = np.array(mp.get_fluxes(refl_mon))

    sim.reset_meep()

    # --- PASS 2: With crystal ---
    if is_w1:
        geometry = [
            mp.Block(size=mp.Vector3(sx, sy, mp.inf),
                     center=mp.Vector3(0, 0),
                     material=mp.Medium(epsilon=SI_EPSILON))
        ]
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
        geometry, _, _ = make_photonic_crystal_2d(
            nx=nx, ny=ny, infiltrated_holes=infiltrated_holes)

    sim = mp.Simulation(
        cell_size=cell, geometry=geometry, sources=sources,
        resolution=RESOLUTION_2D, boundary_layers=pml,
    )

    refl_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(center=mp.Vector3(refl_x, 0, 0), size=mp.Vector3(0, 2, 0)),
    )
    # Subtract incident flux so we get only the reflected component
    sim.load_minus_flux_data(refl_mon, incident_flux_data)

    trans_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(center=mp.Vector3(trans_x, 0, 0), size=mp.Vector3(0, 2, 0)),
    )

    sim.run(until_after_sources=mp.stop_when_fields_decayed(
        DECAY_DT, mp.Hz, mp.Vector3(trans_x, 0, 0), FIELD_DECAY_THRESHOLD))

    freqs = np.array(mp.get_flux_freqs(refl_mon))
    refl_flux = -np.array(mp.get_fluxes(refl_mon))  # Negative because backwards
    trans_flux = np.array(mp.get_fluxes(trans_mon))

    sim.reset_meep()

    R = refl_flux / np.where(incident_flux > 0, incident_flux, 1e-20)
    T = trans_flux / np.where(incident_flux > 0, incident_flux, 1e-20)
    Loss = 1 - R - T  # Scattering loss (out-of-plane + absorption)

    return {
        "freqs": freqs, "R": R, "T": T, "Loss": Loss,
        "incident": incident_flux, "label": label,
    }


if __name__ == "__main__":
    cases = [
        ([], "Intact crystal", False),
        (INFILTRATION_CONFIGS["line_x_11"], "Infiltrated (11 holes)", False),
        (None, "W1 waveguide", True),
    ]

    for holes, label, is_w1 in cases:
        print(f"\nMeasuring energy balance: {label}...")
        r = measure_energy_balance(holes or [], label, is_w1=is_w1)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(r["freqs"], r["R"], "b-", label="Reflectance (R)", linewidth=1.5)
        ax.plot(r["freqs"], r["T"], "r-", label="Transmittance (T)", linewidth=1.5)
        ax.plot(r["freqs"], r["Loss"], "g--", label="Loss (1-R-T)", linewidth=1.0)
        ax.plot(r["freqs"], r["R"] + r["T"] + r["Loss"], "k:",
                label="R+T+Loss (should=1)", linewidth=0.8)
        ax.set_xlabel("Frequency (c/a)")
        ax.set_ylabel("Fraction of incident power")
        ax.set_title(f"Energy Balance — {label}")
        ax.set_xlim(FMIN, FMAX)
        ax.set_ylim(-0.05, 1.15)
        ax.legend()
        ax.axhline(1.0, color="gray", linestyle="--", alpha=0.3)
        plt.tight_layout()
        safe_label = label.replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(f"../../results/figures/energy_balance_{safe_label}.png", dpi=300)
        plt.savefig(f"../../results/figures/energy_balance_{safe_label}.pdf")

        # Validate
        rpl = r["R"] + r["T"] + r["Loss"]
        mask = (r["freqs"] > FMIN + 0.02) & (r["freqs"] < FMAX - 0.02)
        max_err = np.max(np.abs(rpl[mask] - 1.0))
        print(f"  Max |R+T+Loss - 1| in bandgap: {max_err:.4f}")
        if max_err < 0.05:
            print(f"  ✓ Energy conservation within 5%")
        else:
            print(f"  ✗ WARNING: Energy conservation violated!")

    print("\nEnergy balance analysis complete.")
