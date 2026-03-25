"""
MODE PROFILE ANALYSIS

Extract the transverse field profile (Hz cross-section perpendicular to
propagation) for:
1. W1 waveguide (reference — well-characterized in literature)
2. Infiltrated waveguide (the novel structure)
3. Intact crystal (should show evanescent/no mode)

Compare mode confinement, effective width, and symmetry.
This proves infiltration creates a true guided mode, not leaky scattering.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


def extract_mode_profile(infiltrated_holes, label, is_w1=False,
                          freq=FCEN, resolution=RESOLUTION_2D):
    """
    Run CW source at a specific frequency and extract the field
    cross-section perpendicular to the waveguide at multiple x positions.
    """
    nx, ny = NX_PERIODS, NY_PERIODS

    if is_w1:
        geometry, sx, sy = _build_w1_2d(nx, ny)
    else:
        geometry, sx, sy = make_photonic_crystal_2d(
            nx=nx, ny=ny,
            infiltrated_holes=infiltrated_holes,
        )

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [
        mp.Source(
            mp.ContinuousSource(frequency=freq),
            component=mp.Hz,
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 1, 0),
        )
    ]

    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        boundary_layers=pml,
    )

    # Run to steady state
    sim.run(until=500)

    # Extract cross-sections at multiple x positions along the waveguide
    profile_positions = [-3, -1, 0, 1, 3, 5]  # in units of a from center
    profiles = {}

    for x_pos in profile_positions:
        # Get Hz along y at this x position
        y_coords = np.linspace(-sy / 2 + PML_THICKNESS,
                                sy / 2 - PML_THICKNESS, 500)
        hz_profile = []
        for y in y_coords:
            hz_val = sim.get_field_point(mp.Hz, mp.Vector3(x_pos, y, 0))
            hz_profile.append(np.real(hz_val))
        profiles[x_pos] = np.array(hz_profile)

    # Also get the full 2D field for context
    hz_2d = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Hz)
    eps_2d = sim.get_array(center=mp.Vector3(), size=cell, component=mp.Dielectric)

    sim.reset_meep()

    return {
        "y_coords": y_coords,
        "profiles": profiles,
        "hz_2d": hz_2d,
        "eps_2d": eps_2d,
        "label": label,
    }


def _build_w1_2d(nx, ny):
    """Build 2D W1 waveguide."""
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    geometry = [
        mp.Block(size=mp.Vector3(sx, sy, mp.inf), center=mp.Vector3(0, 0),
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
                                        center=mp.Vector3(x, y, 0), material=mp.air))
    return geometry, sx, sy


if __name__ == "__main__":
    cases = [
        ([], "Intact crystal", False),
        (INFILTRATION_CONFIGS["line_x_11"], "Infiltrated (11 holes)", False),
        (INFILTRATION_CONFIGS["line_x_17"], "Infiltrated (17 holes)", False),
        (None, "W1 waveguide", True),
    ]

    results = []
    for holes, label, is_w1 in cases:
        print(f"\nExtracting mode profile: {label}...")
        r = extract_mode_profile(holes or [], label, is_w1=is_w1)
        results.append(r)

    # Plot: mode profiles at x=0 for all cases
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5),
                              sharey=True)
    for ax, r in zip(axes, results):
        profile = r["profiles"][0]  # x=0
        ax.plot(r["y_coords"], np.abs(profile), linewidth=1.5)
        ax.set_xlabel("y (a)")
        ax.set_title(r["label"])
        ax.axvline(0, color="gray", linestyle="--", alpha=0.3)
    axes[0].set_ylabel("|Hz| (arb.)")
    plt.suptitle("Guided Mode Profiles at x = 0 (Perpendicular to Propagation)")
    plt.tight_layout()
    plt.savefig("../../results/figures/mode_profiles.png", dpi=300)
    plt.savefig("../../results/figures/mode_profiles.pdf")

    # Plot: mode evolution along propagation (for infiltrated case)
    fig, ax = plt.subplots(figsize=(10, 5))
    r = results[1]  # 11-hole infiltrated
    for x_pos, profile in sorted(r["profiles"].items()):
        ax.plot(r["y_coords"], np.abs(profile),
                label=f"x = {x_pos}a", alpha=0.8)
    ax.set_xlabel("y (a)")
    ax.set_ylabel("|Hz| (arb.)")
    ax.set_title("Mode Profile Evolution Along Infiltrated Waveguide")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../../results/figures/mode_evolution.png", dpi=300)
    plt.savefig("../../results/figures/mode_evolution.pdf")

    print("\nMode profile analysis complete.")
