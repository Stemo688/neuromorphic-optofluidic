"""
3D VALIDATION: Finite-thickness silicon photonic crystal membrane.

Runs the key infiltration cases in full 3D to confirm:
1. The bandgap still exists for finite slab thickness
2. Infiltration-created waveguides still guide light
3. Quantitative transmission is within reasonable range of 2D predictions

Uses z-mirror symmetry to halve the computation.
Lower resolution (24 pixels/a) for primary runs, one high-res (40) for convergence check.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_3d


# Reduced domain for 3D — still need enough periods for meaningful waveguide
NX_3D = 16
NY_3D = 12

# Cases to validate in 3D
CASES_3D = {
    "empty_3d": {
        "description": "Intact crystal (3D membrane)",
        "holes": [],
    },
    "line_infiltrated_3d": {
        "description": "11-hole infiltrated line (3D membrane)",
        "holes": [(i, 0) for i in range(-5, 6)],
    },
    "w1_3d": {
        "description": "W1 waveguide — holes removed (3D membrane)",
        "holes": "W1",  # Special flag: remove holes instead of infiltrating
    },
    "route_A_3d": {
        "description": "Straight route (3D membrane)",
        "holes": [(i, 0) for i in range(-5, 6)],
    },
    "route_B_3d": {
        "description": "L-bend route (3D membrane)",
        "holes": [(i, 0) for i in range(-5, 1)] +
                 [(0, i) for i in range(1, 5)],
    },
}


def run_3d_case(case_name, case_config, resolution=RESOLUTION_3D):
    """Run a single 3D transmission simulation."""
    print(f"\n{'='*60}")
    print(f"3D case: {case_name} (resolution={resolution})")
    print(f"  {case_config['description']}")
    print(f"{'='*60}")
    t0 = time.time()

    nx, ny = NX_3D, NY_3D
    slab_h = SLAB_THICKNESS

    is_w1 = case_config["holes"] == "W1"

    if is_w1:
        # Build W1 manually: crystal with center row removed
        geometry, sx, sy, sz = _build_w1_3d(nx, ny, slab_h)
    else:
        geometry, sx, sy, sz = make_photonic_crystal_3d(
            nx=nx, ny=ny,
            slab_thickness=slab_h,
            infiltrated_holes=case_config["holes"],
        )

    cell = mp.Vector3(sx, sy, sz)
    pml = [mp.PML(PML_THICKNESS)]

    # Source: TE-like mode in the slab plane
    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=DF),
            component=mp.Hz,  # TE polarization (Hz, Ex, Ey in-plane)
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 1, slab_h),  # Source spans slab thickness
        )
    ]

    # Z-mirror symmetry for TE-like modes (Hz is even in z for the fundamental)
    symmetries = [mp.Mirror(mp.Z, phase=+1)]

    # For cases with y-symmetry (straight waveguides), also use y-mirror
    if case_name in ["empty_3d", "line_infiltrated_3d", "w1_3d", "route_A_3d"]:
        symmetries.append(mp.Mirror(mp.Y, phase=-1))  # Hz is odd under y-mirror for TE

    flux_x = sx / 2 - PML_THICKNESS - 0.5

    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        boundary_layers=pml,
        symmetries=symmetries,
    )

    # In-plane flux monitor (at output face, spanning slab thickness)
    flux_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(
            center=mp.Vector3(flux_x, 0, 0),
            size=mp.Vector3(0, 2, slab_h + 1),
        ),
    )

    # For route_B, also add perpendicular monitor
    flux_b_mon = None
    if case_name == "route_B_3d":
        port_b_y = sy / 2 - PML_THICKNESS - 0.5
        flux_b_mon = sim.add_flux(
            FCEN, DF, NFREQ,
            mp.FluxRegion(
                center=mp.Vector3(0, port_b_y, 0),
                size=mp.Vector3(2, 0, slab_h + 1),
            ),
        )

    # Estimate memory usage
    nx_pts = int(sx * resolution)
    ny_pts = int(sy * resolution)
    nz_pts = int(sz * resolution)
    total_pts = nx_pts * ny_pts * nz_pts
    # With symmetries, effective points are reduced
    n_sym = len(symmetries)
    effective_pts = total_pts / (2 ** n_sym)
    mem_est_gb = effective_pts * 48 / 1e9  # 48 bytes per point (6 components * 8 bytes)
    print(f"  Grid: {nx_pts}x{ny_pts}x{nz_pts} = {total_pts/1e6:.1f}M points")
    print(f"  With {n_sym} symmetries: {effective_pts/1e6:.1f}M effective points")
    print(f"  Estimated RAM: {mem_est_gb:.1f} GB")

    if mem_est_gb > 28:
        print(f"  WARNING: Estimated memory ({mem_est_gb:.1f} GB) may exceed available RAM.")
        print(f"  Consider reducing resolution or domain size.")

    # Run simulation
    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0),
            FIELD_DECAY_THRESHOLD
        ),
    )

    elapsed = time.time() - t0
    print(f"  Completed in {elapsed/60:.1f} minutes")

    freqs = np.array(mp.get_flux_freqs(flux_mon))
    flux_a = np.array(mp.get_fluxes(flux_mon))

    flux_b = None
    if flux_b_mon is not None:
        flux_b = np.array(mp.get_fluxes(flux_b_mon))

    # Capture a mid-slab field snapshot for visualization
    hz_slice = sim.get_array(
        center=mp.Vector3(0, 0, 0),
        size=mp.Vector3(sx, sy, 0),
        component=mp.Hz,
    )
    eps_slice = sim.get_array(
        center=mp.Vector3(0, 0, 0),
        size=mp.Vector3(sx, sy, 0),
        component=mp.Dielectric,
    )

    sim.reset_meep()

    return {
        "freqs": freqs,
        "flux_a": flux_a,
        "flux_b": flux_b,
        "hz_slice": hz_slice,
        "eps_slice": eps_slice,
        "elapsed_min": elapsed / 60,
        "description": case_config["description"],
        "resolution": resolution,
        "mem_est_gb": mem_est_gb,
    }


def _build_w1_3d(nx, ny, slab_h):
    """Build 3D W1 waveguide: crystal with center row of holes removed."""
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
    sz = slab_h + 4 * PML_THICKNESS + 4

    geometry = [
        mp.Block(
            size=mp.Vector3(sx, sy, slab_h),
            center=mp.Vector3(0, 0, 0),
            material=mp.Medium(epsilon=SI_EPSILON),
        )
    ]

    for ix in range(-nx // 2, nx // 2 + 1):
        for iy in range(-ny // 2, ny // 2 + 1):
            if iy == 0:
                continue  # Remove center row for W1

            x = ix * LATTICE_CONSTANT
            y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
            if iy % 2 != 0:
                x += 0.5 * LATTICE_CONSTANT

            geometry.append(
                mp.Cylinder(
                    radius=HOLE_RADIUS,
                    height=slab_h,
                    center=mp.Vector3(x, y, 0),
                    material=mp.air,
                )
            )

    return geometry, sx, sy, sz


def run_3d_reference(resolution=RESOLUTION_3D):
    """Reference: bare silicon slab, no crystal. For normalization."""
    print("\nRunning 3D reference (bare Si slab)...")
    t0 = time.time()

    nx, ny = NX_3D, NY_3D
    slab_h = SLAB_THICKNESS
    sx = nx + 2 * PML_THICKNESS + 2
    sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
    sz = slab_h + 4 * PML_THICKNESS + 4

    geometry = [
        mp.Block(
            size=mp.Vector3(sx, sy, slab_h),
            center=mp.Vector3(0, 0, 0),
            material=mp.Medium(epsilon=SI_EPSILON),
        )
    ]

    cell = mp.Vector3(sx, sy, sz)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=DF),
            component=mp.Hz,
            center=mp.Vector3(src_x, 0, 0),
            size=mp.Vector3(0, 1, slab_h),
        )
    ]

    symmetries = [mp.Mirror(mp.Z, phase=+1), mp.Mirror(mp.Y, phase=-1)]

    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        boundary_layers=pml,
        symmetries=symmetries,
    )

    flux_mon = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(
            center=mp.Vector3(flux_x, 0, 0),
            size=mp.Vector3(0, 2, slab_h + 1),
        ),
    )

    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0),
            FIELD_DECAY_THRESHOLD
        ),
    )

    elapsed = time.time() - t0
    print(f"  Reference completed in {elapsed/60:.1f} minutes")

    freqs = np.array(mp.get_flux_freqs(flux_mon))
    flux = np.array(mp.get_fluxes(flux_mon))

    sim.reset_meep()
    return freqs, flux


def run_3d_convergence_check():
    """
    Run the infiltrated line case at two resolutions (24 and 40)
    to verify 3D results are converged.
    """
    print("\n" + "=" * 60)
    print("3D CONVERGENCE CHECK")
    print("=" * 60)

    case = CASES_3D["line_infiltrated_3d"]
    results = {}

    for res in [RESOLUTION_3D, RESOLUTION_3D_HIGH]:
        results[res] = run_3d_case(
            f"convergence_res{res}",
            case,
            resolution=res,
        )

    return results


if __name__ == "__main__":
    all_results = {}

    # Step 1: Reference (bare slab)
    ref_freqs, ref_flux = run_3d_reference()

    # Step 2: Run all 3D cases
    for case_name, case_config in CASES_3D.items():
        result = run_3d_case(case_name, case_config)
        all_results[case_name] = result

    # Step 3: Convergence check (slow — runs line case at high res)
    conv_results = run_3d_convergence_check()

    # --- PLOTTING ---

    # Figure 1: 2D vs 3D transmission comparison
    # Load 2D results for comparison
    try:
        data_2d = np.load("../../results/data/infiltration_sweep.npz")
        has_2d = True
    except FileNotFoundError:
        has_2d = False
        print("WARNING: 2D results not found. Run simulation 04 first for comparison.")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: Empty crystal — 3D bandgap verification
    ax = axes[0]
    r = all_results["empty_3d"]
    trans_3d = r["flux_a"] / np.where(ref_flux > 0, ref_flux, 1e-20)
    ax.plot(r["freqs"], trans_3d, "b-", label="3D membrane", linewidth=1.5)
    if has_2d and "empty" in data_2d:
        ax.plot(data_2d["freqs"], data_2d["empty"], "r--", label="2D (infinite slab)",
                linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("Intact Crystal — Bandgap Verification")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()

    # Panel B: Infiltrated waveguide — 3D guidance verification
    ax = axes[1]
    r = all_results["line_infiltrated_3d"]
    trans_3d = r["flux_a"] / np.where(ref_flux > 0, ref_flux, 1e-20)
    ax.plot(r["freqs"], trans_3d, "b-", label="3D membrane", linewidth=1.5)
    if has_2d and "line_x_11" in data_2d:
        ax.plot(data_2d["freqs"], data_2d["line_x_11"], "r--",
                label="2D (infinite slab)", linewidth=1.5, alpha=0.7)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("Infiltrated Waveguide — 2D vs 3D")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()

    # Panel C: W1 reference — 3D
    ax = axes[2]
    r = all_results["w1_3d"]
    trans_3d = r["flux_a"] / np.where(ref_flux > 0, ref_flux, 1e-20)
    ax.plot(r["freqs"], trans_3d, "b-", label="3D membrane", linewidth=1.5)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("W1 Waveguide — 3D Reference")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()

    plt.suptitle("3D Membrane Validation — Finite Slab Thickness (h/a = 0.55)",
                 fontsize=14)
    plt.tight_layout()
    plt.savefig("../../results/figures/3d_validation.png", dpi=300)
    plt.savefig("../../results/figures/3d_validation.pdf")

    # Figure 2: Mid-slab field maps (3D)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for ax_row, (case_name, title) in zip(
        axes.T,
        [
            ("empty_3d", "Intact Crystal"),
            ("line_infiltrated_3d", "Infiltrated Waveguide"),
            ("w1_3d", "W1 Waveguide"),
        ],
    ):
        r = all_results[case_name]

        # Top: dielectric structure
        ax_row[0].imshow(r["eps_slice"].T, cmap="gray", origin="lower")
        ax_row[0].set_title(f"{title} — Structure")
        ax_row[0].set_xlabel("x (pixels)")
        ax_row[0].set_ylabel("y (pixels)")

        # Bottom: Hz field at midplane
        vmax = np.max(np.abs(r["hz_slice"])) * 0.8
        ax_row[1].imshow(
            r["hz_slice"].T, cmap="RdBu", origin="lower",
            vmin=-vmax, vmax=vmax,
        )
        ax_row[1].set_title(f"{title} — Hz Field (z=0)")
        ax_row[1].set_xlabel("x (pixels)")
        ax_row[1].set_ylabel("y (pixels)")

    plt.suptitle("3D Membrane — Mid-Slab Field Distributions", fontsize=14)
    plt.tight_layout()
    plt.savefig("../../results/figures/3d_field_maps.png", dpi=300)
    plt.savefig("../../results/figures/3d_field_maps.pdf")

    # Figure 3: 3D convergence check
    fig, ax = plt.subplots(figsize=(8, 5))
    for res, r in sorted(conv_results.items()):
        trans = r["flux_a"] / np.where(ref_flux > 0, ref_flux, 1e-20)
        ax.plot(r["freqs"], trans,
                label=f"res={res} ({r['elapsed_min']:.0f} min, "
                      f"~{r['mem_est_gb']:.1f} GB)",
                linewidth=1.5)
    ax.set_xlabel("Frequency (c/a)")
    ax.set_ylabel("Normalized Transmission")
    ax.set_title("3D Convergence: Infiltrated Waveguide at Resolution 24 vs 40")
    ax.set_xlim(FMIN, FMAX)
    ax.legend()
    plt.tight_layout()
    plt.savefig("../../results/figures/3d_convergence.png", dpi=300)
    plt.savefig("../../results/figures/3d_convergence.pdf")

    # Print timing summary
    print("\n" + "=" * 60)
    print("3D VALIDATION — TIMING SUMMARY")
    print("=" * 60)
    total_time = 0
    for name, r in all_results.items():
        print(f"  {name}: {r['elapsed_min']:.1f} min "
              f"(~{r['mem_est_gb']:.1f} GB RAM)")
        total_time += r["elapsed_min"]
    for res, r in conv_results.items():
        print(f"  convergence_res{res}: {r['elapsed_min']:.1f} min "
              f"(~{r['mem_est_gb']:.1f} GB RAM)")
        total_time += r["elapsed_min"]
    print(f"\n  TOTAL: {total_time:.0f} minutes ({total_time/60:.1f} hours)")

    # Save all 3D data
    save_dict = {"ref_freqs": ref_freqs, "ref_flux": ref_flux}
    for name, r in all_results.items():
        save_dict[f"{name}_freqs"] = r["freqs"]
        save_dict[f"{name}_flux_a"] = r["flux_a"]
        if r["flux_b"] is not None:
            save_dict[f"{name}_flux_b"] = r["flux_b"]
    np.savez("../../results/data/3d_validation.npz", **save_dict)

    print("\n3D validation complete. All results saved.")
