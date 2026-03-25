"""
DISORDER ROBUSTNESS ANALYSIS

Real microfluidic infiltration is imperfect. Test robustness by:
1. Randomly perturbing fluid level in each hole (±10% of fluid epsilon)
2. Randomly adding/removing 1-2 holes from the infiltration pattern
3. Running 20 random realizations and computing statistics

Report mean and standard deviation of transmission.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


N_REALIZATIONS = 20
PERTURBATION_STRENGTH = 0.10  # ±10% variation in fluid epsilon


def run_disordered_realization(seed, base_holes, perturbation_type="epsilon"):
    """Run one realization with random disorder."""
    rng = np.random.RandomState(seed)

    nx, ny = NX_PERIODS, NY_PERIODS

    if perturbation_type == "epsilon":
        # Each infiltrated hole gets a slightly different fluid epsilon
        sx = nx + 2 * PML_THICKNESS + 2
        sy = ny * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

        geometry = [
            mp.Block(size=mp.Vector3(sx, sy, mp.inf),
                     center=mp.Vector3(0, 0),
                     material=mp.Medium(epsilon=SI_EPSILON))
        ]

        infiltrated_set = set(base_holes)
        for ix in range(-nx // 2, nx // 2 + 1):
            for iy in range(-ny // 2, ny // 2 + 1):
                x = ix * LATTICE_CONSTANT
                y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
                if iy % 2 != 0:
                    x += 0.5 * LATTICE_CONSTANT

                if (ix, iy) in infiltrated_set:
                    # Perturbed fluid epsilon
                    delta = rng.uniform(-PERTURBATION_STRENGTH, PERTURBATION_STRENGTH)
                    eps_perturbed = FLUID_EPSILON * (1 + delta)
                    mat = mp.Medium(epsilon=eps_perturbed)
                else:
                    mat = mp.air

                geometry.append(mp.Cylinder(radius=HOLE_RADIUS, height=mp.inf,
                                            center=mp.Vector3(x, y, 0),
                                            material=mat))

    elif perturbation_type == "topology":
        # Randomly add or remove 1-2 holes from the pattern
        modified_holes = list(base_holes)
        n_changes = rng.randint(1, 3)
        for _ in range(n_changes):
            if rng.random() < 0.5 and len(modified_holes) > 3:
                # Remove a random hole
                idx = rng.randint(0, len(modified_holes))
                modified_holes.pop(idx)
            else:
                # Add an adjacent hole
                ref = modified_holes[rng.randint(0, len(modified_holes))]
                offsets = [(1, 0), (-1, 0), (0, 1), (0, -1)]
                offset = offsets[rng.randint(0, len(offsets))]
                new_hole = (ref[0] + offset[0], ref[1] + offset[1])
                if new_hole not in modified_holes:
                    modified_holes.append(new_hole)

        geometry, sx, sy = make_photonic_crystal_2d(
            nx=nx, ny=ny, infiltrated_holes=modified_holes)
    else:
        raise ValueError(f"Unknown perturbation_type: {perturbation_type}")

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    src_x = -sx / 2 + PML_THICKNESS + 0.5
    sources = [mp.Source(mp.GaussianSource(frequency=FCEN, fwidth=DF),
                         component=mp.Hz,
                         center=mp.Vector3(src_x, 0, 0),
                         size=mp.Vector3(0, 1, 0))]

    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim = mp.Simulation(cell_size=cell, geometry=geometry, sources=sources,
                        resolution=RESOLUTION_2D_FAST,  # Use fast resolution for sweeps
                        boundary_layers=pml)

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
    base_holes = INFILTRATION_CONFIGS["line_x_11"]

    all_results = {}
    for ptype in ["epsilon", "topology"]:
        print(f"\n{'='*60}")
        print(f"Disorder sweep: {ptype} perturbation ({N_REALIZATIONS} realizations)")
        print(f"{'='*60}")

        all_fluxes = []
        for i in range(N_REALIZATIONS):
            print(f"  Realization {i+1}/{N_REALIZATIONS}...")
            freqs, flux = run_disordered_realization(
                seed=i * 42, base_holes=base_holes,
                perturbation_type=ptype)
            all_fluxes.append(flux)

        all_fluxes = np.array(all_fluxes)
        all_results[ptype] = all_fluxes
        mean_flux = np.mean(all_fluxes, axis=0)
        std_flux = np.std(all_fluxes, axis=0)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(freqs, mean_flux - 2 * std_flux,
                        mean_flux + 2 * std_flux,
                        alpha=0.2, color="blue", label="±2σ envelope")
        ax.fill_between(freqs, mean_flux - std_flux,
                        mean_flux + std_flux,
                        alpha=0.3, color="blue", label="±1σ envelope")
        ax.plot(freqs, mean_flux, "b-", linewidth=2, label="Mean")
        ax.set_xlabel("Frequency (c/a)")
        ax.set_ylabel("Flux (arb.)")
        ax.set_title(f"Disorder Robustness — {ptype} perturbation "
                     f"(N={N_REALIZATIONS}, ±{PERTURBATION_STRENGTH*100:.0f}%)")
        ax.set_xlim(FMIN, FMAX)
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"../../results/figures/disorder_{ptype}.png", dpi=300)
        plt.savefig(f"../../results/figures/disorder_{ptype}.pdf")

        # Report statistics
        mask = (freqs > 0.22) & (freqs < 0.28)
        integrated_per_real = [np.sum(f[mask]) for f in all_fluxes]
        mean_int = np.mean(integrated_per_real)
        std_int = np.std(integrated_per_real)
        cv = std_int / (mean_int + 1e-20)
        ci_95 = 1.96 * std_int / np.sqrt(N_REALIZATIONS)
        print(f"\n  Integrated bandgap flux statistics:")
        print(f"    Mean:  {mean_int:.6f}")
        print(f"    Std:   {std_int:.6f}")
        print(f"    CV:    {cv:.3f} ({cv*100:.1f}%)")
        print(f"    95% CI: {mean_int:.6f} ± {ci_95:.6f}")
        if cv < 0.15:
            print(f"  ✓ Robust to {ptype} disorder (CV < 15%)")
        else:
            print(f"  ⚠ Moderate sensitivity to {ptype} disorder")

    # Save all data
    np.savez(
        "../../results/data/disorder.npz",
        freqs=freqs,
        epsilon_fluxes=all_results["epsilon"],
        topology_fluxes=all_results["topology"],
        n_realizations=N_REALIZATIONS,
        perturbation_strength=PERTURBATION_STRENGTH,
    )

    print("\nDisorder analysis complete.")
