"""
Resolution convergence study.
Run the same simulation (line_x_11 infiltration) at multiple resolutions
to verify results are converged at our chosen resolution.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d


def convergence_study():
    resolutions = [8, 12, 16, 20, 24, 28, 32, 40, 48]
    results = {}

    holes = INFILTRATION_CONFIGS["line_x_11"]

    for res in resolutions:
        print(f"\n--- Resolution: {res} pixels/a ---")
        t0 = time.time()

        geometry, sx, sy = make_photonic_crystal_2d(
            infiltrated_holes=holes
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

        flux_x = sx / 2 - PML_THICKNESS - 0.5
        sim = mp.Simulation(
            cell_size=cell,
            geometry=geometry,
            sources=sources,
            resolution=res,
            boundary_layers=pml,
        )

        flux_mon = sim.add_flux(
            FCEN, DF, NFREQ,
            mp.FluxRegion(
                center=mp.Vector3(flux_x, 0, 0),
                size=mp.Vector3(0, 2, 0)
            ),
        )

        sim.run(
            until_after_sources=mp.stop_when_fields_decayed(
                DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0),
                FIELD_DECAY_THRESHOLD
            ),
        )

        elapsed = time.time() - t0
        freqs = np.array(mp.get_flux_freqs(flux_mon))
        flux = np.array(mp.get_fluxes(flux_mon))

        results[res] = {
            "freqs": freqs,
            "flux": flux,
            "time_seconds": elapsed,
        }

        print(f"  Completed in {elapsed:.1f}s")
        sim.reset_meep()

    return results


if __name__ == "__main__":
    results = convergence_study()

    # Plot convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: overlay spectra at all resolutions
    for res, r in sorted(results.items()):
        ax1.plot(r["freqs"], r["flux"],
                 label=f"res={res} ({r['time_seconds']:.0f}s)",
                 alpha=0.8)
    ax1.set_xlabel("Frequency (c/a)")
    ax1.set_ylabel("Flux")
    ax1.set_title("Transmission vs Resolution")
    ax1.set_xlim(FMIN, FMAX)
    ax1.legend(fontsize=7)

    # Right: integrated flux vs resolution (convergence metric)
    resolutions = sorted(results.keys())
    mask = (results[resolutions[0]]["freqs"] > 0.22) & \
           (results[resolutions[0]]["freqs"] < 0.28)
    integrated = [np.sum(results[r]["flux"][mask]) for r in resolutions]
    times = [results[r]["time_seconds"] for r in resolutions]

    ax2.plot(resolutions, integrated, "bo-", label="Integrated flux")
    ax2.set_xlabel("Resolution (pixels/a)")
    ax2.set_ylabel("Integrated Flux in Bandgap")
    ax2.set_title("Convergence of Integrated Flux")

    ax2_twin = ax2.twinx()
    ax2_twin.plot(resolutions, times, "r^--", label="Wall time")
    ax2_twin.set_ylabel("Wall Time (s)", color="red")
    ax2_twin.tick_params(axis="y", labelcolor="red")

    ax2.legend(loc="upper left")
    ax2_twin.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("../../results/figures/convergence.png", dpi=300)
    plt.savefig("../../results/figures/convergence.pdf")

    np.savez("../../results/data/convergence.npz",
             resolutions=resolutions,
             integrated_flux=integrated,
             wall_times=times)

    print("\nConvergence study complete.")
