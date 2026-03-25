"""
Spike-Timing-Dependent Plasticity (STDP) in Optofluidic Photonic Crystal

Two-phase approach:
  Phase 1: Hebbian CW feedback creates initial waveguide (pre-computed)
  Phase 2: Counter-propagating pulsed sources with timing delay Δt
           refine the pathway based on pulse coincidence location

Key physics:
  - In the pre-formed defect-mode waveguide, pulses propagate as guided modes
    (not evanescent — the bandgap is broken along the channel)
  - Where counter-propagating pulses overlap, |E|² is enhanced
  - Enhanced absorption → local heating → preferential η increase
  - Overlap position shifts with Δt → timing-dependent pathway modification

Parameters:
  - fwidth = 0.035 c/a: keeps >95% of spectral content within bandgap
  - Pulse FWHM ≈ 9 time units (a/c)
  - Delay sweep: Δt ∈ {-20, -10, 0, +10, +20}
  - 20 refinement iterations per delay case
  - Control: single-source pulsed (no coincidence)
"""
import meep as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable
import matplotlib.gridspec as gridspec
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from hebbian_feedback import (
    get_hole_positions, build_geometry,
    compute_absorbed_power, compute_delta_T, update_fill_fractions,
    NX, NY, DEFAULT_EPS_IMAG, DRAIN_RATE, CONVERGENCE_THRESH,
    FLUID_EPS_REAL, THERMAL_DIFFUSION, ETA_SEED
)

# ── STDP-specific parameters ────────────────────────────────────
STDP_FWIDTH = 0.035          # Spectral width: >95% within bandgap
STDP_CUTOFF = 3.0            # Gaussian envelope cutoff (reduced for speed)
STDP_GAIN = 0.4              # Reduced gain for refinement (vs 0.8 formation)
N_STDP_ITERATIONS = 20       # Refinement iterations per delay case
DELAY_VALUES = [-20, -10, 0, 10, 20]  # Pulse timing delays (a/c)
SAMPLE_INTERVAL = 5.0        # Energy sampling interval (time units)
STDP_RESOLUTION = RESOLUTION_2D_FAST  # 20 px/a


def make_stdp_sources(delay, sx, sy):
    """Counter-propagating pulsed sources with timing delay Δt.

    Source A (left face): peaks at t = base_t0
    Source B (right face): peaks at t = base_t0 + delay
    """
    src_x_left = -sx / 2 + PML_THICKNESS + 0.5
    src_x_right = sx / 2 - PML_THICKNESS - 0.5

    base_t0 = STDP_CUTOFF / STDP_FWIDTH  # ~85.7 time units

    t0_A = base_t0
    t0_B = base_t0 + delay

    # Shift both if needed so neither starts before t=0
    min_t0 = min(t0_A, t0_B)
    margin = STDP_CUTOFF / STDP_FWIDTH
    if min_t0 < margin:
        shift = margin - min_t0
        t0_A += shift
        t0_B += shift

    sources = [
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=STDP_FWIDTH,
                              start_time=t0_A, cutoff=STDP_CUTOFF),
            component=mp.Hz,
            center=mp.Vector3(src_x_left, 0, 0),
            size=mp.Vector3(0, 1, 0)),
        mp.Source(
            mp.GaussianSource(frequency=FCEN, fwidth=STDP_FWIDTH,
                              start_time=t0_B, cutoff=STDP_CUTOFF),
            component=mp.Hz,
            center=mp.Vector3(src_x_right, 0, 0),
            size=mp.Vector3(0, 1, 0)),
    ]
    return sources


def make_control_source(sx, sy):
    """Single pulsed source (left only) — control with no coincidence."""
    src_x_left = -sx / 2 + PML_THICKNESS + 0.5
    base_t0 = STDP_CUTOFF / STDP_FWIDTH

    return [mp.Source(
        mp.GaussianSource(frequency=FCEN, fwidth=STDP_FWIDTH,
                          start_time=base_t0, cutoff=STDP_CUTOFF),
        component=mp.Hz,
        center=mp.Vector3(src_x_left, 0, 0),
        size=mp.Vector3(0, 1, 0))]


def run_stdp_iteration(hole_positions, fill_fractions, sources, sx, sy):
    """Run one pulsed FDTD and return time-integrated energy per hole."""
    geometry, _, _ = build_geometry(
        hole_positions, fill_fractions, DEFAULT_EPS_IMAG, NX, NY)

    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0),
        geometry=geometry, sources=sources,
        resolution=STDP_RESOLUTION,
        boundary_layers=[mp.PML(PML_THICKNESS)]
    )

    # Accumulate time-integrated electric energy at each hole
    accumulated = {key: 0.0 for key in hole_positions}
    hole_size = mp.Vector3(2 * HOLE_RADIUS, 2 * HOLE_RADIUS, 0)

    def accumulate(sim_arg):
        for key, (x, y) in hole_positions.items():
            e = sim_arg.electric_energy_in_box(
                center=mp.Vector3(x, y, 0), size=hole_size)
            accumulated[key] += max(e, 0.0)

    flux_x = sx / 2 - PML_THICKNESS - 0.5
    sim.run(
        mp.at_every(SAMPLE_INTERVAL, accumulate),
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz, mp.Vector3(flux_x, 0, 0), FIELD_DECAY_THRESHOLD)
    )

    sim.reset_meep()
    return accumulated


def compute_pathway_com(fill_fractions, hole_positions):
    """Fill-fraction-weighted center-of-mass along x."""
    total_eta = 0.0
    weighted_x = 0.0
    for key, eta in fill_fractions.items():
        if eta > 0.1:
            x, y = hole_positions[key]
            weighted_x += x * eta
            total_eta += eta
    return weighted_x / total_eta if total_eta > 0 else 0.0


def run_stdp(initial_ff, delay, hole_positions, control=False):
    """Run N STDP refinement iterations for one delay value."""
    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    fill_fractions = dict(initial_ff)
    initial_com = compute_pathway_com(fill_fractions, hole_positions)

    label = "control (single pulse)" if control else f"dt={delay:+d}"
    print(f"\n{'='*60}")
    print(f"STDP: {label}, initial COM_x = {initial_com:.3f}")
    print(f"{'='*60}")

    history = {"eta": [], "max_change": [], "total_eta": [], "com_x": []}
    t_start = time.time()

    for iteration in range(N_STDP_ITERATIONS):
        if control:
            sources = make_control_source(sx, sy)
        else:
            sources = make_stdp_sources(delay, sx, sy)

        energies = run_stdp_iteration(
            hole_positions, fill_fractions, sources, sx, sy)

        absorbed = compute_absorbed_power(
            energies, fill_fractions, DEFAULT_EPS_IMAG)
        delta_T = compute_delta_T(absorbed, hole_positions)
        fill_fractions, max_change = update_fill_fractions(
            fill_fractions, delta_T, STDP_GAIN, DRAIN_RATE)

        total_eta = sum(fill_fractions.values())
        com_x = compute_pathway_com(fill_fractions, hole_positions)
        n_active = sum(1 for e in fill_fractions.values() if e > 0.1)

        history["eta"].append(dict(fill_fractions))
        history["max_change"].append(max_change)
        history["total_eta"].append(total_eta)
        history["com_x"].append(com_x)

        elapsed = time.time() - t_start
        print(f"  iter {iteration+1:2d}/{N_STDP_ITERATIONS}: "
              f"total_eta={total_eta:6.2f}, "
              f"active={n_active}, "
              f"COM_x={com_x:+.3f}, "
              f"max_deta={max_change:.4f}, "
              f"t={elapsed:.0f}s")

        if iteration > 3 and max_change < CONVERGENCE_THRESH:
            print(f"  Converged at iteration {iteration+1}")
            break

    history["initial_com"] = initial_com
    history["final_eta"] = fill_fractions
    history["final_com"] = com_x
    history["delta_com"] = com_x - initial_com
    return history


# ── Plotting ─────────────────────────────────────────────────────

def plot_stdp_results(all_results, initial_ff, hole_positions, out_dir):
    """Main figure: differential fill maps + STDP learning window."""
    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 4, hspace=0.35, wspace=0.3,
                           height_ratios=[1, 0.9])

    # ── Row 0: initial map + Δη maps for Δt = -20, 0, +20 ──────
    norm_abs = Normalize(vmin=0, vmax=1)
    cmap_abs = plt.cm.YlOrRd

    # Panel (a): initial Hebbian state
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor("#e8e8e8")
    for (ix, iy), (x, y) in hole_positions.items():
        eta = initial_ff.get((ix, iy), 0.0)
        circle = plt.Circle((x, y), HOLE_RADIUS, color=cmap_abs(norm_abs(eta)),
                             ec="black", linewidth=0.2)
        ax.add_patch(circle)
    ax.set_xlim(-sx / 2 + PML_THICKNESS, sx / 2 - PML_THICKNESS)
    ax.set_ylim(-sy / 2 + PML_THICKNESS, sy / 2 - PML_THICKNESS)
    ax.set_aspect("equal")
    ax.set_title("(a) Initial Hebbian\npathway", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panels (b)-(d): Δη maps
    delay_show = [-20, 0, 20]
    panel_labels = ["(b)", "(c)", "(d)"]

    # Compute max |Δη| across all shown delays for consistent colorscale
    max_delta = 0.0
    for d in delay_show:
        for key in hole_positions:
            deta = all_results[d]["final_eta"].get(key, 0.0) - initial_ff.get(key, 0.0)
            max_delta = max(max_delta, abs(deta))
    max_delta = max(max_delta, 0.01)  # prevent zero range

    norm_diff = TwoSlopeNorm(vmin=-max_delta, vcenter=0, vmax=max_delta)
    cmap_diff = plt.cm.RdBu_r

    for col, (delay_val, plabel) in enumerate(zip(delay_show, panel_labels)):
        ax = fig.add_subplot(gs[0, col + 1])
        ax.set_facecolor("#f0f0f0")

        for (ix, iy), (x, y) in hole_positions.items():
            deta = (all_results[delay_val]["final_eta"].get((ix, iy), 0.0)
                    - initial_ff.get((ix, iy), 0.0))
            circle = plt.Circle((x, y), HOLE_RADIUS,
                                color=cmap_diff(norm_diff(deta)),
                                ec="black", linewidth=0.2)
            ax.add_patch(circle)

        ax.set_xlim(-sx / 2 + PML_THICKNESS, sx / 2 - PML_THICKNESS)
        ax.set_ylim(-sy / 2 + PML_THICKNESS, sy / 2 - PML_THICKNESS)
        ax.set_aspect("equal")
        sign = "+" if delay_val >= 0 else ""
        ax.set_title(f"{plabel} $\\Delta\\eta$, "
                     f"$\\Delta t = {sign}{delay_val}$", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Colorbars
    sm_abs = ScalarMappable(cmap=cmap_abs, norm=norm_abs)
    sm_abs.set_array([])
    cb1 = fig.colorbar(sm_abs, ax=fig.axes[0], shrink=0.7, pad=0.02)
    cb1.set_label("$\\eta$", fontsize=9)

    sm_diff = ScalarMappable(cmap=cmap_diff, norm=norm_diff)
    sm_diff.set_array([])
    cb2 = fig.colorbar(sm_diff, ax=fig.axes[1:4], shrink=0.7, pad=0.02)
    cb2.set_label("$\\Delta\\eta$", fontsize=9)

    # ── Row 1 left: STDP learning window ────────────────────────
    ax = fig.add_subplot(gs[1, :2])
    delays = DELAY_VALUES
    delta_coms = [all_results[d]["delta_com"] for d in delays]
    control_delta = all_results["control"]["delta_com"]

    ax.plot(delays, delta_coms, "ro-", markersize=8, linewidth=2,
            label="Paired pulses")
    ax.axhline(control_delta, color="gray", linestyle="--", linewidth=1.5,
               label=f"Control (single): $\\Delta$COM = {control_delta:.3f}")
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.axvline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("Pulse delay $\\Delta t$ (a/c)", fontsize=11)
    ax.set_ylabel("$\\Delta$COM$_x$ (a)", fontsize=11)
    ax.set_title("(e) STDP learning window", fontsize=11)
    ax.legend(fontsize=9)

    # Annotate quadrants
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.text(0.15, 0.92, "A leads B", transform=ax.transAxes,
            fontsize=8, color="gray", ha="left")
    ax.text(0.85, 0.08, "B leads A", transform=ax.transAxes,
            fontsize=8, color="gray", ha="right")

    # ── Row 1 right: COM evolution ──────────────────────────────
    ax = fig.add_subplot(gs[1, 2:])
    cmap_delay = plt.cm.coolwarm
    colors_d = cmap_delay(np.linspace(0, 1, len(DELAY_VALUES)))

    for i, delay_val in enumerate(DELAY_VALUES):
        h = all_results[delay_val]
        iters = range(1, len(h["com_x"]) + 1)
        ax.plot(iters, h["com_x"], "o-", color=colors_d[i],
                markersize=3, linewidth=1.5,
                label=f"$\\Delta t = {delay_val:+d}$")

    h_ctrl = all_results["control"]
    iters = range(1, len(h_ctrl["com_x"]) + 1)
    ax.plot(iters, h_ctrl["com_x"], "k--", markersize=3, linewidth=1,
            label="Control", alpha=0.7)

    ax.axhline(all_results["control"]["initial_com"], color="gray",
               linestyle=":", alpha=0.5)
    ax.set_xlabel("STDP iteration", fontsize=11)
    ax.set_ylabel("Pathway COM$_x$ (a)", fontsize=11)
    ax.set_title("(f) Center-of-mass evolution", fontsize=11)
    ax.legend(fontsize=8, ncol=2, loc="best")

    plt.suptitle("Spike-Timing-Dependent Plasticity in Optofluidic "
                 "Photonic Crystal", fontsize=13, fontweight="bold")
    plt.savefig(os.path.join(out_dir, "stdp_results.png"), dpi=300)
    plt.savefig(os.path.join(out_dir, "stdp_results.pdf"))
    plt.close()


# ── Main ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    out_dir = "../../results/figures"
    data_dir = "../../results/data"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    hole_positions = get_hole_positions(NX, NY)

    # ── Load pre-formed Hebbian pathway ─────────────────────────
    hdata = np.load(os.path.join(data_dir, "hebbian_feedback.npz"),
                    allow_pickle=True)
    hole_keys = sorted(hole_positions.keys())

    eta_arr = hdata["single_A_final_eta"]
    initial_ff = {}
    for i, key in enumerate(hole_keys):
        initial_ff[key] = float(eta_arr[i])

    n_initial_active = sum(1 for e in initial_ff.values() if e > 0.1)
    total_initial = sum(initial_ff.values())
    print(f"Loaded Hebbian single_A: {n_initial_active} active holes, "
          f"sum_eta = {total_initial:.2f}")

    # ── Run STDP ────────────────────────────────────────────────
    pulse_fwhm = 1.0 / (np.pi * STDP_FWIDTH)
    print(f"\n{'='*60}")
    print("SPIKE-TIMING-DEPENDENT PLASTICITY SIMULATION")
    print(f"{'='*60}")
    print(f"  fwidth      = {STDP_FWIDTH} c/a")
    print(f"  Pulse FWHM  ~ {pulse_fwhm:.1f} time units (a/c)")
    print(f"  Delays      = {DELAY_VALUES}")
    print(f"  Iterations  = {N_STDP_ITERATIONS}")
    print(f"  STDP gain   = {STDP_GAIN}")
    print(f"  Crystal     = {NX}x{NY}, res = {STDP_RESOLUTION}")

    all_results = {}

    # Control: single source, no coincidence
    control_history = run_stdp(initial_ff, 0, hole_positions, control=True)
    all_results["control"] = control_history

    # Delay sweep
    for delay in DELAY_VALUES:
        history = run_stdp(initial_ff, delay, hole_positions)
        all_results[delay] = history

    # ── Plot ────────────────────────────────────────────────────
    plot_stdp_results(all_results, initial_ff, hole_positions, out_dir)

    # ── Save data ───────────────────────────────────────────────
    save_data = {
        "delay_values": np.array(DELAY_VALUES),
        "stdp_fwidth": STDP_FWIDTH,
        "stdp_gain": STDP_GAIN,
        "n_iterations": N_STDP_ITERATIONS,
    }

    for delay_val in DELAY_VALUES:
        h = all_results[delay_val]
        tag = f"dt_p{delay_val}" if delay_val >= 0 else f"dt_m{abs(delay_val)}"
        save_data[f"{tag}_com_x"] = np.array(h["com_x"])
        save_data[f"{tag}_total_eta"] = np.array(h["total_eta"])
        save_data[f"{tag}_max_change"] = np.array(h["max_change"])
        save_data[f"{tag}_delta_com"] = h["delta_com"]
        save_data[f"{tag}_final_eta"] = np.array([
            h["final_eta"].get(k, 0.0) for k in hole_keys])

    h = all_results["control"]
    save_data["control_com_x"] = np.array(h["com_x"])
    save_data["control_total_eta"] = np.array(h["total_eta"])
    save_data["control_delta_com"] = h["delta_com"]
    save_data["control_final_eta"] = np.array([
        h["final_eta"].get(k, 0.0) for k in hole_keys])

    save_data["stdp_delta_coms"] = np.array([
        all_results[d]["delta_com"] for d in DELAY_VALUES])
    save_data["initial_eta"] = np.array([
        initial_ff.get(k, 0.0) for k in hole_keys])

    np.savez(os.path.join(data_dir, "stdp_results.npz"), **save_data)

    # ── Summary ─────────────────────────────────────────────────
    print("\n\n" + "=" * 60)
    print("STDP SIMULATION SUMMARY")
    print("=" * 60)
    init_com = all_results["control"]["initial_com"]
    print(f"  Initial COM_x       = {init_com:.3f}")
    print(f"  Control delta_COM   = {all_results['control']['delta_com']:.4f}")
    print()
    for delay_val in DELAY_VALUES:
        h = all_results[delay_val]
        n_act = sum(1 for e in h["final_eta"].values() if e > 0.1)
        print(f"  dt={delay_val:+3d}: delta_COM = {h['delta_com']:+.4f}, "
              f"sum_eta = {sum(h['final_eta'].values()):.2f}, "
              f"active = {n_act}")

    print("\nSTDP simulation complete.")
