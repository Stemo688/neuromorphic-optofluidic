"""
OPTOTHERMAL HEBBIAN FEEDBACK — Self-Organized Pathway Formation

Split-timescale iterative loop:
1. Run MEEP CW → extract steady-state |E|² at each hole
2. Compute absorbed power: P_abs = ω · Im(ε_fluid) · ∫|E|² dA
3. Estimate local ΔT from analytical thermal model
4. Update fill fraction via Marangoni-driven rule
5. Map fill fraction → dielectric via effective medium
6. Repeat until convergence

Three scenarios:
  - single_A: one source from the left
  - dual_AB: source A (left) + source B (top)
  - competing: sources from opposite sides
"""
import meep as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *

# ── Hebbian-specific parameters ──────────────────────────────────
FLUID_EPS_REAL = FLUID_EPSILON       # CS₂ real part
FLUID_EPS_IMAG_VALUES = [0.01, 0.05, 0.1]  # absorbing-dye sweep
DEFAULT_EPS_IMAG = 0.05              # default for scenario runs
FEEDBACK_GAIN = 0.8                  # γ — fill rate per normalized ΔT
DRAIN_RATE = 0.05                    # passive drain rate for inactive holes
N_ITERATIONS = 40                    # feedback iterations
CW_RUNTIME = 300                     # time units per CW solve
CONVERGENCE_THRESH = 0.003           # stop when max|Δη| < this
RESOLUTION = RESOLUTION_2D_FAST      # 20 px/a for speed
ETA_SEED = 0.01                      # min effective η for absorption (thermal diffusion proxy)
THERMAL_DIFFUSION = 0.15             # fraction of ΔT that diffuses to nearest neighbors

# Reduced crystal for speed
NX = 16
NY = 11


def get_hole_positions(nx, ny):
    """Return dict {(ix,iy): (x_center, y_center)} for all holes."""
    positions = {}
    for ix in range(-nx // 2, nx // 2 + 1):
        for iy in range(-ny // 2, ny // 2 + 1):
            x = ix * LATTICE_CONSTANT
            y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
            if iy % 2 != 0:
                x += 0.5 * LATTICE_CONSTANT
            positions[(ix, iy)] = (x, y)
    return positions


def build_geometry(hole_positions, fill_fractions, eps_imag, nx, ny):
    """Build MEEP geometry with per-hole fill fractions."""
    sx = nx * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = ny * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

    geometry = [
        mp.Block(size=mp.Vector3(sx, sy, mp.inf),
                 center=mp.Vector3(0, 0),
                 material=mp.Medium(epsilon=SI_EPSILON))
    ]

    omega = 2 * np.pi * FCEN

    for (ix, iy), (x, y) in hole_positions.items():
        eta = fill_fractions.get((ix, iy), 0.0)
        # Effective medium: linear mixing
        eps_eff = (1.0 - eta) * AIR_EPSILON + eta * FLUID_EPS_REAL
        # D_conductivity for absorption: Im(ε) = D_conductivity / ω
        sigma_D = eta * eps_imag * omega

        if sigma_D > 0:
            mat = mp.Medium(epsilon=eps_eff, D_conductivity=sigma_D)
        else:
            mat = mp.Medium(epsilon=eps_eff)

        geometry.append(
            mp.Cylinder(radius=HOLE_RADIUS, height=mp.inf,
                        center=mp.Vector3(x, y, 0), material=mat)
        )

    return geometry, sx, sy


def make_sources(scenario, sx, sy):
    """Create source list for a given scenario."""
    src_x_left = -sx / 2 + PML_THICKNESS + 0.5
    src_x_right = sx / 2 - PML_THICKNESS - 0.5
    src_y_top = sy / 2 - PML_THICKNESS - 0.5

    freq_src = mp.ContinuousSource(frequency=FCEN)

    if scenario == "single_A":
        return [mp.Source(freq_src, component=mp.Hz,
                          center=mp.Vector3(src_x_left, 0, 0),
                          size=mp.Vector3(0, 1, 0))]

    elif scenario == "dual_AB":
        return [
            mp.Source(freq_src, component=mp.Hz,
                      center=mp.Vector3(src_x_left, 0, 0),
                      size=mp.Vector3(0, 1, 0)),
            mp.Source(freq_src, component=mp.Hz,
                      center=mp.Vector3(0, src_y_top, 0),
                      size=mp.Vector3(1, 0, 0)),
        ]

    elif scenario == "competing":
        return [
            mp.Source(freq_src, component=mp.Hz,
                      center=mp.Vector3(src_x_left, 0, 0),
                      size=mp.Vector3(0, 1, 0)),
            mp.Source(freq_src, component=mp.Hz,
                      center=mp.Vector3(src_x_right, 0, 0),
                      size=mp.Vector3(0, 1, 0)),
        ]

    raise ValueError(f"Unknown scenario: {scenario}")


def extract_field_energy(sim, hole_positions):
    """Extract |E|² integrated over each hole using electric_energy_in_box."""
    energies = {}
    hole_size = mp.Vector3(2 * HOLE_RADIUS, 2 * HOLE_RADIUS, 0)
    for (ix, iy), (x, y) in hole_positions.items():
        center = mp.Vector3(x, y, 0)
        e_energy = sim.electric_energy_in_box(center=center, size=hole_size)
        energies[(ix, iy)] = max(e_energy, 0.0)
    return energies


def compute_absorbed_power(energies, fill_fractions, eps_imag):
    """P_abs(i) = ω · max(η, η_seed) · Im(ε) · (2·E_energy / ε_eff).
    The η_seed floor models thermal diffusion from neighboring hot fluid,
    allowing pathway extension beyond initially-seeded holes."""
    omega = 2 * np.pi * FCEN
    absorbed = {}
    for key, energy in energies.items():
        eta = fill_fractions.get(key, 0.0)
        eta_eff = max(eta, ETA_SEED)  # seed allows new holes to start filling
        eps_eff = (1.0 - eta) * AIR_EPSILON + eta * FLUID_EPS_REAL
        # electric_energy_in_box = 0.5 * eps * |E|^2 integrated
        # So |E|^2 integrated ≈ 2 * energy / eps_eff
        e_sq_int = 2.0 * energy / max(eps_eff, 0.1)
        absorbed[key] = omega * eta_eff * eps_imag * e_sq_int
    return absorbed


def _get_neighbors(key, hole_positions):
    """Return list of nearest-neighbor hole keys (triangular lattice)."""
    ix, iy = key
    # Six neighbors in triangular lattice
    if iy % 2 == 0:
        candidates = [(ix-1, iy), (ix+1, iy),
                       (ix, iy-1), (ix, iy+1),
                       (ix-1, iy-1), (ix-1, iy+1)]
    else:
        candidates = [(ix-1, iy), (ix+1, iy),
                       (ix, iy-1), (ix, iy+1),
                       (ix+1, iy-1), (ix+1, iy+1)]
    return [c for c in candidates if c in hole_positions]


def compute_delta_T(absorbed_powers, hole_positions):
    """Normalized ΔT with thermal diffusion to nearest neighbors."""
    p_max = max(absorbed_powers.values()) if absorbed_powers else 1e-20
    p_max = max(p_max, 1e-20)
    # Normalize to max=1
    delta_T = {}
    for key, p_abs in absorbed_powers.items():
        delta_T[key] = p_abs / p_max

    # Thermal diffusion: each hole gets a fraction of neighbor ΔT
    delta_T_diffused = {}
    for key in delta_T:
        base = delta_T[key]
        neighbors = _get_neighbors(key, hole_positions)
        neighbor_avg = np.mean([delta_T.get(n, 0.0) for n in neighbors]) if neighbors else 0.0
        delta_T_diffused[key] = base + THERMAL_DIFFUSION * neighbor_avg

    # Re-normalize after diffusion
    d_max = max(delta_T_diffused.values()) if delta_T_diffused else 1e-20
    d_max = max(d_max, 1e-20)
    for key in delta_T_diffused:
        delta_T_diffused[key] /= d_max

    return delta_T_diffused


def update_fill_fractions(fill_fractions, delta_T, gamma, drain_rate, dt=1.0):
    """Marangoni-driven fill dynamics:
       dη/dt = γ · ΔT · (1 - η) - drain_rate · η · (1 / (1 + ΔT/ΔT_thresh))
    Holes with high ΔT fill; holes with low ΔT drain."""
    new_eta = {}
    # Threshold for "active" — median of nonzero ΔTs
    dt_values = [v for v in delta_T.values() if v > 0]
    dt_thresh = np.median(dt_values) if dt_values else 1e-20

    max_change = 0.0
    for key, eta in fill_fractions.items():
        dT = delta_T.get(key, 0.0)
        # Fill term: proportional to local heating
        fill_rate = gamma * dT * (1.0 - eta)
        # Drain term: inactive holes lose fluid
        drain_term = drain_rate * eta / (1.0 + dT / dt_thresh)
        d_eta = (fill_rate - drain_term) * dt
        new_val = np.clip(eta + d_eta, 0.0, 1.0)
        max_change = max(max_change, abs(new_val - eta))
        new_eta[key] = new_val

    return new_eta, max_change


def run_hebbian(scenario, eps_imag=DEFAULT_EPS_IMAG, gamma=FEEDBACK_GAIN,
                n_iter=N_ITERATIONS):
    """Run the full Hebbian feedback loop for one scenario."""
    hole_positions = get_hole_positions(NX, NY)
    n_holes = len(hole_positions)

    # Initialize: all holes empty
    fill_fractions = {key: 0.0 for key in hole_positions}

    # History tracking
    history = {
        "eta": [],
        "max_change": [],
        "total_eta": [],
        "mean_absorbed": [],
    }

    print(f"\n{'='*60}")
    print(f"Hebbian feedback: {scenario}, Im(ε)={eps_imag}, γ={gamma}")
    print(f"Crystal: {NX}x{NY}, {n_holes} holes, res={RESOLUTION}")
    print(f"{'='*60}")

    t_start = time.time()

    for iteration in range(n_iter):
        # 1. Build geometry
        geometry, sx, sy = build_geometry(
            hole_positions, fill_fractions, eps_imag, NX, NY)

        # 2. Create sources
        sources = make_sources(scenario, sx, sy)

        # 3. Run CW simulation
        sim = mp.Simulation(
            cell_size=mp.Vector3(sx, sy, 0),
            geometry=geometry,
            sources=sources,
            resolution=RESOLUTION,
            boundary_layers=[mp.PML(PML_THICKNESS)],
        )

        # Add output flux monitor (small df for CW measurement)
        flux_x = sx / 2 - PML_THICKNESS - 0.5
        flux_mon = sim.add_flux(FCEN, DF * 0.1, 1,
                                mp.FluxRegion(center=mp.Vector3(flux_x, 0, 0),
                                              size=mp.Vector3(0, 2, 0)))

        sim.run(until=CW_RUNTIME)

        # 4. Extract field energy at each hole
        energies = extract_field_energy(sim, hole_positions)

        # 5. Compute absorbed power (ETA_SEED floor allows seeding of empty holes)
        absorbed = compute_absorbed_power(energies, fill_fractions, eps_imag)

        # 6. Compute ΔT with thermal diffusion
        delta_T = compute_delta_T(absorbed, hole_positions)

        # 7. Update fill fractions
        fill_fractions, max_change = update_fill_fractions(
            fill_fractions, delta_T, gamma, DRAIN_RATE)

        # 8. Record history
        total_eta = sum(fill_fractions.values())
        mean_abs = np.mean(list(absorbed.values()))
        history["eta"].append(dict(fill_fractions))
        history["max_change"].append(max_change)
        history["total_eta"].append(total_eta)
        history["mean_absorbed"].append(mean_abs)

        # Get flux
        flux_val = mp.get_fluxes(flux_mon)[0]

        elapsed = time.time() - t_start
        n_active = sum(1 for e in fill_fractions.values() if e > 0.1)
        print(f"  iter {iteration+1:2d}/{n_iter}: "
              f"total_η={total_eta:6.2f}/{n_holes}, "
              f"active={n_active}, "
              f"max_Δη={max_change:.4f}, "
              f"flux={flux_val:.6f}, "
              f"t={elapsed:.0f}s")

        sim.reset_meep()

        # Check convergence
        if iteration > 3 and max_change < CONVERGENCE_THRESH:
            print(f"  Converged at iteration {iteration+1}")
            break

    history["hole_positions"] = hole_positions
    history["final_eta"] = fill_fractions
    return history


def plot_fill_map(hole_positions, fill_fractions, title, filename, sx, sy):
    """Plot the crystal with fill fractions as colored circles."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Background
    ax.set_facecolor("#e8e8e8")

    norm = Normalize(vmin=0, vmax=1)
    cmap = plt.cm.YlOrRd

    for (ix, iy), (x, y) in hole_positions.items():
        eta = fill_fractions.get((ix, iy), 0.0)
        color = cmap(norm(eta))
        circle = plt.Circle((x, y), HOLE_RADIUS, color=color,
                             ec="black", linewidth=0.3)
        ax.add_patch(circle)

    ax.set_xlim(-sx / 2 + PML_THICKNESS, sx / 2 - PML_THICKNESS)
    ax.set_ylim(-sy / 2 + PML_THICKNESS, sy / 2 - PML_THICKNESS)
    ax.set_aspect("equal")
    ax.set_xlabel("x (a)")
    ax.set_ylabel("y (a)")
    ax.set_title(title)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Fill fraction η")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()


def plot_evolution(history, scenario, eps_imag, out_dir):
    """Plot fill-fraction evolution and convergence."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    n_iter = len(history["max_change"])
    iters = range(1, n_iter + 1)

    # Panel a: total fill fraction
    ax = axes[0]
    ax.plot(iters, history["total_eta"], "b-o", markersize=4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Total fill fraction (Ση)")
    ax.set_title("(a) Pathway growth")

    # Panel b: convergence
    ax = axes[1]
    ax.semilogy(iters, history["max_change"], "r-o", markersize=4)
    ax.axhline(CONVERGENCE_THRESH, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("max |Δη|")
    ax.set_title("(b) Convergence")

    # Panel c: fill fraction histogram at final state
    ax = axes[2]
    final_eta = list(history["final_eta"].values())
    ax.hist(final_eta, bins=30, color="steelblue", edgecolor="black")
    ax.set_xlabel("Fill fraction η")
    ax.set_ylabel("Number of holes")
    ax.set_title("(c) Final η distribution")

    n_filled = sum(1 for e in final_eta if e > 0.5)
    n_total = len(final_eta)
    ax.text(0.95, 0.95, f"{n_filled}/{n_total} holes\n>50% filled",
            transform=ax.transAxes, ha="right", va="top", fontsize=9)

    plt.suptitle(f"Hebbian Feedback: {scenario} (Im(ε)={eps_imag})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"hebbian_evolution_{scenario}.png"),
                dpi=200)
    plt.savefig(os.path.join(out_dir, f"hebbian_evolution_{scenario}.pdf"))
    plt.close()


def plot_timelapse(history, scenario, eps_imag, out_dir, sx, sy):
    """Time-lapse of fill-fraction maps at key iterations."""
    eta_list = history["eta"]
    n_iter = len(eta_list)
    # Pick 6 snapshots: iter 1, and 5 evenly spaced
    indices = [0] + [int(i * (n_iter - 1) / 4) for i in range(1, 5)]
    indices = sorted(set(indices))

    fig, axes = plt.subplots(1, len(indices), figsize=(4 * len(indices), 4))
    if len(indices) == 1:
        axes = [axes]

    hole_positions = history["hole_positions"]
    norm = Normalize(vmin=0, vmax=1)
    cmap = plt.cm.YlOrRd

    for ax_idx, it_idx in enumerate(indices):
        ax = axes[ax_idx]
        eta_map = eta_list[it_idx]

        ax.set_facecolor("#e8e8e8")
        for (ix, iy), (x, y) in hole_positions.items():
            eta = eta_map.get((ix, iy), 0.0)
            color = cmap(norm(eta))
            circle = plt.Circle((x, y), HOLE_RADIUS, color=color,
                                ec="black", linewidth=0.2)
            ax.add_patch(circle)

        ax.set_xlim(-sx / 2 + PML_THICKNESS, sx / 2 - PML_THICKNESS)
        ax.set_ylim(-sy / 2 + PML_THICKNESS, sy / 2 - PML_THICKNESS)
        ax.set_aspect("equal")
        ax.set_title(f"Iter {it_idx + 1}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=axes, label="Fill fraction η", shrink=0.8)
    plt.suptitle(f"Self-Organized Pathway Formation: {scenario}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"hebbian_timelapse_{scenario}.png"),
                dpi=200)
    plt.savefig(os.path.join(out_dir, f"hebbian_timelapse_{scenario}.pdf"))
    plt.close()


def run_absorption_tradeoff(scenario="single_A"):
    """Sweep Im(ε) to map the absorption-loss tradeoff."""
    results = {}
    for eps_imag in FLUID_EPS_IMAG_VALUES:
        print(f"\n--- Absorption sweep: Im(ε) = {eps_imag} ---")
        history = run_hebbian(scenario, eps_imag=eps_imag,
                              gamma=FEEDBACK_GAIN, n_iter=N_ITERATIONS)
        final_eta = history["final_eta"]
        n_filled = sum(1 for e in final_eta.values() if e > 0.5)
        total_eta = sum(final_eta.values())
        results[eps_imag] = {
            "n_filled": n_filled,
            "total_eta": total_eta,
            "history": history,
        }
    return results


if __name__ == "__main__":
    out_dir = "../../results/figures"
    data_dir = "../../results/data"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # ── Run three scenarios ──────────────────────────────────────
    all_histories = {}
    for scenario in ["single_A", "dual_AB", "competing"]:
        history = run_hebbian(scenario, eps_imag=DEFAULT_EPS_IMAG)
        all_histories[scenario] = history

        # Compute sx, sy for plotting
        sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
        sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2

        # Plot final fill map
        plot_fill_map(
            history["hole_positions"], history["final_eta"],
            f"Self-Organized Pathways: {scenario} (Im(ε)={DEFAULT_EPS_IMAG})",
            os.path.join(out_dir, f"hebbian_final_{scenario}.png"),
            sx, sy)

        # Plot evolution
        plot_evolution(history, scenario, DEFAULT_EPS_IMAG, out_dir)

        # Plot timelapse
        plot_timelapse(history, scenario, DEFAULT_EPS_IMAG, out_dir, sx, sy)

    # ── Combined figure for paper ────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    sx = NX * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = NY * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
    norm = Normalize(vmin=0, vmax=1)
    cmap = plt.cm.YlOrRd

    for col, scenario in enumerate(["single_A", "dual_AB", "competing"]):
        history = all_histories[scenario]

        # Top row: final fill maps
        ax = axes[0, col]
        ax.set_facecolor("#e8e8e8")
        for (ix, iy), (x, y) in history["hole_positions"].items():
            eta = history["final_eta"].get((ix, iy), 0.0)
            color = cmap(norm(eta))
            circle = plt.Circle((x, y), HOLE_RADIUS, color=color,
                                ec="black", linewidth=0.2)
            ax.add_patch(circle)
        ax.set_xlim(-sx / 2 + PML_THICKNESS, sx / 2 - PML_THICKNESS)
        ax.set_ylim(-sy / 2 + PML_THICKNESS, sy / 2 - PML_THICKNESS)
        ax.set_aspect("equal")
        labels = {"single_A": "(a) Single input",
                  "dual_AB": "(b) Dual inputs",
                  "competing": "(c) Competing inputs"}
        ax.set_title(labels[scenario], fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])

        # Bottom row: convergence
        ax = axes[1, col]
        iters = range(1, len(history["total_eta"]) + 1)
        ax.plot(iters, history["total_eta"], "b-o", markersize=3, label="Ση")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Total fill fraction")
        n_filled = sum(1 for e in history["final_eta"].values() if e > 0.5)
        ax.set_title(f"{n_filled} holes >50% filled", fontsize=10)

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=axes[0, :].tolist(), label="Fill fraction η",
                 shrink=0.6, pad=0.02)

    plt.suptitle("Self-Organized Pathway Formation via Optothermal Feedback",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "hebbian_combined.png"), dpi=300)
    plt.savefig(os.path.join(out_dir, "hebbian_combined.pdf"))
    plt.close()

    # ── Absorption-loss tradeoff ─────────────────────────────────
    print("\n\n" + "=" * 60)
    print("ABSORPTION-LOSS TRADEOFF SWEEP")
    print("=" * 60)
    tradeoff = run_absorption_tradeoff("single_A")

    fig, ax = plt.subplots(figsize=(8, 5))
    eps_vals = sorted(tradeoff.keys())
    n_filled_vals = [tradeoff[e]["n_filled"] for e in eps_vals]
    total_eta_vals = [tradeoff[e]["total_eta"] for e in eps_vals]

    ax.bar([str(e) for e in eps_vals], n_filled_vals, color="steelblue")
    ax.set_xlabel("Im(ε) of doped fluid")
    ax.set_ylabel("Holes >50% filled")
    ax.set_title("Absorption-Loss Tradeoff: Pathway Formation vs. Optical Loss")
    for i, (e, n) in enumerate(zip(eps_vals, n_filled_vals)):
        ax.text(i, n + 0.5, f"Ση={total_eta_vals[i]:.1f}", ha="center",
                fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "hebbian_tradeoff.png"), dpi=200)
    plt.savefig(os.path.join(out_dir, "hebbian_tradeoff.pdf"))
    plt.close()

    # ── Save data ────────────────────────────────────────────────
    save_data = {}
    for scenario, history in all_histories.items():
        eta_final = np.array([history["final_eta"].get(k, 0.0)
                              for k in sorted(history["hole_positions"].keys())])
        save_data[f"{scenario}_final_eta"] = eta_final
        save_data[f"{scenario}_total_eta_history"] = np.array(
            history["total_eta"])
        save_data[f"{scenario}_max_change_history"] = np.array(
            history["max_change"])

    save_data["hole_keys"] = np.array(
        sorted(all_histories["single_A"]["hole_positions"].keys()))
    save_data["eps_imag"] = DEFAULT_EPS_IMAG
    save_data["gamma"] = FEEDBACK_GAIN
    save_data["n_iterations"] = N_ITERATIONS
    save_data["tradeoff_eps_vals"] = np.array(eps_vals)
    save_data["tradeoff_n_filled"] = np.array(n_filled_vals)
    save_data["tradeoff_total_eta"] = np.array(total_eta_vals)

    np.savez(os.path.join(data_dir, "hebbian_feedback.npz"), **save_data)

    print("\n\nHebbian feedback simulations complete.")
