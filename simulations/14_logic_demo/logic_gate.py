"""
NEUROMORPHIC LOGIC DEMONSTRATION

Implement configurable logic operations (AND-like, OR-like) using
infiltration topology to route signals from two input ports to one
output port.

Layout:
  - Input A: left side, y = 0 (horizontal)
  - Input B: top side, x = 0 (vertical)
  - Output: right side, y = 0

Infiltration configurations:
  1. "pass_A": straight horizontal path only → output responds to A only
  2. "pass_B": L-bend from top to right → output responds to B only
  3. "OR_gate": both paths infiltrated → output responds to A OR B
  4. "AND_gate": paths meet at junction → enhanced output when both present
  5. "blocked": no infiltration → no output regardless of input

For each topology, we run 3 sub-simulations:
  (a) Only source A active
  (b) Only source B active
  (c) Both sources active

This produces a truth table showing how infiltration topology determines
the logical relationship between inputs and output.
"""
import meep as mp
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config.params import *
from utils.geometry import make_photonic_crystal_2d

# Gate configurations — infiltration patterns
GATE_CONFIGS = {
    "pass_A": {
        "description": "Pass A only (horizontal path)",
        "holes": [(i, 0) for i in range(-7, 8)],
    },
    "pass_B": {
        "description": "Pass B only (L-bend from top to right)",
        "holes": [(0, i) for i in range(1, 7)] +
                 [(i, 0) for i in range(0, 8)],
    },
    "OR_gate": {
        "description": "OR: both input paths to output",
        "holes": [(i, 0) for i in range(-7, 8)] +         # A path
                 [(0, i) for i in range(1, 7)],             # B path
    },
    "AND_gate": {
        "description": "AND: converging paths enhance at junction",
        "holes": [(i, 0) for i in range(-4, 8)] +          # A path (shorter)
                 [(0, i) for i in range(1, 5)] +            # B path (shorter)
                 [(-1, 1), (-1, 2), (1, 1), (1, 2)],       # junction widening
    },
    "blocked": {
        "description": "Blocked: no infiltration",
        "holes": [],
    },
}

# Input configurations
INPUT_CONFIGS = {
    "none": {"A": False, "B": False},
    "A_only": {"A": True, "B": False},
    "B_only": {"A": False, "B": True},
    "both": {"A": True, "B": True},
}


def run_logic_sim(gate_name, gate_config, input_config,
                  resolution=RESOLUTION_2D_FAST):
    """Run a single logic gate simulation."""
    nx, ny = NX_PERIODS, NY_PERIODS
    geometry, sx, sy = make_photonic_crystal_2d(
        nx=nx, ny=ny,
        infiltrated_holes=gate_config["holes"],
    )

    cell = mp.Vector3(sx, sy, 0)
    pml = [mp.PML(PML_THICKNESS)]

    sources = []

    # Source A: left side, horizontal
    if input_config["A"]:
        src_x_a = -sx / 2 + PML_THICKNESS + 0.5
        sources.append(
            mp.Source(
                mp.GaussianSource(frequency=FCEN, fwidth=DF),
                component=mp.Hz,
                center=mp.Vector3(src_x_a, 0, 0),
                size=mp.Vector3(0, 1, 0),
            )
        )

    # Source B: top side, vertical
    if input_config["B"]:
        src_y_b = sy / 2 - PML_THICKNESS - 0.5
        sources.append(
            mp.Source(
                mp.GaussianSource(frequency=FCEN, fwidth=DF),
                component=mp.Hz,
                center=mp.Vector3(0, src_y_b, 0),
                size=mp.Vector3(1, 0, 0),
            )
        )

    if not sources:
        # No input — return zero flux
        return 0.0

    sim = mp.Simulation(
        cell_size=cell,
        geometry=geometry,
        sources=sources,
        resolution=resolution,
        boundary_layers=pml,
    )

    # Output monitor: right side
    out_x = sx / 2 - PML_THICKNESS - 0.5
    flux_out = sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(
            center=mp.Vector3(out_x, 0, 0),
            size=mp.Vector3(0, 2, 0),
        ),
    )

    sim.run(
        until_after_sources=mp.stop_when_fields_decayed(
            DECAY_DT, mp.Hz, mp.Vector3(out_x, 0, 0),
            FIELD_DECAY_THRESHOLD
        ),
    )

    freqs = np.array(mp.get_flux_freqs(flux_out))
    flux = np.array(mp.get_fluxes(flux_out))

    # Integrate in bandgap
    mask = (freqs > 0.22) & (freqs < 0.28)
    integrated = np.sum(flux[mask])

    sim.reset_meep()
    return integrated


if __name__ == "__main__":
    # Truth table: for each gate config, run all input combinations
    truth_tables = {}

    for gate_name, gate_config in GATE_CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"Gate: {gate_name} — {gate_config['description']}")
        print(f"{'='*60}")

        truth_tables[gate_name] = {}
        for input_name, input_config in INPUT_CONFIGS.items():
            print(f"  Input: {input_name} (A={input_config['A']}, "
                  f"B={input_config['B']})...", end=" ")
            flux = run_logic_sim(gate_name, gate_config, input_config)
            truth_tables[gate_name][input_name] = flux
            print(f"Output flux = {flux:.6f}")

    # Print truth tables
    print("\n\n" + "="*70)
    print("TRUTH TABLES — Integrated Bandgap Flux at Output Port")
    print("="*70)
    print(f"{'Gate':<12} {'(0,0)':<12} {'(A,0)':<12} {'(0,B)':<12} {'(A,B)':<12}")
    print("-"*60)
    for gate_name in GATE_CONFIGS:
        tt = truth_tables[gate_name]
        print(f"{gate_name:<12} "
              f"{tt['none']:<12.6f} "
              f"{tt['A_only']:<12.6f} "
              f"{tt['B_only']:<12.6f} "
              f"{tt['both']:<12.6f}")

    # Normalize to maximum output across all configs
    all_vals = [v for tt in truth_tables.values() for v in tt.values()]
    max_val = max(all_vals) if max(all_vals) > 0 else 1.0

    print(f"\nNormalized (max = {max_val:.6f}):")
    print(f"{'Gate':<12} {'(0,0)':<12} {'(A,0)':<12} {'(0,B)':<12} {'(A,B)':<12}")
    print("-"*60)
    for gate_name in GATE_CONFIGS:
        tt = truth_tables[gate_name]
        print(f"{gate_name:<12} "
              f"{tt['none']/max_val:<12.3f} "
              f"{tt['A_only']/max_val:<12.3f} "
              f"{tt['B_only']/max_val:<12.3f} "
              f"{tt['both']/max_val:<12.3f}")

    # Plot truth table as heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Heatmap
    gate_names = list(GATE_CONFIGS.keys())
    input_names = list(INPUT_CONFIGS.keys())
    data_matrix = np.array([
        [truth_tables[g][i] / max_val for i in input_names]
        for g in gate_names
    ])

    ax = axes[0]
    im = ax.imshow(data_matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(input_names)))
    ax.set_xticklabels(["(0,0)", "(A,0)", "(0,B)", "(A,B)"])
    ax.set_yticks(range(len(gate_names)))
    ax.set_yticklabels([GATE_CONFIGS[g]["description"] for g in gate_names],
                       fontsize=8)
    ax.set_xlabel("Input State")
    ax.set_title("(a) Normalized Output Flux")
    plt.colorbar(im, ax=ax, label="Normalized output")

    # Annotate cells
    for i in range(len(gate_names)):
        for j in range(len(input_names)):
            ax.text(j, i, f"{data_matrix[i, j]:.2f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if data_matrix[i, j] > 0.5 else "black")

    # Bar chart comparing gate behaviors
    ax = axes[1]
    x = np.arange(len(gate_names))
    width = 0.2
    for idx, (inp_name, label) in enumerate([
        ("A_only", "A only"), ("B_only", "B only"), ("both", "A + B")
    ]):
        vals = [truth_tables[g][inp_name] / max_val for g in gate_names]
        ax.bar(x + (idx - 1) * width, vals, width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_", "\n") for g in gate_names], fontsize=8)
    ax.set_ylabel("Normalized Output Flux")
    ax.set_title("(b) Gate Response to Different Inputs")
    ax.legend()

    plt.suptitle("Neuromorphic Logic via Optofluidic Structural Reconfiguration",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("../../results/figures/logic_gate_demo.png", dpi=300)
    plt.savefig("../../results/figures/logic_gate_demo.pdf")

    # Save data
    np.savez(
        "../../results/data/logic_gate.npz",
        gate_names=np.array(gate_names),
        input_names=np.array(input_names),
        truth_table=data_matrix,
        raw_flux={g: truth_tables[g] for g in gate_names},
    )

    print("\nLogic gate demonstration complete.")
