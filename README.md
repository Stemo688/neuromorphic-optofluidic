# Self-Organized Optical Pathways in Optofluidic Photonic Crystals

FDTD simulation study of optofluidic reconfiguration in two-dimensional silicon photonic crystal waveguides, exploring structural plasticity via selective fluid infiltration.

## Overview

This repository contains the simulation code and analysis scripts for investigating:

- **Band structure** of triangular-lattice photonic crystals (Si, r/a = 0.3) with and without fluid infiltration
- **Waveguide creation** via line infiltration with CS2 (n = 1.52), including line-length and fluid-index sweeps
- **Decoupling** of bandgap narrowing vs. defect-mode weakening using MPB eigenmode analysis
- **Signal rerouting** and configurable input-output mappings via infiltration topology
- **3D membrane validation** (h/a = 0.55)
- **Hebbian feedback** -- self-organized pathway formation via optothermal feedback
- **Plasticity experiments** -- pulsed STDP (null result), phase-controlled CW, and amplitude competition

## Requirements

- Python 3.8+
- [MEEP](https://meep.readthedocs.io/) (MIT Electromagnetic Equation Propagation)
- [MPB](https://mpb.readthedocs.io/) (MIT Photonic Bands)
- NumPy, Matplotlib

Install via conda:
```bash
conda create -n meep-photonic -c conda-forge pymeep pymeep-extras
conda activate meep-photonic
```

## Repository Structure

```
config/
  params.py              # Central parameter file (all lengths in units of a)

simulations/
  01_bandgap/            # MPB band structure calculations
  02_baseline_waveguide/ # W1 waveguide reference
  03_infiltration_single/# Single-hole infiltration
  04_pathway_creation/   # Line-length sweep (1-17 holes)
  05_pathway_destruction/# Fluid index sweep (n = 1.0-3.0)
  06_dynamic_rerouting/  # L-bend, Y-split, straight routing
  07_convergence/        # Resolution convergence study
  08_3d_validation/      # 3D membrane simulations
  09_mode_profiles/      # Transverse field profiles
  10_propagation_loss/   # Distributed flux monitors
  11_reflection/         # Energy balance verification
  12_disorder/           # Dielectric and topological disorder
  13_partial_infiltration/ # Partial fill fraction sweep
  14_logic_demo/         # 5-topology I/O mapping
  15_hebbian/            # Hebbian feedback, STDP, phase, amplitude

analysis/
  *.py                   # Post-processing and figure generation scripts

utils/
  geometry.py            # Crystal geometry helpers
  monitors.py            # Flux monitor setup
  sources.py             # Source configuration

results/
  data/                  # Saved simulation data (.npz files)
```

## Running Simulations

Each simulation directory contains a standalone Python script. Run from the simulation directory:

```bash
cd simulations/04_pathway_creation
python pathway_creation.py
```

For the Hebbian feedback loop and plasticity experiments:
```bash
cd simulations/15_hebbian
python hebbian_feedback.py          # Main Hebbian self-organization
python eta_seed_sensitivity.py      # eta_seed robustness test
python pathway_transmission.py      # Broadband transmission measurement
python stdp_plasticity.py           # Pulsed STDP experiment
python phase_controlled_plasticity.py  # Phase-controlled CW
python amplitude_competition.py     # Amplitude ratio sweep
```

## Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| r/a | 0.3 | Hole radius / lattice constant |
| epsilon_Si | 11.56 | Silicon dielectric constant |
| epsilon_CS2 | 2.31 | CS2 fluid dielectric constant |
| f_cen | 0.25 c/a | Center frequency |
| Resolution (production) | 40 px/a | 2D production runs |
| Resolution (fast) | 20 px/a | Hebbian feedback, sweeps |

## Citation

If you use this code, please cite:

> S. Motta, "Self-Organized Optical Pathways in Optofluidic Photonic Crystals" (2026).

## License

MIT License
