# Self-Organized Optical Pathways in Optofluidic Photonic Crystals

Code for the paper: *Self-Organized Optical Pathways in Optofluidic Photonic Crystals* (Motta, 2026).

This repository contains the full simulation framework for investigating optofluidic reconfiguration in two-dimensional silicon photonic crystal waveguides. Selective infiltration of air holes with high-refractive-index fluid (CS2, n = 1.52) creates functional optical pathways analogous to synaptogenesis. A phenomenological optothermal Hebbian feedback model demonstrates self-organized pathway formation, and amplitude competition between counter-propagating sources produces monotonic pathway steering.

## Software Requirements

- Python 3.8+
- [MEEP](https://meep.readthedocs.io/) (MIT Electromagnetic Equation Propagation)
- [MPB](https://mpb.readthedocs.io/) (MIT Photonic Bands)
- NumPy, Matplotlib

Install via conda:
```bash
conda create -n meep-photonic -c conda-forge pymeep pymeep-extras numpy matplotlib
conda activate meep-photonic
```

## Repository Structure

| File / Directory | Description |
|------------------|-------------|
| `config/params.py` | Central parameter file: lattice geometry, material constants, source/monitor settings |
| `simulations/01_bandgap/` | MPB band structure calculations (air and infiltrated) |
| `simulations/02_baseline_waveguide/` | W1 waveguide reference transmission |
| `simulations/04_pathway_creation/` | Line-length sweep (1 to 17 holes) |
| `simulations/06_dynamic_rerouting/` | L-bend, Y-split, straight routing demonstrations |
| `simulations/07_convergence/` | Resolution convergence study (8 to 48 px/a) |
| `simulations/08_3d_validation/` | 3D membrane simulations (h/a = 0.55) |
| `simulations/09_mode_profiles/` | Transverse field profiles |
| `simulations/10_propagation_loss/` | Distributed flux monitors along waveguides |
| `simulations/11_reflection/` | Energy balance verification (R + T + Loss = 1) |
| `simulations/12_disorder/` | Dielectric and topological disorder robustness |
| `simulations/13_partial_infiltration/` | Partial fill fraction sweep |
| `simulations/14_logic_demo/` | 5-topology configurable I/O mapping |
| `simulations/15_hebbian/hebbian_feedback.py` | Optothermal Hebbian self-organization (3 scenarios) |
| `simulations/15_hebbian/eta_seed_sensitivity.py` | Seeding parameter robustness test |
| `simulations/15_hebbian/pathway_transmission.py` | Broadband transmission through self-organized pathways |
| `simulations/15_hebbian/stdp_plasticity.py` | Pulsed STDP experiment (null result) |
| `simulations/15_hebbian/phase_controlled_plasticity.py` | Phase-controlled CW standing wave test |
| `simulations/15_hebbian/amplitude_competition.py` | Amplitude ratio sweep (rate-coded competition) |
| `analysis/` | Post-processing scripts: decoupling analysis, disorder stats, figure generation |
| `utils/` | Shared helpers: crystal geometry, flux monitors, source configuration |
| `results/data/` | Saved simulation outputs (.npz) for reproducibility |

## Quick Start

### 1. Run a single simulation

Each simulation directory contains a standalone script. Run from the project root:

```bash
cd simulations/04_pathway_creation
python create_waveguide.py
```

### 2. Hebbian self-organization

The core result of the paper. Runs 40 iterations of optothermal feedback for 3 source configurations:

```bash
cd simulations/15_hebbian
python hebbian_feedback.py
```

### 3. Plasticity experiments

Starting from the converged Hebbian pathway:

```bash
python amplitude_competition.py     # Rate-coded pathway steering (strongest result)
python phase_controlled_plasticity.py  # Phase-controlled CW test
python stdp_plasticity.py           # Pulsed STDP (predictable null result)
```

### 4. Broadband transmission validation

Verify that self-organized pathways actually guide light:

```bash
python pathway_transmission.py
```

### 5. Analysis

Generate figures and statistical analysis from saved data:

```bash
cd ../../analysis
python generate_paper_figures.py
```

## Key Parameters

All parameters are centralized in `config/params.py`:

| Parameter | Value | Description |
|-----------|-------|-------------|
| r/a | 0.3 | Hole radius / lattice constant |
| epsilon_Si | 11.56 | Silicon dielectric constant (n = 3.4) |
| epsilon_CS2 | 2.31 | CS2 fluid dielectric constant (n = 1.52) |
| f_cen | 0.25 c/a | Center frequency (~1550 nm for a = 400 nm) |
| TE bandgap | 0.187 to 0.279 c/a | 39.2% gap-midgap ratio |
| Resolution (production) | 40 px/a | 2D main results |
| Resolution (fast) | 20 px/a | Hebbian feedback, parameter sweeps |

## Key Results

| Result | Value |
|--------|-------|
| Defect weakening vs. bandgap narrowing | 2.4x faster transmission decay |
| L-bend routing selectivity | S_corr = 0.98 |
| Self-organized pathway vs. hand-designed | 63% of transmission |
| Amplitude competition range | delta_COM = +0.03 to +4.92 a |
| Pulsed STDP timing sensitivity | None (< 0.01%) |

## Citation

If you use this code, please cite:

```bibtex
@article{motta2026optofluidic,
  title={Self-Organized Optical Pathways in Optofluidic Photonic Crystals},
  author={Motta, Steven},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
