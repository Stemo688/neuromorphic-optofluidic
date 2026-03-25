"""
Central parameter file for all simulations.
All lengths in units of the lattice constant a.
For silicon photonic crystals at telecom wavelengths:
  a ≈ 400 nm (physical), so 1 MEEP unit = 400 nm
"""

# --- Material parameters ---
SI_EPSILON = 11.56          # Silicon dielectric constant at 1550nm (n ≈ 3.4)
SIO2_EPSILON = 2.085        # SiO2 substrate (n ≈ 1.444)
AIR_EPSILON = 1.0           # Air
FLUID_EPSILON = 2.31        # Example infiltration fluid: CS2 (n ≈ 1.52)
                             # Can also use: water (1.77), ethanol (1.85),
                             # or high-index oils up to n ≈ 1.7 (eps ≈ 2.89)

# --- Photonic crystal geometry ---
LATTICE_CONSTANT = 1.0      # Normalized (a = 1)
HOLE_RADIUS = 0.3           # r/a = 0.3 (standard for TE bandgap in Si)
SLAB_THICKNESS = 0.55       # h/a = 0.55 (≈ 220nm for a=400nm)

# --- Simulation domain (2D) ---
NX_PERIODS = 24             # Number of periods in x (sufficient for waveguide + margins)
NY_PERIODS = 17             # Number of periods in y (≥6 rows each side of waveguide)
PML_THICKNESS = 2.0         # PML in units of a (thicker = less spurious reflection)
RESOLUTION_2D = 40          # Pixels per lattice constant (publication quality)
RESOLUTION_2D_FAST = 20     # For quick parameter sweeps during development
RESOLUTION_3D = 24          # 3D validation baseline
RESOLUTION_3D_HIGH = 40     # 3D high-accuracy (for convergence study)

# --- Source parameters ---
FCEN = 0.25                 # Center frequency (in units of c/a)
                             # For a=400nm, f=0.25 → λ = 4a = 1600nm
DF = 0.1                    # Frequency width of Gaussian pulse
FMIN = FCEN - DF / 2        # 0.20
FMAX = FCEN + DF / 2        # 0.30
NFREQ = 200                 # Number of frequency points in flux spectrum

# --- Simulation control ---
FIELD_DECAY_THRESHOLD = 1e-4  # Stop when fields decay below this
DECAY_DT = 50                 # Check decay every this many time units
SYMMETRY_Z = True             # Use z-mirror symmetry in 2D (even TE modes)

# --- Infiltration configurations ---
# Each config is a list of (ix, iy) hole indices to fill with fluid
# (0,0) is center of the crystal

INFILTRATION_CONFIGS = {
    "empty": [],                                          # No fluid — baseline
    "single_center": [(0, 0)],                            # One hole filled
    "single_edge": [(5, 0)],                              # One hole at edge
    "line_x_1": [(0, 0)],                                 # 1-hole line
    "line_x_3": [(i, 0) for i in range(-1, 2)],           # 3-hole line
    "line_x_5": [(i, 0) for i in range(-2, 3)],           # 5-hole line
    "line_x_7": [(i, 0) for i in range(-3, 4)],           # 7-hole line
    "line_x_9": [(i, 0) for i in range(-4, 5)],           # 9-hole line
    "line_x_11": [(i, 0) for i in range(-5, 6)],          # 11-hole line
    "line_x_13": [(i, 0) for i in range(-6, 7)],          # 13-hole line
    "line_x_15": [(i, 0) for i in range(-7, 8)],          # 15-hole line
    "line_x_17": [(i, 0) for i in range(-8, 9)],          # 17-hole line (full span)
    "line_y": [(0, i) for i in range(-3, 4)],             # 7-hole line in y
    "L_bend": [(i, 0) for i in range(-3, 1)] +            # L-shaped path
              [(0, i) for i in range(1, 4)],
    "y_junction": [(i, 0) for i in range(-4, 0)] +        # Y-junction
                  [(i, i) for i in range(0, 4)] +
                  [(i, -i) for i in range(0, 4)],
    "w1_waveguide": [(i, 0) for i in range(-10, 11)],    # Full W1 waveguide
    "partial_block": [(i, 0) for i in range(-2, 3)] +     # Partial waveguide block
                     [(0, i) for i in range(-1, 2)],       # (cross pattern)
}

# Fine fluid refractive index sweep (15 points from air to near-silicon)
FLUID_INDEX_SWEEP = [
    1.00,  # air (no change — should match "empty" baseline)
    1.10,
    1.20,
    1.30,  # ~water
    1.36,  # ~ethanol
    1.42,
    1.50,
    1.60,
    1.70,  # high-index immersion oil
    1.80,
    1.90,
    2.00,
    2.20,
    2.50,
    3.00,  # approaching silicon — defect vanishes
]
