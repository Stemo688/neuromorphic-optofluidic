"""
Build photonic crystal geometries with optional fluid infiltration.
"""
import meep as mp
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def make_photonic_crystal_2d(
    nx=NX_PERIODS,
    ny=NY_PERIODS,
    hole_radius=HOLE_RADIUS,
    si_eps=SI_EPSILON,
    infiltrated_holes=None,
    fluid_eps=FLUID_EPSILON,
):
    """
    Create a 2D triangular-lattice photonic crystal slab geometry.

    Returns list of MEEP geometry objects.
    Coordinate system: crystal centered at origin.

    The slab is a Block of silicon. Holes are Cylinders of air (or fluid).
    Triangular lattice: rows offset by 0.5*a every other row.

    Parameters
    ----------
    nx, ny : int
        Number of periods in x and y
    hole_radius : float
        Hole radius in units of a
    si_eps : float
        Silicon dielectric constant
    infiltrated_holes : list of (int, int) or None
        List of (ix, iy) indices of holes to fill with fluid.
        Index (0,0) is the center hole.
    fluid_eps : float
        Dielectric constant of infiltration fluid.
    """
    if infiltrated_holes is None:
        infiltrated_holes = []

    infiltrated_set = set(infiltrated_holes)

    geometry = []

    # Silicon slab background
    sx = nx * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = ny * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
    geometry.append(
        mp.Block(
            size=mp.Vector3(sx, sy, mp.inf),
            center=mp.Vector3(0, 0, 0),
            material=mp.Medium(epsilon=si_eps),
        )
    )

    # Triangular lattice of holes
    for ix in range(-nx // 2, nx // 2 + 1):
        for iy in range(-ny // 2, ny // 2 + 1):
            # Triangular lattice positions
            x = ix * LATTICE_CONSTANT
            y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
            if iy % 2 != 0:
                x += 0.5 * LATTICE_CONSTANT

            # Determine if this hole is infiltrated
            if (ix, iy) in infiltrated_set:
                mat = mp.Medium(epsilon=fluid_eps)
            else:
                mat = mp.air

            geometry.append(
                mp.Cylinder(
                    radius=hole_radius,
                    height=mp.inf,
                    center=mp.Vector3(x, y, 0),
                    material=mat,
                )
            )

    return geometry, sx, sy


def make_photonic_crystal_3d(
    nx=NX_PERIODS,
    ny=NY_PERIODS,
    hole_radius=HOLE_RADIUS,
    slab_thickness=SLAB_THICKNESS,
    si_eps=SI_EPSILON,
    infiltrated_holes=None,
    fluid_eps=FLUID_EPSILON,
):
    """
    Create a 3D photonic crystal slab (finite thickness silicon membrane).
    Same as 2D but cylinders have finite height = slab_thickness,
    and the simulation cell extends in z.
    """
    if infiltrated_holes is None:
        infiltrated_holes = []

    infiltrated_set = set(infiltrated_holes)
    geometry = []

    sx = nx * LATTICE_CONSTANT + 2 * PML_THICKNESS + 2
    sy = ny * LATTICE_CONSTANT * np.sqrt(3) / 2 + 2 * PML_THICKNESS + 2
    sz = slab_thickness + 4 * PML_THICKNESS + 4  # Air above and below slab

    # Silicon slab (finite thickness in z)
    geometry.append(
        mp.Block(
            size=mp.Vector3(sx, sy, slab_thickness),
            center=mp.Vector3(0, 0, 0),
            material=mp.Medium(epsilon=si_eps),
        )
    )

    # Holes through the slab
    for ix in range(-nx // 2, nx // 2 + 1):
        for iy in range(-ny // 2, ny // 2 + 1):
            x = ix * LATTICE_CONSTANT
            y = iy * LATTICE_CONSTANT * np.sqrt(3) / 2
            if iy % 2 != 0:
                x += 0.5 * LATTICE_CONSTANT

            if (ix, iy) in infiltrated_set:
                mat = mp.Medium(epsilon=fluid_eps)
            else:
                mat = mp.air

            geometry.append(
                mp.Cylinder(
                    radius=hole_radius,
                    height=slab_thickness,
                    center=mp.Vector3(x, y, 0),
                    material=mat,
                )
            )

    return geometry, sx, sy, sz
