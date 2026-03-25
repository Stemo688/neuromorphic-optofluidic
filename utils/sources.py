"""
Source configurations for photonic crystal simulations.
"""
import meep as mp
from config.params import *


def gaussian_pulse_source(src_x, component=mp.Hz, size_y=1.0):
    """Standard Gaussian pulse source for transmission measurements."""
    return mp.Source(
        mp.GaussianSource(frequency=FCEN, fwidth=DF),
        component=component,
        center=mp.Vector3(src_x, 0, 0),
        size=mp.Vector3(0, size_y, 0),
    )


def cw_source(src_x, freq=FCEN, component=mp.Hz, size_y=1.0):
    """Continuous-wave source for field snapshots."""
    return mp.Source(
        mp.ContinuousSource(frequency=freq),
        component=component,
        center=mp.Vector3(src_x, 0, 0),
        size=mp.Vector3(0, size_y, 0),
    )


def gaussian_pulse_source_3d(src_x, slab_h=SLAB_THICKNESS,
                              component=mp.Hz, size_y=1.0):
    """Gaussian pulse source spanning slab thickness for 3D simulations."""
    return mp.Source(
        mp.GaussianSource(frequency=FCEN, fwidth=DF),
        component=component,
        center=mp.Vector3(src_x, 0, 0),
        size=mp.Vector3(0, size_y, slab_h),
    )
