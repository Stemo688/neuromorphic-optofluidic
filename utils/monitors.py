"""
Flux monitor and field snapshot configurations.
"""
import meep as mp
import numpy as np
from config.params import *


def add_transmission_monitor(sim, flux_x, size_y=2.0):
    """Add a standard transmission flux monitor."""
    return sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(
            center=mp.Vector3(flux_x, 0, 0),
            size=mp.Vector3(0, size_y, 0),
        ),
    )


def add_transmission_monitor_3d(sim, flux_x, size_y=2.0,
                                 slab_h=SLAB_THICKNESS):
    """Add a 3D transmission flux monitor spanning slab thickness."""
    return sim.add_flux(
        FCEN, DF, NFREQ,
        mp.FluxRegion(
            center=mp.Vector3(flux_x, 0, 0),
            size=mp.Vector3(0, size_y, slab_h + 1),
        ),
    )


def get_flux_results(flux_mon):
    """Extract frequency and flux arrays from a flux monitor."""
    freqs = np.array(mp.get_flux_freqs(flux_mon))
    flux = np.array(mp.get_fluxes(flux_mon))
    return freqs, flux


def get_field_snapshot(sim, cell_size):
    """Capture Hz field and dielectric structure snapshots."""
    hz_data = sim.get_array(
        center=mp.Vector3(), size=cell_size, component=mp.Hz
    )
    eps_data = sim.get_array(
        center=mp.Vector3(), size=cell_size, component=mp.Dielectric
    )
    return hz_data, eps_data
