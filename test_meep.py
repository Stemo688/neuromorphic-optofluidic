"""Test script to verify MEEP installation."""
import meep as mp
import numpy as np

# Simple 2D test: point source in vacuum
cell = mp.Vector3(16, 8, 0)
sources = [mp.Source(mp.ContinuousSource(frequency=0.15),
                     component=mp.Ez,
                     center=mp.Vector3(-7, 0, 0))]
sim = mp.Simulation(cell_size=cell,
                    sources=sources,
                    resolution=10,
                    boundary_layers=[mp.PML(1.0)])
sim.run(until=200)
print("MEEP installation verified successfully.")
print(f"MEEP version: {mp.__version__}")
