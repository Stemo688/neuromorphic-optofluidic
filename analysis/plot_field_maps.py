"""Plot field maps from simulation snapshots."""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config.params import *


def plot_field_maps():
    print("Field map plotting requires running simulations first.")
    print("Use simulations/04_pathway_creation/create_waveguide.py to generate field maps.")


if __name__ == "__main__":
    plot_field_maps()
